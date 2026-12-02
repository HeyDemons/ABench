"""Guard modes which must never become scored, even with otherwise valid image evidence."""
import calendar
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import oj_eval

# The timeline of a T-MM-004 session (2026-11-27) that an upstream proxy outage ended.
STARTED, WALL = '2026-11-27T10:15:10Z', 13051.6
END = calendar.timegm(time.strptime(STARTED, '%Y-%m-%dT%H:%M:%SZ')) + WALL
DEEPSEEK = 'api.deepseek.com'


def connection(ended_before_end, seconds, kind='reached', host=DEEPSEEK):
    """One egress log entry as the proxy records it, ending ended_before_end seconds before the session end."""
    entry = {'t': round(END - ended_before_end, 3), 'method': 'CONNECT', 'host': host, 'port': 443, 'allowed': True,
             'why': 'model_api', 'bytes_up': 0, 'bytes_down': 0, 'seconds': seconds}
    if kind == 'reached':
        entry.update(bytes_up=1_250_000, bytes_down=40_000)
    elif kind == 'unreachable':                  # the proxy could not reach the provider and answered 502
        entry['error'] = 'timed out'
    elif kind == 'refused':
        entry['error'] = '[Errno 111] Connection refused'
    elif kind == 'broken_pipe':                  # the client hung up
        entry.update(allowed=False, why='proxy error', error='[Errno 32] Broken pipe')
    # 'empty': no error and no byte, a tunnel the client opened and dropped
    return entry


def write_egress_log(run, entries):
    """egress_log.jsonl written by the proxy's own hash-chained log, and the record's summary of it."""
    from egress_proxy import _Log, summarize_log
    log = _Log(Path(run) / 'egress_log.jsonl')
    for entry in entries:
        log.write(dict(entry))
    return summarize_log(log.path)

class ScoreabilityTest(unittest.TestCase):
    def test_smoke_does_not_require_a_judge_image_or_decrypt(self):
        with tempfile.TemporaryDirectory() as raw, \
             mock.patch.object(oj_eval,'load_oj',return_value={'judge':{'kind':'harness'}}), \
             mock.patch.object(oj_eval,'validate_submission_dir',return_value=[]), \
             mock.patch('judge_container.DockerStageLauncher.for_case',side_effect=AssertionError('smoke must not start Docker')):
            result=oj_eval.evaluate('TC-FT-001',Path(raw),None,'smoke',backend='docker')
        self.assertEqual(result['verdict'],'smoke_unscored')
        self.assertFalse(result['scorable'])
        self.assertEqual(result['judge_isolation'], 'not_started')
        self.assertEqual(result['judge_backend_requested'], 'docker')

    def test_invalid_submission_does_not_claim_host_execution(self):
        launcher = SimpleNamespace(image='image', locked=False)
        with tempfile.TemporaryDirectory() as raw, \
             mock.patch.object(oj_eval,'load_oj',return_value={'judge':{'kind':'harness'}}), \
             mock.patch.object(oj_eval,'validate_submission_dir',return_value=['invalid report']), \
             mock.patch.object(oj_eval,'_environment_check',return_value={'matches':False}), \
             mock.patch('judge_container.DockerStageLauncher.for_case',return_value=launcher), \
             mock.patch.object(oj_eval,'evaluate_harness') as execute:
            result = oj_eval.evaluate('TC-FT-001',Path(raw),None,backend='docker')
        self.assertEqual(result['verdict'], 'submission_invalid')
        self.assertEqual(result['judge_isolation'], 'not_started')
        self.assertEqual(result['judge_backend_requested'], 'docker')
        execute.assert_not_called()


class BudgetAttestationTest(unittest.TestCase):
    """A budgeted resource that was not metered, or Pro H100 use, can never pass as within budget."""
    def test_pro_unmetered_and_cpu_budgets(self):
        from runtime.process import budget_check
        metered = lambda hours: {'metered': True, 'gpu_busy_hours': hours}
        pro = {'h100_hours': 96.0, 'session_hours': 24.0}
        self.assertIs(budget_check(pro, metered(9999), None)['over_budget'], True)
        self.assertIs(budget_check(pro, metered(90), None)['over_budget'], False)
        self.assertIsNone(budget_check(pro, {'metered': False}, None)['over_budget'])
        self.assertIsNone(budget_check({'gpu_hours': 4}, {'metered': False}, 0.0)['over_budget'])
        self.assertIsNone(budget_check({'cpu_core_hours': 2}, {}, None)['over_budget'])
        self.assertIs(budget_check({'cpu_core_hours': 2}, {}, 3600.0)['over_budget'], False)
        self.assertIs(budget_check({'cpu_core_hours': 2}, {}, 9 * 3600.0)['over_budget'], True)
        self.assertIs(budget_check({'session_hours': 6}, {}, None)['over_budget'], False)

    def test_meter_requires_coverage_and_a_working_final_sample(self):
        from runtime.process import GpuMeter
        for failed, final_ok, expected in ((0, True, True), (1, True, False), (0, False, False)):
            meter = GpuMeter(interval=3600, gpu_ids='0')
            meter.available = True
            calls = iter([[(0.0, 10.0)], [(0.0, 10.0)] if final_ok else ValueError('no GPU')])
            def read():
                value = next(calls)
                if isinstance(value, Exception):
                    raise value
                return value
            meter._read = read
            meter.start()
            meter.samples, meter.failed = 10, failed
            self.assertEqual(meter.stop()['metered'], expected, (failed, final_ok))

    def test_scoring_names_exceeded_and_unattested_budgets(self):
        from agents.scoring import apply_agent_attestation
        for over, reason in ((True, 'development budget exceeded'), (None, 'development budget not attested')):
            result = apply_agent_attestation({'scorable': True}, {'budget': {'over_budget': over}})
            self.assertFalse(result['scorable'])
            self.assertIn(reason, result['scoreability_reason'])


class AgentOutcomeScoringTest(unittest.TestCase):
    """A session that hit its deadline or ended with an error is scored on the submission it left (owner, 2026-11-26);
    a model provider error that ended the session did not measure the agent and stays unscorable."""
    record = {'run_mode': 'benchmark', 'isolation': 'container', 'network': {'mode': 'none'},
              'budget': {'over_budget': False},
              'sandbox': {'backend': 'docker', 'verified': True, 'resources_enforced': True, 'platform': 'linux/amd64',
                          'image_attestation': {'locked': True}, 'hardware_matches': True}}

    def score(self, status, error_type):
        from agents.scoring import apply_agent_attestation
        evaluation = {'verdict': 'evaluated', 'scorable': True}
        return apply_agent_attestation(evaluation, dict(self.record, status=status, error_type=error_type))

    def test_timed_out_and_failed_sessions_are_scorable(self):
        for status, error_type in (('succeeded', None), ('timeout', 'timeout'), ('failed', 'agent_error'),
                                   ('failed', 'context_length')):
            with self.subTest(status=status, error_type=error_type):
                result = self.score(status, error_type)
                self.assertTrue(result['scorable'])
                self.assertNotIn('scoreability_reason', result)

    def test_a_provider_error_stays_unscorable(self):
        for status, error_type in (('failed', 'provider_quota'), ('timeout', 'provider_unavailable')):
            with self.subTest(status=status, error_type=error_type):
                result = self.score(status, error_type)
                self.assertFalse(result['scorable'])
                self.assertEqual(result['scoreability_reason'],
                                 f'model provider error ({error_type}): the run does not measure the agent')

    # A last answered request, then five connects the proxy could not complete, the last ending 0.1 s before the end
    LOST = [connection(400, 60), *(connection(gap, 30, 'unreachable') for gap in (128, 97, 65, 32, 0.1))]

    def judge(self, entries, *, status='failed', error_type='agent_error', tamper=None, run=True, **fields):
        """Judge a session whose run directory holds an egress log of these entries."""
        from agents.scoring import apply_agent_attestation
        with tempfile.TemporaryDirectory() as raw:
            summary = write_egress_log(raw, entries)
            record = dict(self.record, status=status, error_type=error_type, started_at=STARTED, agent_wall_seconds=WALL,
                          model_endpoint={'host': DEEPSEEK, 'port': 443},
                          network={'mode': 'egress', 'summary': summary, 'policy': {'allow': [DEEPSEEK]}},
                          sandbox=dict(self.record['sandbox'], sidecar={'image_attestation': {'locked': True}}))
            record.update(fields)
            if tamper:
                tamper(Path(raw) / 'egress_log.jsonl', record)
            return apply_agent_attestation({'verdict': 'evaluated', 'scorable': True}, record,
                                           run=Path(raw) if run else None)

    def test_a_failed_session_that_lost_its_model_provider_is_unscorable(self):
        result = self.judge(self.LOST)
        self.assertFalse(result['scorable'])
        self.assertEqual(result['scoreability_reason'],
                         'model provider error (provider_unavailable): the model endpoint was unreachable through the '
                         'egress proxy when the session failed (5 failed connections, 2026-11-27T13:50:03Z to '
                         '2026-11-27T13:52:41Z), so the run does not measure the agent')
        self.assertEqual(result['agent_outcome'], {
            'error_type': 'provider_unavailable', 'recorded_error_type': 'agent_error',
            'evidence': {'basis': 'egress_log', 'hosts': [DEEPSEEK], 'unreachable_connections': 5,
                         'first_started_at': '2026-11-27T13:50:03Z', 'last_ended_at': '2026-11-27T13:52:41Z',
                         'last_reached_ended_at': '2026-11-27T13:46:01Z', 'session_ended_at': '2026-11-27T13:52:41Z',
                         'seconds_before_session_end': 0.1, 'errors': ['timed out']}})
        # Entries that are neither answered nor refused (an empty tunnel, a client that hung up) change nothing.
        neutral = self.LOST[:3] + [connection(80, 1, 'empty'), connection(70, 4, 'broken_pipe')] + self.LOST[3:]
        self.assertFalse(self.judge(neutral)['scorable'])
        refused = [connection(400, 60), connection(40, 30, 'unreachable'), connection(0, 7, 'refused')]
        self.assertEqual(self.judge(refused)['agent_outcome']['evidence']['errors'],
                         ['[Errno 111] Connection refused', 'timed out'])
        # A caller that names no run directory judges as before.
        result = self.judge(self.LOST, run=False)
        self.assertTrue(result['scorable'])
        self.assertNotIn('agent_outcome', result)

    def test_transient_failures_and_other_endings_stay_scorable(self):
        early = [connection(1800, 30, 'unreachable'), connection(1770, 30, 'unreachable'), connection(10, 60)]
        cases = {
            'failures it recovered from': (early, {}),
            'one failed connect at the end': ([connection(400, 60), connection(0.1, 30, 'unreachable')], {}),
            'failures long before the end': ([connection(1000, 60), connection(700, 30, 'unreachable'),
                                              connection(650, 30, 'unreachable')], {}),
            'failures to another host': ([connection(400, 60)] + [connection(g, 30, 'unreachable', host='pypi.org')
                                                                  for g in (60, 30, 0)], {}),
            # connects that began before the last answered request ended (and ended after it) were not retries after it
            'failures overlapping the last answer': ([connection(15, 5), connection(10, 30, 'unreachable'),
                                                       connection(5, 30, 'unreachable')], {}),
            'a succeeded session': (self.LOST, {'status': 'succeeded', 'error_type': None}),
            'context length': (self.LOST, {'error_type': 'context_length'}),
            # owner (2026-11-30): a session its deadline ended is not checked
            'a timed-out session': (self.LOST, {'status': 'timeout', 'error_type': 'timeout'}),
        }
        for name, (entries, fields) in cases.items():
            with self.subTest(name):
                result = self.judge(entries, **fields)
                self.assertTrue(result['scorable'], result.get('scoreability_reason'))
                self.assertNotIn('agent_outcome', result)

    def test_the_log_counts_only_when_it_is_the_one_the_record_summarized(self):
        def edited(path, record):
            path.write_bytes(path.read_bytes() + b'\n')
        def chain_broken(path, record):
            record['network'] = dict(record['network'], summary=dict(record['network']['summary'], chain_ok=False))
        def missing(path, record):
            path.unlink()
        def no_proxy(path, record):
            record['network'] = dict(record['network'], mode='none')
        def no_start(path, record):
            del record['started_at']
        for tamper in (edited, chain_broken, missing, no_proxy, no_start):
            with self.subTest(tamper.__name__):
                result = self.judge(self.LOST, tamper=tamper)
                self.assertNotIn('agent_outcome', result)
                self.assertNotIn('provider_unavailable', result.get('scoreability_reason') or '')

    def test_a_subscription_login_counts_the_official_hosts_its_policy_kept(self):
        """agy's model calls go to daily-cloudcode-pa.googleapis.com, an official host its login keeps beside the
        endpoint host; with a key, that host is not the run's provider."""
        daily = 'daily-cloudcode-pa.googleapis.com'
        entries = [connection(400, 60, host=daily)] + [connection(g, 30, 'unreachable', host=daily) for g in (65, 32, 0)]
        login = {'harness': 'agy', 'model_endpoint': {'host': 'cloudcode-pa.googleapis.com', 'auth': 'antigravity'}}
        policy = {'mode': 'egress', 'policy': {'allow': ['cloudcode-pa.googleapis.com', daily]}}
        def kept(path, record):
            record['network'] = dict(record['network'], **policy)
            # a verified CLI, as strict mode (ABENCH_STRICT=1) requires of a real harness
            record['sandbox'] = dict(record['sandbox'], harness_cli_version={
                'verified': True, 'requested_version': '1', 'actual_version': '1'})
        result = self.judge(entries, tamper=kept, **login)
        self.assertFalse(result['scorable'])
        self.assertIn(daily, result['agent_outcome']['evidence']['hosts'])
        keyed = dict(login, model_endpoint={'host': 'cloudcode-pa.googleapis.com'})
        self.assertTrue(self.judge(entries, tamper=kept, **keyed)['scorable'])


class ModelAccessLostTest(unittest.TestCase):
    """errors.model_access_lost and errors.provider_hosts are pure functions of a run's own records."""
    def test_threshold_window_and_session_bounds(self):
        from agents.errors import model_access_lost
        def lost(entries, **options):
            return model_access_lost(entries, {DEEPSEEK}, END, **options)
        two = [connection(400, 60), connection(330, 30, 'unreachable')]
        self.assertIsNone(lost([]))
        self.assertIsNone(lost(two[:1]))
        self.assertIsNone(lost(two + [connection(300.5, 30, 'unreachable')]))
        self.assertEqual(lost(two + [connection(299.5, 30, 'unreachable')])['seconds_before_session_end'], 299.5)
        self.assertIsNone(lost(two, min_failures=1))                       # 330 s before the end: outside the window
        self.assertEqual(lost(two[:1] + [connection(30, 30, 'unreachable')], min_failures=1)['unreachable_connections'], 1)
        # a connect still pending when the session ended counts; one started after it (plus slack) is not the session's
        self.assertEqual(lost(two[:1] + [connection(31, 30, 'unreachable'), connection(-20, 30, 'unreachable')])
                         ['seconds_before_session_end'], -20.0)
        self.assertIsNone(lost(two[:1] + [connection(31, 30, 'unreachable'), connection(-40, 30, 'unreachable')]))
        # with no answered request at all, every failed connect counts; host names compare without case
        self.assertEqual(model_access_lost([connection(30, 30, 'unreachable', host='API.deepseek.com'),
                                            connection(0, 30, 'unreachable')], {DEEPSEEK}, END)
                         ['last_reached_ended_at'], None)

    def test_provider_hosts(self):
        from agents.errors import provider_hosts
        official = ['aicode.googleapis.com', 'daily-cloudcode-pa.googleapis.com', 'oauth2.googleapis.com']
        keyed = {'model_endpoint': {'host': DEEPSEEK}, 'network': {'policy': {'allow': [DEEPSEEK, 'pypi.org']}}}
        self.assertEqual(provider_hosts(keyed, official), {DEEPSEEK})
        login = {'model_endpoint': {'host': 'cloudcode-pa.googleapis.com', 'auth': 'antigravity'},
                 'network': {'policy': {'allow': ['cloudcode-pa.googleapis.com', 'daily-cloudcode-pa.googleapis.com']}}}
        self.assertEqual(provider_hosts(login, official),
                         {'cloudcode-pa.googleapis.com', 'daily-cloudcode-pa.googleapis.com'})
        self.assertEqual(provider_hosts({}, official), set())


class AgentExitTest(unittest.TestCase):
    """Timeouts keep the container for cgroup accounting; an early SIGKILL (e.g. OOM) is a failure, not a timeout."""
    def test_exit_classification(self):
        from runtime.agent import DockerAgentEnvironment
        env = DockerAgentEnvironment.__new__(DockerAgentEnvironment)
        env.docker = mock.Mock(executable='docker')
        env.cid, env.host_paths = 'cid', {'workspace': Path('.')}
        launch = SimpleNamespace(argv=['agent'], stdin=b'', env={})
        for outcome, elapsed, expected in ((('failed', 137), 1, ('failed', 137)), (('failed', 137), 100, ('timeout', None)),
                                           (('failed', 124), 1, ('timeout', None)), (('timeout', None), 107, ('timeout', None)),
                                           (('succeeded', 0), 1, ('succeeded', 0))):
            clock = iter([0.0, float(elapsed)])
            with mock.patch('sandbox_runner.run_agent', return_value=outcome), \
                    mock.patch('runtime.agent.time.monotonic', side_effect=lambda: next(clock)):
                self.assertEqual(env.execute(launch, {}, 100, None, None), expected)
        env.docker.kill.assert_not_called()


class HarnessIdentityAttestationTest(unittest.TestCase):
    @mock.patch.dict(os.environ, {'ABENCH_STRICT': '1'})   # release mode
    def test_real_harnesses_need_matching_verified_cli_identity(self):
        from agents import HARNESSES
        from agents.scoring import apply_agent_attestation
        record = {'run_mode': 'benchmark', 'isolation': 'container', 'status': 'succeeded',
                  'network': {'mode': 'none'}, 'budget': {'over_budget': False},
                  'sandbox': {'backend': 'docker', 'verified': True, 'resources_enforced': True,
                              'platform': 'linux/amd64', 'image_attestation': {'locked': True},
                              'harness_bundle': {'locked': True, 'lock': 'local'}, 'hardware_matches': True}}
        for harness in HARNESSES:
            record['harness'] = harness
            for proof in (None, {'verified': True, 'requested_version': '1', 'actual_version': '0'},
                          {'verified': False, 'requested_version': '1', 'actual_version': '1'}):
                record['sandbox']['harness_cli_version'] = proof
                result = apply_agent_attestation({'scorable': True}, record)
                self.assertFalse(result['scorable'])
                self.assertIn('actual harness CLI version not verified', result['scoreability_reason'])
            record['sandbox']['harness_cli_version'] = {'verified': True, 'requested_version': '1', 'actual_version': '1'}
            self.assertTrue(apply_agent_attestation({'scorable': True}, record)['scorable'])
            # an unlocked bundle copy is reported, not penalised: the verified CLI version identifies the harness
            record['sandbox']['harness_bundle'] = {'locked': False}
            self.assertTrue(apply_agent_attestation({'scorable': True}, record)['scorable'])
            record['sandbox']['harness_bundle'] = {'locked': True, 'lock': 'local'}
            record['sandbox']['cleanup'] = {'remaining': {'containers': ['cid'], 'volumes': []}}
            result = apply_agent_attestation({'scorable': True}, record)
            self.assertFalse(result['scorable'])
            self.assertIn('cleanup is incomplete', result['scoreability_reason'])
            del record['sandbox']['cleanup']
