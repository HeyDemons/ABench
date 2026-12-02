"""Provider and agent outcomes retain their meaning when a job is resumed."""
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import catalog
import jobs


class JobResumeStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = next(row for row in catalog.load_catalog() if row['id'] == 'TC-FT-001')

    def setUp(self):
        backoff = patch('jobs.PROVIDER_BACKOFF_BASE', 0)
        backoff.start()
        self.addCleanup(backoff.stop)
        # Plans skip cases that need more cores than the host has; a GitHub runner has only 4.
        cpus = patch('jobs.os.cpu_count', return_value=64)
        cpus.start()
        self.addCleanup(cpus.stop)
        discovery = patch('jobs.scheduler_docker_info', return_value=None)
        discovery.start()
        self.addCleanup(discovery.stop)

    def test_normal_exit_and_resume_preserve_provider_agent_and_deferred_outcomes(self):
        # Transient failures exhaust one retry; HTTP 402 and authentication failures stop immediately.
        cases = [
            ('http402', 'provider_quota', 'agent_run.json', True, False, 'provider_error', 1),
            ('http429', 'provider_rate_limit', 'agent_run.json', True, False, 'provider_error', 2),
            ('http500', 'provider_unavailable', 'agent_run.json', True, False, 'provider_error', 2),
            ('preflight401', 'provider_auth', 'preflight.json', False, False, 'provider_error', 1),
            ('preflight500', 'provider_unavailable', 'preflight.json', False, False, 'provider_error', 2),
            ('agent_evaluated', 'agent_error', 'agent_run.json', True, False, 'completed', 1),
            ('agent_timeout_evaluated', 'timeout', 'agent_run.json', True, False, 'completed', 1),
            ('agent_failed_deferred', 'agent_error', 'agent_run.json', False, True, 'awaiting_judge', 1),
            ('success', None, 'agent_run.json', True, False, 'completed', 1),
            ('deferred', None, 'agent_run.json', False, True, 'awaiting_judge', 1),
        ]
        for name, kind, filename, evaluate, deferred, expected, attempts in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                document = jobs.plan([self.row], ['mock'], [None], inventory=[])
                document.update(id=name, suite='all@2.2.0')
                path = root / 'jobs' / name / 'job.json'
                launched = []

                def popen(command, cwd, stdout, stderr, env):
                    run = root / 'runs' / 'mock' / self.row['category'] / self.row['id'] / command[command.index('--run-id') + 1]
                    run.mkdir(parents=True)
                    record = {'error_type': kind}
                    if filename == 'agent_run.json':
                        record.update(status='timeout' if kind == 'timeout' else 'failed' if kind else 'succeeded',
                                      evaluation_deferred=deferred)
                    (run / filename).write_text(json.dumps(record))
                    if evaluate:
                        (run / 'evaluation.json').write_text(json.dumps({
                            'verdict': 'submission_invalid' if kind else 'evaluated', 'scorable': False}))
                    launched.append(run)
                    return SimpleNamespace(poll=lambda: int(bool(kind)), pid=None)

                with patch('catalog.load_catalog', return_value=[self.row]), \
                        patch('jobs.gpu_inventory', return_value=[]), patch('jobs.os.cpu_count', return_value=64), \
                        patch('jobs.time.sleep'), patch('jobs.subprocess.Popen', side_effect=popen):
                    jobs.execute(document, path, root=root, retries=1)
                entry = document['entries'][0]
                self.assertEqual(len(launched), attempts)
                self.assertEqual(entry['state'], expected)
                self.assertEqual(entry['error_type'], kind)
                before = {p: p.read_bytes() for run in launched for p in run.iterdir()}
                run_id, retry_count = entry['run'], entry['retries']

                # Resume the JSON that was actually persisted, without repeating paid work or changing artifacts.
                resumed = json.loads(path.read_text())
                with patch('catalog.load_catalog', return_value=[self.row]), \
                        patch('jobs.gpu_inventory', return_value=[]), patch('jobs.subprocess.Popen') as launch:
                    jobs.execute(resumed, path, root=root, retries=1)
                    launch.assert_not_called()
                entry = resumed['entries'][0]
                self.assertEqual((entry['state'], entry['error_type'], entry['run'], entry['retries']),
                                 (expected, kind, run_id, retry_count))
                self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_judge_infrastructure_failure_judges_the_collected_submission_again(self):
        failed = {'verdict': 'judge_error', 'scorable': False, 'error': 'Docker archive transfer timed out after 120s',
                  'failure': {'phase': 'judge', 'exception_type': 'DockerError', 'kind': 'judge_infrastructure',
                              'retryable': True}}
        for recovers, expected, judged in ((True, 'completed', 1), (False, 'judge_failed', 2)):
            with self.subTest(recovers=recovers), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                document = jobs.plan([self.row], ['mock'], [None], inventory=[])
                document.update(id='judge', suite='all@2.2.0')
                commands = []

                def popen(command, cwd, stdout, stderr, env):
                    commands.append(command)
                    if 'judge' in command:
                        if recovers:
                            run = Path(command[command.index('--run') + 1])
                            (run / 'evaluation.json').write_text(json.dumps({'verdict': 'evaluated', 'scorable': True}))
                        return SimpleNamespace(poll=lambda: 0 if recovers else 1, pid=None)
                    run = root / 'runs' / 'mock' / self.row['category'] / self.row['id'] / command[command.index('--run-id') + 1]
                    run.mkdir(parents=True)
                    (run / 'agent_run.json').write_text(json.dumps({'status': 'succeeded', 'error_type': None}))
                    (run / 'evaluation.json').write_text(json.dumps(failed))
                    return SimpleNamespace(poll=lambda: 1, pid=None)

                with patch('catalog.load_catalog', return_value=[self.row]), \
                        patch('jobs.gpu_inventory', return_value=[]), patch('jobs.os.cpu_count', return_value=64), \
                        patch('jobs.time.sleep'), patch('jobs.subprocess.Popen', side_effect=popen):
                    jobs.execute(document, root / 'jobs/judge/job.json', root=root, retries=2)
                entry = document['entries'][0]
                judges = [c for c in commands if 'judge' in c]
                self.assertEqual(len(commands) - len(judges), 1)           # the agent is never run again
                self.assertEqual(len(judges), judged)
                self.assertTrue(all(c[c.index('--run') + 1] == entry['run'] for c in judges))
                self.assertEqual((entry['state'], entry['judge_retries']), (expected, judged))

    def test_resume_recovers_provider_failure_when_scheduler_missed_its_exit(self):
        for state in ('running', 'pending', 'completed'):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                document = jobs.plan([self.row], ['mock'], [None], inventory=[])
                document.update(id='missed-exit', suite='all@2.2.0')
                entry = document['entries'][0]
                run = jobs.run_path(root, document, entry)
                run.mkdir(parents=True)
                (run / 'agent_run.json').write_text(json.dumps({'status': 'failed', 'error_type': 'provider_quota'}))
                (run / 'evaluation.json').write_text(json.dumps({'verdict': 'submission_invalid', 'scorable': False}))
                entry.update(state=state, run=str(run), pid=None)
                with patch('catalog.load_catalog', return_value=[self.row]), \
                        patch('jobs.gpu_inventory', return_value=[]), patch('jobs.subprocess.Popen') as launch:
                    jobs.execute(document, root / 'jobs/missed-exit/job.json', root=root)
                    launch.assert_not_called()
                self.assertEqual(entry['state'], 'provider_error')
                self.assertEqual(entry['error_type'], 'provider_quota')
                self.assertNotIn('restarts', entry)


class Process:
    """Popen stand-in: poll() answers None until `polls` runs out, then the exit code (after an optional action)."""
    def __init__(self, code=0, polls=0, done=None):
        self.code, self.polls, self.done, self.terminated = code, polls, done, False

    def poll(self):
        if self.polls:
            self.polls -= 1
            return None
        if self.done:
            done, self.done = self.done, None
            done()
        return self.code

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return self.code

    pid = None


class SchedulerConfinementTests(unittest.TestCase):
    """L2: one entry's failure stays with that entry; L3: a failed GPU query skips nothing."""
    @classmethod
    def setUpClass(cls):
        rows = {row['id']: row for row in catalog.load_catalog()}
        cls.cpu, cls.gpu = rows['TC-FT-001'], rows['A-LIN-002']

    def setUp(self):
        for target, value in (('jobs.os.cpu_count', 64), ('jobs.scheduler_docker_info', None)):
            started = patch(target, return_value=value)
            started.start()
            self.addCleanup(started.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        home = patch('pathlib.Path.home', return_value=self.root / 'home')    # GPU lease files stay in the test
        home.start()
        self.addCleanup(home.stop)

    def job(self, row, job_id, attempts=1, inventory=()):
        document = jobs.plan([row], ['mock'], [None], attempts=attempts, inventory=list(inventory))
        document.update(id=job_id, suite='all@2.2.0')
        return document, self.root / 'jobs' / job_id / 'job.json'

    def run_dir(self, row, command):
        run = self.root / 'runs' / 'mock' / row['category'] / row['id'] / command[command.index('--run-id') + 1]
        run.mkdir(parents=True, exist_ok=True)
        return run

    @staticmethod
    def finished(run, evaluation='{"verdict": "evaluated", "scorable": true}'):
        (run / 'agent_run.json').write_text(json.dumps({'status': 'succeeded', 'error_type': None}))
        (run / 'evaluation.json').write_text(evaluation)

    def execute(self, document, path, popen, inventory=None, **options):
        with patch('catalog.load_catalog', return_value=[self.cpu, self.gpu]), patch('jobs.time.sleep'), \
                patch('jobs.subprocess.Popen', side_effect=popen) as launch, \
                (patch('jobs.gpu_inventory', return_value=inventory) if inventory is not None else contextlib.nullcontext()):
            jobs.execute(document, path, root=self.root, **options)
        return launch

    def test_exception_finishing_one_entry_leaves_the_other_running_to_completion(self):
        document, path = self.job(self.cpu, 'confine-finish', attempts=2)
        processes = []
        def popen(command, cwd, stdout, stderr, env):
            run = self.run_dir(self.cpu, command)
            if not processes:                    # unreadable record: classifying this entry raises
                (run / 'agent_run.json').write_text('{"status": "succ')
                processes.append(Process(code=0))
            else:
                processes.append(Process(code=0, polls=3, done=lambda: self.finished(run)))
            return processes[-1]
        self.execute(document, path, popen, concurrency=2)
        broken, other = document['entries']
        self.assertEqual(broken['state'], 'scheduler_error')
        self.assertIn('JSONDecodeError', broken['scheduler_error'])
        self.assertEqual(other['state'], 'completed')
        self.assertFalse(any(p.terminated for p in processes))
        # Resume never treats the unreadable finished record as a missing one: nothing is started again.
        resumed = json.loads(path.read_text())
        launch = self.execute(resumed, path, lambda *a, **k: self.fail('started again'))
        launch.assert_not_called()
        self.assertEqual([e['state'] for e in resumed['entries']], ['scheduler_error', 'completed'])
        self.assertNotIn('restarts', resumed['entries'][0])

    def test_failure_starting_one_entry_is_confined_and_resume_starts_it(self):
        document, path = self.job(self.cpu, 'confine-start', attempts=2)
        calls = []
        def popen(command, cwd, stdout, stderr, env):
            calls.append(command)
            if len(calls) == 1:
                raise OSError('Resource temporarily unavailable')
            run = self.run_dir(self.cpu, command)
            return Process(code=0, done=lambda: self.finished(run))
        self.execute(document, path, popen, concurrency=2)
        failed, other = document['entries']
        self.assertEqual((failed['state'], other['state']), ('scheduler_error', 'completed'))
        self.assertEqual(failed['scheduler_error'], 'OSError: Resource temporarily unavailable')
        resumed = json.loads(path.read_text())          # never started: it has no records, so resume starts it
        self.execute(resumed, path, popen)
        self.assertEqual([e['state'] for e in resumed['entries']], ['completed', 'completed'])
        self.assertEqual(len(calls), 3)

    def test_half_written_evaluation_is_judged_again_not_fatal(self):
        document, path = self.job(self.cpu, 'half-written')
        commands = []
        def popen(command, cwd, stdout, stderr, env):
            commands.append(command)
            if 'judge' in command:
                run = Path(command[command.index('--run') + 1])
                return Process(code=0, done=lambda: (run / 'evaluation.json').write_text('{"verdict": "evaluated"}'))
            self.finished(self.run_dir(self.cpu, command), evaluation='{"verdict": "eval')
            return Process(code=0)
        self.execute(document, path, popen)
        entry = document['entries'][0]
        self.assertEqual(entry['state'], 'completed')
        self.assertEqual([c[2] for c in commands], ['--case', 'judge'])     # the agent ran once
        self.assertEqual(commands[1][commands[1].index('--run') + 1], entry['run'])

    def test_keyboard_interrupt_while_finishing_still_stops_every_session(self):
        document, path = self.job(self.cpu, 'interrupt', attempts=2)
        processes = []
        def popen(command, cwd, stdout, stderr, env):
            self.run_dir(self.cpu, command)
            processes.append(Process(code=0, polls=0 if not processes else 1000))
            return processes[-1]
        with patch('jobs._finish_entry', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.execute(document, path, popen, concurrency=2)
        self.assertTrue(processes[1].terminated)
        self.assertEqual(document['entries'][1]['state'], 'pending')
        self.assertNotIn('scheduler_error', document['entries'][0])

    def test_a_finished_session_is_never_retried_after_an_infrastructure_failure(self):
        """Once agent_run.json exists, an infrastructure failure recorded after it (e.g. the final cleanup raised)
        keeps the recorded outcome; only a session that never finished is retried."""
        failure = json.dumps({'phase': 'judge', 'status': 'failed',
                              'failure': {'kind': 'infrastructure', 'exception_type': 'DockerError'}})
        finished = {'status': 'succeeded', 'error_type': None}
        for name, files, expected, launches in (
                ('judged', {'agent_run.json': finished, 'evaluation.json': {'verdict': 'evaluated'}}, 'completed', 1),
                ('deferred', {'agent_run.json': {**finished, 'evaluation_deferred': True}}, 'awaiting_judge', 1),
                ('unfinished', {}, 'completed', 2)):
            with self.subTest(name=name):
                document, path = self.job(self.cpu, 'infra-' + name)
                runs = []
                def popen(command, cwd, stdout, stderr, env):
                    run = self.run_dir(self.cpu, command)
                    runs.append(run)
                    if len(runs) > 1:                       # the retry of a session that never finished
                        return Process(code=0, done=lambda: self.finished(run))
                    for filename, content in files.items():
                        (run / filename).write_text(json.dumps(content))
                    (run / 'attempt.json').write_text(failure)
                    return Process(code=1)
                self.execute(document, path, popen, retries=1)
                entry = document['entries'][0]
                self.assertEqual((entry['state'], len(runs)), (expected, launches))
                self.assertEqual(entry['run'], str(runs[-1]))
                self.assertEqual(entry['retries'], launches - 1)

    def test_an_interrupted_job_keeps_the_outcome_of_a_session_that_already_finished(self):
        document, path = self.job(self.cpu, 'interrupt-finished', attempts=4)
        processes = []
        def popen(command, cwd, stdout, stderr, env):
            run = self.run_dir(self.cpu, command)
            if len(processes) == 1:                         # stopped while judging its finished session
                (run / 'agent_run.json').write_text(json.dumps({'status': 'succeeded', 'error_type': None}))
            elif len(processes) == 2:                       # unreadable: confined, the other cleanup goes on
                (run / 'agent_run.json').write_text('{"status": "succ')
            elif len(processes) == 3:                       # cut off by a transient provider failure: retried
                (run / 'agent_run.json').write_text(json.dumps({'status': 'failed', 'error_type': 'provider_rate_limit'}))
            processes.append(Process(code=0, polls=0 if not processes else 1000))
            return processes[-1]
        with patch('jobs._finish_entry', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.execute(document, path, popen, concurrency=4)
        self.assertTrue(all(p.terminated for p in processes[1:]))
        expected = ['rejudge', 'scheduler_error', 'pending']
        self.assertEqual([e['state'] for e in document['entries'][1:]], expected)
        self.assertIn('JSONDecodeError', document['entries'][2]['scheduler_error'])
        self.assertEqual((document['entries'][3]['retries'], document['entries'][3]['error_type']), (1, 'provider_rate_limit'))
        resumed = json.loads(path.read_text())
        self.assertEqual([e['state'] for e in resumed['entries'][1:]], expected)

    def test_a_finished_agent_record_is_judged_again_never_restarted(self):
        # Whatever the agent's outcome: a session that hit its deadline or ended with an error is judged too.
        for state in ('running', 'pending', 'scheduler_error'):
            for attempt, (status, kind) in ((a, o) for a in (None, 'finalize', 'judge') for o in (
                    ('succeeded', None), ('timeout', 'timeout'), ('failed', 'agent_error'))):
                with self.subTest(state=state, attempt=attempt, status=status):
                    document, path = self.job(self.cpu, f'finished-{state}-{attempt}-{status}')
                    entry = document['entries'][0]
                    run = jobs.run_path(self.root, document, entry)
                    run.mkdir(parents=True)
                    # Stopped after agent_run.json was committed, before or during its judge phase.
                    (run / 'agent_run.json').write_text(json.dumps({'status': status, 'error_type': kind}))
                    if attempt:
                        (run / 'attempt.json').write_text(json.dumps({'phase': attempt, 'status': 'failed'}))
                    entry.update(state=state, run=str(run), pid=None)
                    commands = []
                    def popen(command, cwd, stdout, stderr, env):
                        commands.append(command)
                        return Process(code=0, done=lambda: (run / 'evaluation.json').write_text('{"verdict": "evaluated"}'))
                    self.execute(document, path, popen)
                    self.assertEqual([c[2] for c in commands], ['judge'])
                    self.assertEqual((entry['state'], entry['run']), ('completed', str(run)))
                    self.assertNotIn('restarts', entry)

    def gpu_line(self, index='0'):
        return SimpleNamespace(stdout=f'{index}, GPU-{index}, NVIDIA GeForce RTX 4090, 24564, 0, 0\n')

    def gpu_run(self, command, cwd, stdout, stderr, env):
        run = self.run_dir(self.gpu, command)
        return Process(code=0, done=lambda: self.finished(run))

    def test_a_gpu_query_that_fails_once_skips_nothing(self):
        import subprocess
        document, path = self.job(self.gpu, 'gpu-once', inventory=[{'index': '0', 'class': 'reference24', 'idle': True}])
        with patch('jobs.subprocess.run', side_effect=[subprocess.TimeoutExpired('nvidia-smi', 10), self.gpu_line()]):
            launch = self.execute(document, path, self.gpu_run)
        entry = document['entries'][0]
        self.assertEqual((entry['state'], entry['skip_reason'], launch.call_count), ('completed', None, 1))
        self.assertEqual(entry['gpus'], ['0'])

    def test_a_gpu_query_that_keeps_failing_stops_with_the_entry_pending(self):
        import subprocess
        document, path = self.job(self.gpu, 'gpu-fails', inventory=[{'index': '0', 'class': 'reference24', 'idle': True}])
        failure = subprocess.CalledProcessError(15, 'nvidia-smi')
        with patch('jobs.subprocess.run', side_effect=failure) as query:
            launch = self.execute(document, path, self.gpu_run)
        launch.assert_not_called()
        self.assertEqual(query.call_count, jobs.GPU_QUERY_ATTEMPTS)
        self.assertEqual(document['entries'][0]['state'], 'pending')
        self.assertTrue(document['waiting_for_resources'])
        self.assertIn('CalledProcessError', document['gpu_inventory_error'])
        resumed = json.loads(path.read_text())
        self.assertEqual(resumed['entries'][0]['state'], 'pending')

    def test_a_machine_without_nvidia_smi_still_skips_gpu_cases(self):
        document, path = self.job(self.gpu, 'no-nvidia', inventory=[{'index': '0', 'class': 'reference24', 'idle': True}])
        with patch('jobs.subprocess.run', side_effect=FileNotFoundError('nvidia-smi')):
            launch = self.execute(document, path, self.gpu_run)
        launch.assert_not_called()
        self.assertEqual(document['entries'][0]['state'], 'skipped')
        self.assertIn('this machine has 0', document['entries'][0]['skip_reason'])

    def test_the_runners_failed_gpu_query_is_retried_but_a_missing_nvidia_smi_is_not(self):
        import subprocess
        from agents.runner import _select_gpus
        gpu = {'index': '0', 'class': 'reference24', 'idle': True, 'free_memory_mb': 24564, 'utilization': 0}
        for error, raised, expected, launches in ((subprocess.TimeoutExpired('nvidia-smi', 10), jobs.GpuQueryError, 'completed', 2),
                                                  (FileNotFoundError('nvidia-smi'), ValueError, 'failed', 1)):
            with self.subTest(error=type(error).__name__):
                with patch('jobs.subprocess.run', side_effect=error), self.assertRaises(raised) as caught:
                    _select_gpus(SimpleNamespace(gpus='0', allow_nonreference_gpu=False), self.gpu['oj'], False)
                # sandbox_runner turns it into a usage error and exits before attempt.json or the run directory exist
                message = f'sandbox_runner.py: error: {caught.exception}\n'.encode()
                document, path = self.job(self.gpu, 'own-query-' + type(error).__name__)
                calls = []
                def popen(command, cwd, stdout, stderr, env):
                    calls.append(command)
                    if len(calls) == 1:
                        stdout.write(message)
                        stdout.flush()
                        return Process(code=2)
                    return self.gpu_run(command, cwd, stdout, stderr, env)
                self.execute(document, path, popen, inventory=[gpu])
                entry = document['entries'][0]
                self.assertEqual((entry['state'], len(calls)), (expected, launches))

    @staticmethod
    def interrupted(run, **changes):
        """attempt.json of a runner stopped mid-session by SIGINT/SIGTERM/SIGHUP: its cleanup recorded the interrupt."""
        (run / 'logs').mkdir(parents=True, exist_ok=True)
        (run / 'attempt.json').write_text(json.dumps({'phase': 'agent', 'status': 'failed', **changes, 'failure': {
            'phase': 'agent', 'exception_type': 'KeyboardInterrupt', 'kind': 'interrupted', 'retryable': False}}))

    def test_an_interrupted_attempt_restarts_on_resume_using_no_retry(self):
        """Hard rule 2: an attempt interrupted mid-session (no agent_run.json) is the run that may run again; with
        agent_run.json its recorded outcome stands."""
        for state in ('pending', 'running', 'failed'):      # failed: what resume made of it before this change
            with self.subTest(state=state):
                document, path = self.job(self.cpu, 'interrupted-' + state)
                entry = document['entries'][0]
                run = jobs.run_path(self.root, document, entry)
                self.interrupted(run)
                entry.update(state=state, run=str(run), pid=None, error_type='interrupted' if state == 'failed' else None)
                commands = []
                def popen(command, cwd, stdout, stderr, env):
                    commands.append(command)
                    return Process(code=0, done=lambda: self.finished(self.run_dir(self.cpu, command)))
                self.execute(document, path, popen)
                self.assertEqual([c[c.index('--run-id') + 1] for c in commands], [run.name + '-restart1'])
                self.assertEqual((entry['state'], entry['interrupted_runs'], entry['retries']), ('completed', [str(run)], 0))
                self.assertTrue((run / 'attempt.json').is_file())          # the partial record is kept
        document, path = self.job(self.cpu, 'interrupted-judging')
        entry = document['entries'][0]
        run = jobs.run_path(self.root, document, entry)
        self.interrupted(run, phase='judge')
        (run / 'agent_run.json').write_text(json.dumps({'status': 'succeeded', 'error_type': None}))
        entry.update(state='running', run=str(run), pid=None)
        commands = []
        def judge(command, cwd, stdout, stderr, env):
            commands.append(command)
            return Process(code=0, done=lambda: (run / 'evaluation.json').write_text('{"verdict": "evaluated"}'))
        self.execute(document, path, judge)
        self.assertEqual(([c[2] for c in commands], entry['state'], entry.get('restarts')), (['judge'], 'completed', None))

    def test_a_runner_stopped_while_its_job_runs_restarts_in_the_same_execution(self):
        document, path = self.job(self.cpu, 'stopped-runner')
        commands = []
        def popen(command, cwd, stdout, stderr, env):
            commands.append(command)
            run = self.run_dir(self.cpu, command)
            if len(commands) == 1:                  # stopped by SIGTERM: it cleans up and exits by the signal
                self.interrupted(run)
                return Process(code=-15)
            return Process(code=0, done=lambda: self.finished(run))
        self.execute(document, path, popen)
        entry = document['entries'][0]
        first = commands[0][commands[0].index('--run-id') + 1]
        self.assertEqual([c[c.index('--run-id') + 1] for c in commands], [first, first + '-restart1'])
        self.assertEqual((entry['state'], entry['retries'], entry['restarts']), ('completed', 0, 1))

    def test_a_hangup_stops_the_job_like_sigterm_unless_nohup_ignores_it(self):
        import signal
        received = []
        previous = signal.signal(signal.SIGHUP, lambda number, frame: received.append(number))   # never the default
        self.addCleanup(signal.signal, signal.SIGHUP, previous)
        guard = signal.getsignal(signal.SIGHUP)
        class Hangup(Process):
            def poll(self):
                os.kill(os.getpid(), signal.SIGHUP)    # the terminal is lost while the session runs
                self.polls += 1
                return None if self.polls < 50 else 0  # ends (and the test fails) if the job ignored it
        processes = []
        def popen(command, cwd, stdout, stderr, env):
            self.run_dir(self.cpu, command)
            processes.append(Hangup())
            return processes[-1]
        document, path = self.job(self.cpu, 'hangup')
        with self.assertRaises(SystemExit) as caught:
            self.execute(document, path, popen)
        self.assertEqual(caught.exception.code, 128 + signal.SIGHUP)
        self.assertTrue(processes[0].terminated)              # its runner is stopped as on SIGTERM
        self.assertEqual((document['entries'][0]['state'], received), ('pending', []))
        self.assertIs(signal.getsignal(signal.SIGHUP), guard)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)          # under nohup the job carries on
        processes.clear()
        def ignored(command, cwd, stdout, stderr, env):
            run = self.run_dir(self.cpu, command)
            processes.append(Process(code=0, polls=1, done=lambda: (os.kill(os.getpid(), signal.SIGHUP), self.finished(run))))
            return processes[-1]
        document, path = self.job(self.cpu, 'nohup')
        self.execute(document, path, ignored)
        self.assertEqual(document['entries'][0]['state'], 'completed')
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)

    def killed_gpu_runner(self, document, path, reap, code=-9, interrupted=False, inventory=None):
        """Run a GPU job whose first runner dies by a signal, with reap_orphan replaced by `reap`."""
        gpu = {'index': '0', 'class': 'reference24', 'idle': True, 'free_memory_mb': 24564, 'utilization': 0}
        commands = []
        def popen(command, cwd, stdout, stderr, env):
            commands.append(command)
            run = self.run_dir(self.gpu, command)
            if len(commands) == 1:
                if interrupted:
                    self.interrupted(run)
                else:                               # SIGKILL: no cleanup, the attempt still says running
                    (run / 'attempt.json').write_text(json.dumps({'phase': 'agent', 'status': 'running'}))
                return Process(code=code)
            return Process(code=0, done=lambda: self.finished(run))
        with patch('agents.recovery.reap_orphan', side_effect=reap):
            self.execute(document, path, popen, inventory=inventory or [gpu])
        return commands

    def test_a_runner_killed_by_a_signal_is_reaped_before_its_gpu_is_released(self):
        import fcntl
        reaped = []
        def reap(run, *, by):
            if by == 'jobs resume':                 # the resume pass over records, before anything starts
                return None
            with (self.root / 'home/.abench/gpu-locks/gpu-0.lock').open('a') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held = False
                except BlockingIOError:
                    held = True
            reaped.append((run.name, by, held))
            return {'running': ['agent-cid']}
        document, path = self.job(self.gpu, 'killed')
        commands = self.killed_gpu_runner(document, path, reap)
        entry = document['entries'][0]
        self.assertEqual(reaped, [(Path(entry['run']).name, 'jobs', True)])      # while the job still held GPU 0
        self.assertEqual((len(commands), entry['state'], entry['returncode']), (1, 'failed', -9))   # as before
        self.assertNotIn('reap_error', entry)

    def test_a_failed_reap_keeps_the_gpu_from_other_work_and_the_entry_from_restarting(self):
        from runtime.transport import DockerError
        def reap(run, *, by):
            if by == 'jobs':                        # when the runner dies; the resume pass finds nothing yet
                raise DockerError('Cannot connect to the Docker daemon')
        for interrupted, expected in ((False, 'failed'), (True, 'scheduler_error')):
            with self.subTest(interrupted=interrupted):
                document, path = self.job(self.gpu, f'reap-fails-{interrupted}', attempts=2)
                code = -15 if interrupted else -9
                commands = self.killed_gpu_runner(document, path, reap, code=code, interrupted=interrupted)
                first, second = document['entries']
                self.assertEqual(len(commands), 1)       # GPU 0 stayed leased: nothing else started on it
                self.assertEqual((first['state'], first['reap_error']), (expected, 'DockerError: Cannot connect to the Docker daemon'))
                self.assertEqual(second['state'], 'pending')
                self.assertTrue(document['waiting_for_resources'])
                self.assertNotIn('restarts', first)

    def test_an_unreadable_attempt_record_stops_only_its_entry(self):
        document, path = self.job(self.cpu, 'unreadable-attempt', attempts=2)
        broken, other = document['entries']
        run = jobs.run_path(self.root, document, broken)
        run.mkdir(parents=True)
        (run / 'attempt.json').write_text('{"status": "runn')
        broken.update(state='running', run=str(run), pid=None)
        launch = self.execute(document, path, lambda command, cwd, stdout, stderr, env: Process(
            code=0, done=lambda: self.finished(self.run_dir(self.cpu, command))))
        self.assertEqual(launch.call_count, 1)
        self.assertEqual((broken['state'], other['state']), ('scheduler_error', 'completed'))
        self.assertIn('JSONDecodeError', broken['scheduler_error'])

    def test_each_child_runs_under_the_jobs_lease_of_its_gpus(self):
        """The scheduler leases a child's GPUs and names them in ABENCH_GPU_LEASE, so the child's own lease (jobs.gpu_lease)
        does not fail against its parent; a CPU child gets an empty value, never an inherited one."""
        from agents.lifecycle import host_name
        gpu = {'index': '0', 'class': 'reference24', 'idle': True, 'free_memory_mb': 24564, 'utilization': 0}
        for row, expected in ((self.gpu, '0'), (self.cpu, '')):
            with self.subTest(case=row['id']), patch.dict('os.environ', {'ABENCH_GPU_LEASE': '7'}):
                document, path = self.job(row, 'lease-' + row['id'])
                leases = []
                def popen(command, cwd, stdout, stderr, env):
                    leases.append(env['ABENCH_GPU_LEASE'])
                    return Process(code=0, done=lambda: self.finished(self.run_dir(row, command)))
                self.execute(document, path, popen, inventory=[gpu])
                self.assertEqual(leases, [expected])
                self.assertEqual((document['entries'][0]['state'], document['entries'][0]['host']), ('completed', host_name()))

    def test_resume_keeps_hardware_skips_unless_asked_to_retry_them_and_never_reruns_failed_ones(self):
        """The first execution checks the plan's skips again (they come from an unchecked GPU query). A later resume
        leaves a hardware skip as it is, since the operator may have run that case in another job meanwhile (it would
        run twice); --retry-skipped (retry_skipped=True) checks it again."""
        document, path = self.job(self.gpu, 'reconsider', attempts=2)
        self.assertEqual([e['state'] for e in document['entries']], ['skipped', 'skipped'])
        document['entries'][1].update(state='failed')
        document['entries'][0]['skip_reason'] = 'from the plan'
        launch = self.execute(document, path, self.gpu_run, inventory=[])
        launch.assert_not_called()                      # still no card: skipped again, with a fresh reason
        self.assertEqual([e['state'] for e in document['entries']], ['skipped', 'failed'])
        self.assertIn('this machine has 0', document['entries'][0]['skip_reason'])
        gpu = {'index': '0', 'class': 'reference24', 'idle': True, 'free_memory_mb': 24564, 'utilization': 0}
        resumed = json.loads(path.read_text())
        kept = json.loads(json.dumps(resumed['entries'][0]))
        launch = self.execute(resumed, path, self.gpu_run, inventory=[gpu], retry_skipped=False)
        launch.assert_not_called()                      # a card is there now, but the skip stands
        self.assertEqual(resumed['entries'][0], kept)   # left as it was: no run path, no new reason
        self.assertEqual(json.loads(path.read_text())['entries'][0], kept)
        self.assertEqual([e['state'] for e in resumed['entries']], ['skipped', 'failed'])
        launch = self.execute(resumed, path, self.gpu_run, inventory=[gpu], retry_skipped=True)
        self.assertEqual(launch.call_count, 1)
        self.assertEqual([e['state'] for e in resumed['entries']], ['completed', 'failed'])

    def test_resume_checks_skips_for_the_jobs_own_conditions_again(self):
        """A missing credential and the GPU-hour cap are checked again on every resume; a skip for this machine's
        hardware or one written by hand (a case moved to another job) stays. A job document written before
        retry_skipped existed (no new field: nothing new is persisted) resumes the same way."""
        document, path = self.job(self.cpu, 'own-conditions', attempts=4)
        reasons = [jobs.MISSING_CREDENTIAL + 'ABENCH_TEST_KEY', jobs.GPU_HOURS_CAP,
                   'needs 1 reference24 GPU(s); this machine has 0', 'moved to job dsh-other']
        for entry, reason in zip(document['entries'], reasons):
            entry.update(state='skipped', skip_reason=reason)
        self.assertEqual([jobs.transient_skip(e) for e in document['entries']], [True, True, False, False])
        self.assertFalse(jobs.transient_skip({'state': 'skipped', 'skip_reason': None}))
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(document))          # as an older job.json, read back as resume reads it
        resumed = jobs.load(path)
        stay = json.loads(json.dumps(resumed['entries'][2:]))
        launch = self.execute(resumed, path, lambda command, cwd, stdout, stderr, env: Process(
            code=0, done=lambda: self.finished(self.run_dir(self.cpu, command))), retry_skipped=False)
        self.assertEqual(launch.call_count, 2)
        self.assertEqual([e['state'] for e in resumed['entries']], ['completed', 'completed', 'skipped', 'skipped'])
        self.assertEqual(resumed['entries'][2:], stay)
        self.assertEqual(jobs.load(path)['entries'][2:], stay)


class GpuLeaseTests(unittest.TestCase):
    """Direct commands take the scheduler's per-GPU lock files (~/.abench/gpu-locks/gpu-N.lock) for the GPUs they are
    given, fail at once when another process holds one, and skip the GPUs their parent already leased for them."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.locks = self.root / 'home/.abench/gpu-locks'
        environment = {k: v for k, v in os.environ.items() if k != 'ABENCH_GPU_LEASE'}
        for target in (patch('pathlib.Path.home', return_value=self.root / 'home'),
                       patch.dict('os.environ', environment, clear=True)):
            target.start()
            self.addCleanup(target.stop)

    def hold(self, gpu):
        """Another process holds the lease of `gpu`, as a job's scheduler or `flock gpu-N.lock ./abench ...` does."""
        import subprocess
        self.locks.mkdir(parents=True, exist_ok=True)
        holder = subprocess.Popen([sys.executable, '-c', 'import fcntl, sys, time; f = open(sys.argv[1], "a"); '
                                   'fcntl.flock(f, fcntl.LOCK_EX); print("held", flush=True); time.sleep(120)',
                                   str(self.locks / f'gpu-{gpu}.lock')], stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.stdout.close)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), 'held')

    def run_agent(self, gpus, on_start=None):
        """agents.runner.run with --gpus; the fake environment calls on_start and stops the run when it is started.
        Returns (the error that stopped it, whether the environment was constructed)."""
        from unittest.mock import Mock
        from agents.runner import run
        self.runs = getattr(self, 'runs', 0) + 1
        args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu', run_id=f'lease-{self.runs}',
                               backend='docker', smoke=False, harness='mock', network='none', model=None, base_url=None,
                               allow_private_model_endpoint=False, claude_model=None, dry_run=False, gpus=gpus,
                               hidden_key_file=None, defer_evaluation=True, result_root=str(self.root / 'runs'),
                               papers_index=None, models_dir=None, image='task-image', pass_env=[], claude_effort=None,
                               claude_max_budget_usd=None, attempt=1, claude_bin='claude')
        environment = Mock()
        environment.default_path.return_value = '/usr/bin:/bin'
        def start():
            if on_start:
                on_start()
            raise RuntimeError('environment started')
        environment.start.side_effect = start
        environment.record = {}
        def construct(args, paths, *rest, **kwargs):
            environment.paths = paths
            return environment
        def view(case, oj, target, **kwargs):
            target.mkdir(parents=True)
            return {}
        construct_mock = Mock(side_effect=construct)
        with contextlib.ExitStack() as stack:
            for target, replacement in (
                    ('agents.runner.DockerAgentEnvironment', construct_mock),
                    ('images.image_attestation', Mock(return_value={'locked': True})),
                    ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                    ('catalog.snapshot', Mock(return_value={})),
                    ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                    ('sandbox_runner.paper_index_info', Mock(return_value=None)),
                    ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                stack.enter_context(patch(target, replacement))
            try:
                run(args)
            except Exception as error:
                return error, construct_mock.called
        self.fail('the run did not stop')

    def test_a_direct_run_fails_before_anything_when_another_process_holds_its_gpu(self):
        import jobs
        self.hold('1')
        error, constructed = self.run_agent('1')
        self.assertIsInstance(error, jobs.GpuLeaseError)
        self.assertRegex(str(error), r'GPU 1 is leased by another process .*ABENCH_GPU_LEASE=1')
        self.assertFalse(constructed)
        self.assertFalse((self.root / 'runs').exists())            # no run directory, no attempt record

    def test_a_run_under_its_parents_lease_skips_it_and_a_free_gpu_is_leased_while_the_run_works(self):
        import fcntl
        self.hold('1')
        with patch.dict(os.environ, {'ABENCH_GPU_LEASE': '1'}):       # the scheduler's child, or under `flock`
            error, constructed = self.run_agent('1')
        self.assertEqual((str(error), constructed), ('environment started', True))
        held = []
        def probe():                                              # a second open file description conflicts
            with (self.locks / 'gpu-2.lock').open('a') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.append(sorted(jobs._LEASED))
        error, _ = self.run_agent('2', on_start=probe)
        self.assertEqual((str(error), held), ('environment started', [['2']]))
        self.assertEqual(jobs._LEASED, set())
        with (self.locks / 'gpu-2.lock').open('a') as handle:     # released when the run ends
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_leases_are_reentrant_in_one_process_and_cpu_commands_take_none(self):
        import jobs
        with jobs.gpu_lease('3'), jobs.gpu_lease(['3']):          # recover judges in-process under its own lease
            self.assertEqual(jobs._LEASED, {'3'})
        with jobs.gpu_lease(None), jobs.gpu_lease(''), jobs.gpu_lease([]):
            pass
        self.assertEqual(jobs._LEASED, set())
        error, _ = self.run_agent(None)                           # a CPU run
        self.assertEqual(str(error), 'environment started')
        self.assertEqual(sorted(p.name for p in self.locks.iterdir()), ['gpu-3.lock'])   # only the GPU lease above
        with self.assertRaisesRegex(ValueError, 'invalid GPU index'):
            with jobs.gpu_lease('../0'):
                pass
        self.assertFalse((self.locks.parent / '0.lock').exists())


if __name__ == '__main__':
    unittest.main()
