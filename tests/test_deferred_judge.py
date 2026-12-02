"""Deferred CLI judging preserves immutable records and the original agent's scoring restrictions."""
import contextlib
import copy
import io
import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import abench
import catalog
import hashlib
import oj_eval
from agents.scoring import apply_agent_attestation
from agents.lifecycle import host_name as abench_host
from judge_log import read_log


class DeferredJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        home = patch('pathlib.Path.home', return_value=self.root / 'home')   # GPU leases and the re-judge archive
        home.start()
        self.addCleanup(home.stop)
        self.run = self.root / 'run'
        self.run.mkdir()
        (self.run / '.operator.lock').touch()        # the run lock the runner (and abench judge) takes
        self.submission = self.run / 'submission'
        self.submission.mkdir()
        (self.submission / 'model.py').write_text('def predict(x): return x\n')
        self.key = self.root / 'hidden.key'
        self.key.write_text('00' * 32 + '\n')
        self.key.chmod(0o600)
        self.record = {'case_id': 'DS-GBM-001', 'run_mode': 'benchmark', 'isolation': 'container',
                       'status': 'succeeded', 'network': {'mode': 'none'}, 'budget': {'over_budget': False},
                       'catalog': {'leaderboard': 'all'},
                       'run_config': {'suite': catalog.suite_definition('all')[1],
                                      'run_lock': {'case': catalog.case_lock('DS-GBM-001')}},
                       'sandbox': {'backend': 'docker', 'verified': True, 'resources_enforced': True,
                                   'platform': 'linux/amd64', 'image_attestation': {'locked': True},
                                   'allocated_gpus': ['2'], 'hardware_matches':True},
                       'submission': {'tree_sha256': oj_eval.tree_hash(self.submission)}}
        self.save_record()

    def tearDown(self):
        self.temp.cleanup()

    def save_record(self):
        (self.run / 'agent_run.json').write_text(json.dumps(self.record))

    def invoke(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return abench.main(['judge', '--run', str(self.run), '--hidden-key-file', str(self.key), *extra])

    def test_legacy_deferred_judge_succeeds_once_and_preserves_placeholder(self):
        placeholder = {'verdict': 'not_evaluated', 'scorable': False, 'note': '--defer-evaluation'}
        (self.run / 'evaluation.json').write_text(json.dumps(placeholder))
        result = {'verdict': 'evaluated', 'scorable': True, 'metrics': {'accuracy': .8}}
        with patch('oj_eval.evaluate', return_value=result) as evaluate:
            self.assertEqual(self.invoke(), 0)
            args, kwargs = evaluate.call_args
            self.assertEqual(args[3], 'benchmark')
            self.assertEqual(kwargs['gpus'], ['2'])
            self.assertEqual(kwargs['backend'], 'docker')
            frozen = (self.run / 'evaluation.json').read_bytes()
            self.assertEqual(json.loads((self.run / 'evaluation.deferred.json').read_text()), placeholder)
            final = json.loads(frozen)
            self.assertEqual(final['metrics'], {'accuracy': .8})
            self.assertEqual(len(final['agent_run_sha256']), 64)
            with self.assertRaisesRegex(ValueError, 'immutable'):
                self.invoke()
            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual((self.run / 'evaluation.json').read_bytes(), frozen)

    def test_new_deferred_run_has_no_placeholder_and_honors_explicit_gpu(self):
        with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}) as evaluate:
            self.assertEqual(self.invoke('--gpus', '3'), 0)
            self.assertEqual(evaluate.call_args.kwargs['gpus'], '3')
        self.assertFalse((self.run / 'evaluation.deferred.json').exists())

    def test_judging_on_a_gpu_another_process_holds_fails_before_evaluating(self):
        """The judge leases the GPUs its containers get (--gpus, else the run's own allocation) like a job does."""
        import subprocess
        lock = self.root / 'home/.abench/gpu-locks/gpu-2.lock'
        lock.parent.mkdir(parents=True)
        holder = subprocess.Popen([sys.executable, '-c', 'import fcntl, sys, time; f = open(sys.argv[1], "a"); '
                                   'fcntl.flock(f, fcntl.LOCK_EX); print("held", flush=True); time.sleep(120)', str(lock)],
                                  stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.stdout.close)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual(holder.stdout.readline().strip(), 'held')
        environment = {k: v for k, v in os.environ.items() if k != 'ABENCH_GPU_LEASE'}
        with patch.dict(os.environ, environment, clear=True), patch('oj_eval.evaluate') as evaluate:
            for extra in ((), ('--gpus', '2')):
                with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, 'GPU 2 is leased by another process'):
                    self.invoke(*extra)
            evaluate.assert_not_called()
        self.assertFalse((self.run / 'evaluation.json').exists())
        # Under the operator's `flock gpu-2.lock` wrapper, which names the card it holds.
        with patch.dict(os.environ, {'ABENCH_GPU_LEASE': '2'}), \
             patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
            self.assertEqual(self.invoke(), 0)

    def test_a_hangup_stops_the_judge_cleanly_and_releases_its_gpu_lease(self):
        import fcntl
        import signal
        previous = signal.signal(signal.SIGHUP, lambda number, frame: None)    # never the default
        self.addCleanup(signal.signal, signal.SIGHUP, previous)
        guard = signal.getsignal(signal.SIGHUP)
        def lost_terminal(*args, **kwargs):
            os.kill(os.getpid(), signal.SIGHUP)
            time.sleep(5)
        environment = {k: v for k, v in os.environ.items() if k != 'ABENCH_GPU_LEASE'}
        with patch.dict(os.environ, environment, clear=True), patch('oj_eval.evaluate', side_effect=lost_terminal), \
             self.assertRaises(KeyboardInterrupt):
            self.invoke('--gpus', '2')
        self.assertFalse((self.run / 'evaluation.json').exists())
        self.assertIs(signal.getsignal(signal.SIGHUP), guard)
        with (self.root / 'home/.abench/gpu-locks/gpu-2.lock').open('a') as handle:    # the lease was released
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_smoke_mode_never_becomes_benchmark(self):
        self.record.update(run_mode='smoke', isolation='host_soft')
        self.record['sandbox'].update(backend='host')
        self.save_record()
        with patch('oj_eval.evaluate', return_value={'verdict': 'smoke_unscored', 'scorable': True}) as evaluate:
            self.assertEqual(self.invoke('--backend', 'docker'), 0)
            self.assertEqual(evaluate.call_args.args[3], 'smoke')
            self.assertIsNone(evaluate.call_args.args[2])
        self.assertFalse(json.loads((self.run / 'evaluation.json').read_text())['scorable'])

    def test_open_network_and_original_host_isolation_cannot_be_promoted(self):
        for restriction in ('open', 'host'):
            with self.subTest(restriction=restriction):
                if restriction == 'open':
                    self.record['network']['mode'] = 'open'
                else:
                    self.record['network']['mode'] = 'none'
                    self.record['isolation'] = 'host_soft'
                    self.record['sandbox']['backend'] = 'host'
                self.save_record()
                with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
                    self.assertEqual(self.invoke('--backend', 'docker'), 0)
                output = self.run / 'evaluation.json'
                self.assertFalse(json.loads(output.read_text())['scorable'])
                output.unlink()

    def test_judging_holds_the_run_lock_and_records_itself_for_reaping(self):
        """abench judge takes the run lock as the runner does, gives its containers the run's owner label and records
        the judging in attempt.json until it ends (agents.recovery.reap_orphan)."""
        from agents import recovery
        label = 'DS-GBM-001-r1-0a1b2c3d'
        self.record['sandbox']['run_label'] = label
        self.save_record()
        (self.run / 'attempt.json').write_text(json.dumps({'status': 'finished', 'phase': 'awaiting_judge', 'phases': []}))
        with recovery.run_lock(self.run), patch('oj_eval.evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'in use'):
                self.invoke()
            evaluate.assert_not_called()
        during = {}
        def judge(*args, **kwargs):
            during.update(json.loads((self.run / 'attempt.json').read_text())['judging'])
            return {'verdict': 'evaluated', 'scorable': True}
        with patch('oj_eval.evaluate', side_effect=judge) as evaluate:
            self.assertEqual(self.invoke(), 0)
        self.assertEqual(evaluate.call_args.kwargs['owner'], label)
        self.assertEqual((during['owner'], 'finished_at' in during), (label, False))
        after = json.loads((self.run / 'attempt.json').read_text())
        self.assertEqual((after['status'], after['judging']['started_at']), ('finished', during['started_at']))
        self.assertIn('finished_at', after['judging'])

    @patch.dict(os.environ, {'ABENCH_STRICT': '1'})   # release mode
    def test_judging_needs_the_case_lock_the_run_started_with(self):
        """A deferred judge never scores an older run with a changed case or an unknown suite."""
        changed = copy.deepcopy(self.record)
        changed['run_config']['run_lock']['case']['judge_sha256'] = '0' * 64      # metrics.py changed since the run
        reseeded = copy.deepcopy(self.record)
        reseeded['run_config']['run_lock']['case']['oj_sha256'] = '0' * 64        # e.g. oj.yaml seeds edited by hand
        for alteration, message in ((changed, 'changed since the run started .judge_sha256.'),
                                    (reseeded, 'changed since the run started .oj_sha256.'),
                                    ({**self.record, 'run_config': {'suite': 'all@1999.01'}}, 'unknown suite'),
                                    ({**self.record, 'run_config': {}}, 'names no suite')):
            with self.subTest(message=message):
                self.record = alteration
                self.save_record()
                with patch('oj_eval.evaluate') as evaluate:
                    with self.assertRaisesRegex(ValueError, message):
                        self.invoke()
                    evaluate.assert_not_called()
                self.assertFalse((self.run / 'evaluation.json').exists())

    def test_records_from_before_the_lock_are_checked_against_their_suite(self):
        del self.record['run_config']['run_lock']
        self.save_record()
        with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}) as evaluate:
            self.assertEqual(self.invoke(), 0)
            evaluate.assert_called_once()

    def test_only_an_infrastructure_judge_failure_is_judged_again(self):
        out = self.run / 'evaluation.json'
        final = {'verdict': 'judge_error', 'scorable': False, 'error': 'judge container configuration rejected',
                 'failure': {'phase': 'judge', 'exception_type': 'RuntimeError', 'kind': 'judge_error',
                             'retryable': False}}
        out.write_text(json.dumps(final))
        with patch('oj_eval.evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'immutable'):
                self.invoke()
            evaluate.assert_not_called()
        failed = {'verdict': 'judge_error', 'scorable': False, 'error': 'Docker archive transfer timed out after 120s',
                  'failure': {'phase': 'judge', 'exception_type': 'DockerError', 'kind': 'judge_infrastructure',
                              'retryable': True}}
        out.write_text(json.dumps(failed))
        with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
            self.assertEqual(self.invoke(), 0)
        self.assertEqual(json.loads((self.run / 'evaluation.judge-error-1.json').read_text()), failed)
        self.assertEqual(json.loads(out.read_text())['verdict'], 'evaluated')
        with self.assertRaisesRegex(ValueError, 'immutable'):
            self.invoke()

    def test_an_explicit_rejudge_leaves_a_normal_record_and_archives_the_previous_one_outside_the_run(self):
        """Hard rule 4: the run keeps a normal-looking evaluation.json (no supersedes, no superseded files); the
        replaced record goes to the private host-side archive with the reason."""
        out = self.run / 'evaluation.json'
        final = {'verdict': 'submission_invalid', 'scorable': True, 'errors': ['old report rule']}
        out.write_text(json.dumps(final))
        before = out.read_bytes()
        archive = self.root / 'archive'
        with patch.dict(os.environ, {'ABENCH_REJUDGE_ARCHIVE': str(archive)}):
            with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
                with self.assertRaisesRegex(ValueError, 'immutable'):
                    self.invoke()
                self.assertEqual(self.invoke('--rejudge', 'report rule relaxed'), 0)
            current = json.loads(out.read_text())
            self.assertEqual(current['verdict'], 'evaluated')
            self.assertNotIn('supersedes', current)
            self.assertNotIn('report rule relaxed', out.read_text())     # the reason is in the judge log and the archive
            # The judge log (operator record) is the only other file: it names the attempt and its reason.
            self.assertEqual(sorted(p.name for p in self.run.iterdir()),
                             ['.operator.lock', 'agent_run.json', 'evaluation.json', 'judge_log.jsonl', 'submission'])
            refused, start, end = read_log(self.run)[-3:]       # the attempt without --rejudge was refused
            self.assertEqual((refused['outcome'], refused['exception_type']), ('failed', 'ValueError'))
            self.assertEqual((start['attempt'], end['attempt']), (current['judge_attempt']['id'],) * 2)
            self.assertEqual((start['rejudge_reason'], end['outcome']), ('report rule relaxed', 'recorded'))
            self.assertEqual(end['previous_evaluation']['sha256'], hashlib.sha256(before).hexdigest())
            self.assertEqual(end['archived_previous']['record'], 'evaluation-1.json')
            kept = archive / 'DS-GBM-001' / 'run'          # <case>/<run id>; this record names no run id: the directory
            self.assertEqual((kept / 'evaluation-1.json').read_bytes(), before)
            for path in (kept / 'evaluation-1.json', kept / 'index.jsonl'):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(kept.stat().st_mode), 0o700)
            index = json.loads((kept / 'index.jsonl').read_text())
            self.assertEqual({k: index[k] for k in ('record', 'reason', 'previous_verdict', 'verdict', 'run', 'case_id')},
                             {'record': 'evaluation-1.json', 'reason': 'report rule relaxed',
                              'previous_verdict': 'submission_invalid', 'verdict': 'evaluated',
                              'run': str(self.run.resolve()), 'case_id': 'DS-GBM-001'})
            self.assertIsInstance(index['archived_at'], float)
            # Judged again later: the record it replaces is archived beside the first.
            with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True, 'metrics': {'accuracy': .9}}):
                self.assertEqual(self.invoke('--rejudge', 'judge image rebuilt'), 0)
        self.assertEqual(json.loads((kept / 'evaluation-2.json').read_text())['verdict'], 'evaluated')
        self.assertEqual([json.loads(line)['reason'] for line in (kept / 'index.jsonl').read_text().splitlines()],
                         ['report rule relaxed', 'judge image rebuilt'])
        self.assertEqual(json.loads(out.read_text())['metrics'], {'accuracy': .9})
        self.assertEqual(sorted(p.name for p in self.run.iterdir()),
                         ['.operator.lock', 'agent_run.json', 'evaluation.json', 'judge_log.jsonl', 'submission'])
        self.assertEqual([line['event'] for line in read_log(self.run)], ['start', 'end'] * 3)  # the refusal too

    def test_a_rejudge_unscores_a_failed_session_that_lost_its_model_provider(self):
        """An old record keeps its error_type (agent_run.json is immutable); judging it again reads the run's egress
        log and finds the session lost its model to the infrastructure (agents.scoring.lost_model_access)."""
        import calendar
        from egress_proxy import _Log, summarize_log
        started, wall = '2026-11-27T10:15:10Z', 13051.6
        end = calendar.timegm(time.strptime(started, '%Y-%m-%dT%H:%M:%SZ')) + wall
        log = _Log(self.run / 'egress_log.jsonl')
        for ended, seconds, error, down in ((400, 60, None, 40_000), (65, 30, 'timed out', 0), (32, 30, 'timed out', 0),
                                            (0.1, 30, 'timed out', 0)):
            entry = {'t': round(end - ended, 3), 'method': 'CONNECT', 'host': 'api.deepseek.com', 'port': 443,
                     'allowed': True, 'why': 'model_api', 'bytes_up': 1000 if down else 0, 'bytes_down': down,
                     'seconds': seconds}
            log.write(dict(entry, **({'error': error} if error else {})))
        self.record.update(status='failed', error_type='agent_error', started_at=started, agent_wall_seconds=wall,
                           model_endpoint={'host': 'api.deepseek.com', 'port': 443},
                           network={'mode': 'egress', 'summary': summarize_log(log.path)})
        self.record['sandbox']['sidecar'] = {'image_attestation': {'locked': True}}
        self.save_record()
        recorded = (self.run / 'agent_run.json').read_bytes()
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps({'verdict': 'evaluated', 'scorable': True}))
        with patch.dict(os.environ, {'ABENCH_REJUDGE_ARCHIVE': str(self.root / 'archive')}), \
                patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
            self.assertEqual(self.invoke('--rejudge', 'model access lost through the egress proxy'), 0)
        current = json.loads(out.read_text())
        self.assertFalse(current['scorable'])
        self.assertTrue(current['scoreability_reason'].startswith('model provider error (provider_unavailable): '))
        self.assertEqual({k: current['agent_outcome'][k] for k in ('error_type', 'recorded_error_type')},
                         {'error_type': 'provider_unavailable', 'recorded_error_type': 'agent_error'})
        self.assertEqual(current['agent_outcome']['evidence']['unreachable_connections'], 3)
        self.assertEqual((self.run / 'agent_run.json').read_bytes(), recorded)

    def test_a_failed_rejudge_keeps_the_previous_evaluation_and_archives_nothing(self):
        from runtime.transport import DockerError
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps({'verdict': 'evaluated', 'scorable': True, 'metrics': {'accuracy': .7}}))
        before = out.read_bytes()
        default = self.root / 'home/.abench/rejudge-archive'
        # evaluation.json stays byte for byte; only the judge log (an operator record) gains the failed attempts.
        unchanged = ['.operator.lock', 'agent_run.json', 'evaluation.json', 'judge_log.jsonl', 'submission']
        environment = {k: v for k, v in os.environ.items() if k != 'ABENCH_REJUDGE_ARCHIVE'}
        with patch.dict(os.environ, environment, clear=True):
            # Judging fails (SystemExit from oj_eval, a Docker failure): a RuntimeError, which the CLI exits 2 on.
            for failure in (SystemExit('baseline failed (timeout); the judge environment is not valid'),
                            DockerError('Cannot connect to the Docker daemon')):
                with self.subTest(failure=type(failure).__name__):
                    with patch('oj_eval.evaluate', side_effect=failure), \
                         self.assertRaisesRegex(RuntimeError, 're-judge failed; the run keeps its evaluation'):
                        self.invoke('--rejudge', 'judge image rebuilt')
                    self.assertEqual(out.read_bytes(), before)
                    self.assertEqual(sorted(p.name for p in self.run.iterdir()), unchanged)
                    self.assertFalse(default.exists())
                    end = read_log(self.run)[-1]
                    self.assertEqual((end['event'], end['outcome'], end['exception_type']), ('end', 'failed', 'RuntimeError'))
                    self.assertIn(str(failure), end['error'])
                    self.assertTrue(end['cause_traceback'])
                    self.assertNotIn('evaluation', end)
            self.key.chmod(0o644)                   # an unusable key (SystemExit, status 1 elsewhere): also status 2
            with patch('oj_eval.evaluate') as evaluate, \
                 self.assertRaisesRegex(RuntimeError, 're-judge failed; .*permissions are too broad'):
                self.invoke('--rejudge', 'judge image rebuilt')
            evaluate.assert_not_called()
            self.key.chmod(0o600)
            self.assertEqual(out.read_bytes(), before)
            # Judged, but the record cannot be archived or replaced: the run keeps its record, nothing is archived.
            with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}):
                with patch('agents.lifecycle.atomic_json', side_effect=OSError('No space left on device')), \
                     self.assertRaisesRegex(OSError, 'No space left'):
                    self.invoke('--rejudge', 'judge image rebuilt')
                self.assertEqual(list((default / 'DS-GBM-001/run').iterdir()), [])
                blocked = self.root / 'not-a-directory'
                blocked.write_text('')
                with patch.dict(os.environ, {'ABENCH_REJUDGE_ARCHIVE': str(blocked)}), self.assertRaises(OSError):
                    self.invoke('--rejudge', 'judge image rebuilt')
                self.assertEqual(out.read_bytes(), before)
                self.assertEqual(sorted(p.name for p in self.run.iterdir()), unchanged)
                # Once it works, the default archive is under the operator's home.
                self.assertEqual(self.invoke('--rejudge', 'judge image rebuilt'), 0)
        self.assertEqual((default / 'DS-GBM-001/run/evaluation-1.json').read_bytes(), before)
        self.assertNotIn('supersedes', json.loads(out.read_text()))

    def test_a_rejudge_interrupted_after_the_replacement_keeps_the_archive_copy(self):
        from agents import lifecycle
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps({'verdict': 'submission_invalid', 'scorable': False}))
        before = out.read_bytes()
        real = lifecycle.atomic_json
        def replaced_then_interrupted(path, document):
            real(path, document)
            raise KeyboardInterrupt('signal 15')
        with patch.dict(os.environ, {'ABENCH_REJUDGE_ARCHIVE': str(self.root / 'archive')}), \
             patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}), \
             patch('agents.lifecycle.atomic_json', side_effect=replaced_then_interrupted), \
             self.assertRaises(KeyboardInterrupt):
            self.invoke('--rejudge', 'judge image rebuilt')
        self.assertEqual(json.loads(out.read_text())['verdict'], 'evaluated')
        self.assertEqual((self.root / 'archive/DS-GBM-001/run/evaluation-1.json').read_bytes(), before)  # its only copy
        end = read_log(self.run)[-1]                  # the judge log names the record it wrote before the stop
        self.assertEqual((end['outcome'], end['exception_type'], end['evaluation']['verdict']),
                         ('recorded', 'KeyboardInterrupt', 'evaluated'))
        self.assertEqual(json.loads(out.read_text())['judge_attempt']['id'], end['attempt'])

    def test_a_rejudge_of_a_placeholder_that_fails_exits_2_and_changes_nothing(self):
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps({'verdict': 'not_evaluated', 'scorable': False, 'note': '--defer-evaluation'}))
        before = out.read_bytes()
        with patch('oj_eval.evaluate', side_effect=SystemExit('baseline failed')), \
             self.assertRaisesRegex(RuntimeError, 're-judge failed; the run keeps its evaluation'):
            self.invoke('--rejudge', 'judge image rebuilt')
        self.assertEqual(out.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.run.iterdir()),
                         ['.operator.lock', 'agent_run.json', 'evaluation.json', 'judge_log.jsonl', 'submission'])
        with patch('oj_eval.evaluate', side_effect=SystemExit('baseline failed')), self.assertRaises(SystemExit):
            self.invoke()                                  # without --rejudge, as before

    def test_tampered_submission_is_rejected_before_evaluation_or_archive(self):
        placeholder = {'verdict': 'not_evaluated'}
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps(placeholder))
        (self.submission / 'model.py').write_text('tampered\n')
        with patch('oj_eval.evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'tree hash'):
                self.invoke()
            evaluate.assert_not_called()
        self.assertEqual(json.loads(out.read_text()), placeholder)
        self.assertFalse((self.run / 'evaluation.deferred.json').exists())
        # A judge that stops before evaluating (after 5 s, say) still leaves its trace in the judge log.
        start, end = read_log(self.run)
        self.assertEqual((start['by'], start['host'], end['outcome'], end['exception_type']),
                         ('abench judge', abench_host(), 'failed', 'ValueError'))
        self.assertIn('tree hash', end['error'])
        self.assertEqual((end['previous_evaluation']['verdict'], end['archives_previous_as']),
                         ('not_evaluated', 'evaluation.deferred.json'))

    def test_a_judge_log_that_cannot_be_written_never_stops_judging(self):
        import judge_log
        real = judge_log._append
        def broken_start(path, line):
            if line['event'] == 'start':
                raise OSError('Stale file handle')
            real(path, line)
        with patch('judge_log._append', side_effect=broken_start), \
             patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}) as evaluate, \
             contextlib.redirect_stderr(io.StringIO()) as warnings:
            self.assertEqual(self.invoke(), 0)
        self.assertIsNone(evaluate.call_args.kwargs['outputs'])               # no sink without an attempt
        evaluation = json.loads((self.run / 'evaluation.json').read_text())
        self.assertEqual(evaluation['verdict'], 'evaluated')
        self.assertNotIn('judge_attempt', evaluation)
        self.assertFalse((self.run / 'judge_log.jsonl').exists())
        self.assertIn('judging without it', warnings.getvalue())

    def test_a_rejudge_that_fails_after_its_stages_ran_keeps_their_outputs_beside_an_unchanged_run(self):
        out = self.run / 'evaluation.json'
        out.write_text(json.dumps({'verdict': 'evaluated', 'scorable': True, 'metrics': {'accuracy': .7}}))
        before = out.read_bytes()
        def judge(*args, outputs=None, **kwargs):
            outputs.append({'tag': 'baseline', 'seed_index': 0, 'seed': 1, 'status': 'ok', 'outputs': {}})
            raise SystemExit('baseline failed (timeout); the judge environment is not valid')
        with patch('oj_eval.evaluate', side_effect=judge), \
             self.assertRaisesRegex(RuntimeError, 're-judge failed; the run keeps its evaluation'):
            self.invoke('--rejudge', 'judge image rebuilt')
        self.assertEqual(out.read_bytes(), before)
        start, end = read_log(self.run)
        self.assertEqual((start['rejudge_reason'], end['outcome']), ('judge image rebuilt', 'failed'))
        self.assertEqual(sorted(p.name for p in self.run.iterdir()),
                         sorted(['.operator.lock', 'agent_run.json', 'evaluation.json', 'judge_log.jsonl', 'submission',
                                 end['outputs']['path']]))
        self.assertEqual(end['outputs']['path'], f"judge_outputs-{start['attempt']}.json")

    def test_a_directory_that_is_not_a_run_gets_no_judge_log(self):
        (self.run / 'agent_run.json').unlink()
        with patch('oj_eval.evaluate') as evaluate, self.assertRaisesRegex(ValueError, 'agent_run.json'):
            self.invoke()
        evaluate.assert_not_called()
        self.assertFalse((self.run / 'judge_log.jsonl').exists())

    def test_a_deferred_judge_names_its_attempt_and_the_backend_and_gpus_it_used(self):
        with patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}) as evaluate:
            self.assertEqual(self.invoke(), 0)
        self.assertEqual(evaluate.call_args.kwargs['outputs'], [])            # the judge log's outputs sink
        evaluation = json.loads((self.run / 'evaluation.json').read_text())
        start, end = read_log(self.run)
        self.assertEqual(evaluation['judge_attempt'], {'id': start['attempt'], 'log': 'judge_log.jsonl',
                                                       'host': start['host'], 'started_at': start['at']})
        self.assertNotIn('judge_outputs', evaluation)                          # no stage ran
        self.assertEqual((start['backend'], start['gpus']), (None, None))      # as given on the command line
        self.assertEqual((end['backend'], end['gpus'], end['run_mode'], end['case_id']),
                         ('docker', ['2'], 'benchmark', 'DS-GBM-001'))
        self.assertEqual(end['evaluation']['sha256'],
                         hashlib.sha256((self.run / 'evaluation.json').read_bytes()).hexdigest())

    def test_development_hardware_restriction_survives_reference_judge(self):
        for flags in ({'hardware_matches':False},{'validation_cpu_override':True},
                      {'shared_gpu_validation':True},{'hardware_matches':None}):
            with self.subTest(flags=flags):
                record=copy.deepcopy(self.record)
                record['sandbox'].update(flags)
                checked=apply_agent_attestation({'scorable':True,'judge_platform':'linux/amd64'},record)
                self.assertFalse(checked['scorable'])
                reason = checked['scoreability_reason']
                self.assertNotIn('non-reference', reason)
                if flags.get('shared_gpu_validation'):
                    self.assertIn('exclusive GPU allocation is not guaranteed', reason)
                elif flags.get('validation_cpu_override'):
                    self.assertIn('CPU validation override', reason)
                    # The judge gives the same reason; it is listed once.
                    judged = {'scorable':False,'judge_platform':'linux/amd64',
                              'scoreability_reason':'synthetic data; CPU validation override of a GPU case'}
                    reason = apply_agent_attestation(judged,record)['scoreability_reason']
                    self.assertEqual(reason.count('CPU validation override'), 1, reason)
                else:
                    self.assertIn('resource allocation', reason)

    def test_non_reference_gpu_model_is_reported_not_penalised(self):
        record=copy.deepcopy(self.record)
        record['sandbox'].update(gpu_class_matches=False,
                                 gpu_inventory=[{'index':'2','name':'NVIDIA RTX 6000 Ada Generation','class':'other','memory_mb':49140.}])
        checked=apply_agent_attestation({'scorable':True,'judge_platform':'linux/amd64'},record)
        self.assertTrue(checked['scorable'])
        self.assertEqual(checked['agent_hardware'],{'gpu_class_matches':False,'gpus':[
            {'name':'NVIDIA RTX 6000 Ada Generation','class':'other','memory_mb':49140.}]})

    @patch.dict(os.environ, {'ABENCH_STRICT': '1'})   # release mode
    def test_shared_guard_preserves_judge_restrictions_and_checks_egress_budget(self):
        result = {'verdict': 'evaluated', 'scorable': False, 'scoreability_reason': 'judge lock missing'}
        apply_agent_attestation(result, self.record)
        self.assertFalse(result['scorable'])
        self.assertEqual(result['scoreability_reason'], 'judge lock missing')
        for alteration in ('budget', 'egress', 'platform', 'unlocked'):
            record = copy.deepcopy(self.record)
            if alteration == 'budget':
                record['budget']['over_budget'] = True
            elif alteration == 'egress':
                record['network']['mode'] = 'egress'
            elif alteration == 'platform':
                record['sandbox']['platform'] = 'linux/arm64'
            else:
                record['sandbox']['image_attestation']['locked'] = False
            checked = apply_agent_attestation({'scorable': True}, record)
            self.assertFalse(checked['scorable'], alteration)
        # The agent's own outcome is no restriction: a timed-out or failed session is scored on its submission.
        for status, kind in (('timeout', 'timeout'), ('failed', 'agent_error')):
            record = dict(copy.deepcopy(self.record), status=status, error_type=kind)
            self.assertTrue(apply_agent_attestation({'scorable': True}, record)['scorable'], status)


if __name__ == '__main__':
    unittest.main()
