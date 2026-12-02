"""Stopped collection can survive process loss without repeating execution or trusting partial transfers."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from agents import lifecycle, recovery
from agents.runner import _recovery_credentials, recover
from runtime.agent import DockerAgentEnvironment
from runtime.transport import ArchiveRejected, Docker, DockerError, DockerPathMissing, safe_extract

ROOT = Path(__file__).resolve().parents[1]


def archive(*members):
    """Tar bytes of (name, kind) members: 'file' (content x), 'symlink' (to /etc/passwd)."""
    import tarfile
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tf:
        for name, kind in members:
            info = tarfile.TarInfo(name)
            if kind == 'symlink':
                info.type, info.linkname = tarfile.SYMTYPE, '/etc/passwd'
                tf.addfile(info)
            else:
                info.size = 1
                tf.addfile(info, io.BytesIO(b'x'))
    return buffer.getvalue()


class FakeDocker:
    def __init__(self):
        self.labels = {'abench.run': 'owned', 'abench.run_id': 'retained', 'abench.case': 'TC-FT-001'}
        self.fail, self.running, self.foreign = True, False, False
        self.transfers, self.removed, self.pending_containers = 0, [], []
    def info(self): return {'raw': {'ID': 'original-daemon'}}
    def inspect(self, identifier):
        if identifier in self.removed:
            raise DockerError('No such object')
        labels = dict(self.labels, **({'abench.run': 'foreign'} if self.foreign else {}))
        return {'State': {'Running': self.running}, 'Config': {'Labels': labels}, 'Labels': labels}
    def download(self, container, source, destination, **limits):
        self.transfers += 1
        if source.endswith('.abench'):
            raise DockerPathMissing('absent')
        if self.fail:
            (destination / 'model.py').write_text('partial')
            raise DockerError('transport disconnected')
        (destination / 'model.py').write_text('pass\n')
        return {'bytes': 5}
    def remove(self, identifier):
        self.removed.append(identifier)
        return SimpleNamespace(returncode=0)
    remove_volume = remove
    def start(self, *args): raise AssertionError('agent was restarted')
    def exec(self, *args, **kwargs): raise AssertionError('agent executed during recovery')
    def kill(self, *args): pass


class OperatorRecoveryTests(unittest.TestCase):
    @contextlib.contextmanager
    def collection(self):
        with tempfile.TemporaryDirectory() as output, tempfile.TemporaryDirectory(prefix='abench-agent-') as staging, \
             tempfile.TemporaryDirectory() as registry, patch.dict(os.environ, {'ABENCH_RECOVERY_DIR': registry}):
            result = Path(output)
            (result/'logs').mkdir()
            for name in ('stdout', 'stderr'):
                (result/f'logs/agent_{name}.log').write_bytes(b'')
            yield result, Path(staging), FakeDocker()

    def context(self):
        return {'args': {'case': 'TC-FT-001', 'run_id': 'retained', 'backend': 'docker', 'harness': 'mock',
                         'smoke': True, 'gpus': None, 'defer_evaluation': True},
                'oj': {'submission': {'allowed_top_level': ['model.py']}},
                'endpoint': None, 'net': {'mode': 'none'}, 'attestation': {'locked': True}, 'view': {},
                'cutoff': None, 'papers': None, 'run_config': {'suite': 'all@2.2.0'}, 'catalog': {},
                'restrictions': {}, 'recorded_argv': ['mock'], 'passed': ['EXTRA_SECRET'], 'cli_version': None,
                'budget': {'cpu_core_hours': 1}, 'gpu': {'metered': False}, 'status': 'succeeded', 'code': 0,
                'wall': 12.5, 'started': '2026-01-01T00:00:00Z', 'mode': 'smoke', 'prompt_sha256': 'a' * 64,
                'agent_env_names': ['EXTRA_SECRET'], 'launch_files': [], 'host': {'platform': 'test', 'python': '3.11'},
                'host_cpu_seconds': None, 'credential_sha256': None}

    def environment(self, root, docker):
        env = DockerAgentEnvironment.__new__(DockerAgentEnvironment)
        env.docker, env.host_paths, env.paths = docker, {'root': root}, {}
        env.label, env.cid, env.sidecar, env.image = 'owned', 'container', None, 'test-image'
        env.ids, env.volumes = ['container'], ['volume']
        env.record = {'backend': 'docker', 'verified': True, 'cpu_usage_usec': 900000, 'cpu_baseline_usec': 100000}
        return env

    def test_new_process_finishes_the_original_run_after_all_transfer_retries_failed(self):
        with self.collection() as (result, root, docker):
            env, context = self.environment(root, docker), self.context()
            context['recorded_argv'].append('dummy-private-pass-env-value')
            lifecycle.Attempt(result, 'TC-FT-001', 'retained').phase('collection')
            with patch.dict(os.environ, {'EXTRA_SECRET': 'dummy-private-pass-env-value', 'RUN_STATUS': 'succeeded'}):
                secrets = _recovery_credentials(SimpleNamespace(pass_env=['EXTRA_SECRET', 'RUN_STATUS']), None)
                recovery.save_execution(result, context, env, secrets=secrets)
            self.assertNotIn('dummy-private-pass-env-value', recovery.pending_path(result).read_text())
            with patch('runtime.agent.time.sleep'), self.assertRaises(DockerError):
                env.collect()
            self.assertEqual(docker.removed, [])
            self.assertFalse((result/'agent_run.json').exists())
            self.assertEqual(lifecycle.protected_objects(docker)['containers'], {'container'})
            docker.fail = False
            with patch('containers.Docker', return_value=docker), patch('catalog.check_run_lock'), \
                 patch.object(DockerAgentEnvironment, 'execute', side_effect=AssertionError('executed agent')), \
                 patch.object(DockerAgentEnvironment, 'begin_meter', side_effect=AssertionError('metered again')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recover(result), 0)
            record = json.loads((result/'agent_run.json').read_text())
            self.assertEqual(record['agent_wall_seconds'], 12.5)
            self.assertEqual(record['agent_child_cpu_seconds'], .8)
            self.assertEqual(record['status'], 'succeeded')
            self.assertEqual((result/'submission/model.py').read_text(), 'pass\n')
            self.assertEqual(record['passed_env_names'], ['EXTRA_SECRET'])
            self.assertFalse(recovery.pending_path(result).exists())
            self.assertEqual(lifecycle.protected_objects(docker)['containers'], set())
            self.assertFalse(root.exists())
            self.assertEqual(set(docker.removed), {'container', 'volume'})

    def test_restore_rejects_running_foreign_or_different_daemon_before_any_transfer(self):
        for state in ('running', 'foreign', 'daemon'):
            with self.subTest(state=state), self.collection() as (result, root, docker):
                recovery.save_execution(result, self.context(), self.environment(root, docker))
                docker.running = state == 'running'
                docker.foreign = state == 'foreign'
                if state == 'daemon': docker.info = lambda: {'raw': {'ID': 'other-daemon'}}
                with self.assertRaises(ValueError): recovery.restore(result, docker=docker)
                self.assertEqual(docker.transfers, 0)
                self.assertEqual(docker.removed, [])

    def test_attempt_contains_phase_and_exception_class_without_exception_secret(self):
        with tempfile.TemporaryDirectory() as raw:
            attempt = lifecycle.Attempt(raw, 'case', 'run')
            attempt.phase('environment_setup')
            attempt.finish(error=DockerError('dummy-secret-in-transport-message'))
            document = json.loads((Path(raw)/'attempt.json').read_text())
            self.assertEqual(document['failure']['kind'], 'infrastructure')
            self.assertEqual(document['failure']['exception_type'], 'DockerError')
            self.assertNotIn('dummy-secret', json.dumps(document))
            self.assertEqual(document['phase'], 'environment_setup')

    def test_failed_collection_never_commits_partial_or_invalid_artifacts(self):
        cases = ((DockerError, 2, False), (DockerPathMissing, 1, False),
                 (ValueError, 1, False), (DockerError, 1, True))
        for error, expected_attempts, expired in cases:
            with self.subTest(error=error.__name__, expired=expired), self.collection() as (_, root, docker), \
                 contextlib.ExitStack() as stack:
                env = self.environment(root, docker)
                target = root/'download/submission'
                def fail(container, source, destination, **kwargs):
                    docker.transfers += 1
                    (destination/'partial').write_bytes(b'partial')
                    raise error('transfer failed')
                docker.download = fail
                stack.enter_context(patch('runtime.agent.time.sleep'))
                if expired:
                    stack.enter_context(patch('runtime.agent.time.monotonic', side_effect=[0, 0, 2]))
                with self.assertRaises(error):
                    env._download_artifact('container', '/submission', target, timeout=1, attempts=2)
                self.assertEqual(docker.transfers, expected_attempts)
                self.assertFalse(target.exists())
                self.assertEqual(list(target.parent.glob('.collect-*')), [])

    def test_gc_preserves_pending_artifacts_and_refuses_a_corrupt_registry(self):
        with tempfile.TemporaryDirectory() as raw, patch.dict(os.environ, {'ABENCH_RECOVERY_DIR': raw}):
            registry = Path(raw)/'retained.json'
            registry.write_text(json.dumps({'daemon': 'test-daemon', 'containers': ['pending-container'],
                                            'volumes': ['pending-volume']}))
            docker = Docker()
            docker.info = Mock(return_value={'raw': {'ID': 'test-daemon'}})
            docker._list = lambda kind, label: {'container': ['pending-container', 'old-container'],
                'volume': ['pending-volume', 'old-volume'], 'network': []}[kind]
            docker.run = Mock(return_value=SimpleNamespace(returncode=0))
            collected = docker.gc('test-run')
            self.assertEqual(collected['container'], ['old-container'])
            self.assertEqual(collected['volume'], ['old-volume'])
            registry.write_text('invalid json')
            docker.run.reset_mock()
            with self.assertRaises(ValueError):
                docker.gc('test-run')
            docker.run.assert_not_called()
            registry.unlink()
            collected = docker.gc('test-run')
            self.assertIn('pending-container', collected['container'])
            self.assertIn('pending-volume', collected['volume'])

    def test_recovery_that_judges_on_a_leased_gpu_stops_before_collecting(self):
        import fcntl
        import jobs
        with self.collection() as (result, root, docker), tempfile.TemporaryDirectory() as home, \
             patch('pathlib.Path.home', return_value=Path(home)):
            context = self.context()
            context['args'].update(gpus='4', defer_evaluation=False)
            lifecycle.Attempt(result, 'TC-FT-001', 'retained').phase('collection')
            recovery.save_execution(result, context, self.environment(root, docker))
            before = (result / 'attempt.json').read_bytes()
            locks = Path(home) / '.abench/gpu-locks'
            locks.mkdir(parents=True)
            with (locks / 'gpu-4.lock').open('a') as held:        # e.g. a job's lease of the run's own GPU
                fcntl.flock(held, fcntl.LOCK_EX)
                for gpus in (None, '4'):                          # judging on the run's allocation, or on --gpus 4
                    with self.subTest(gpus=gpus), patch('containers.Docker', return_value=docker), \
                         patch('catalog.check_run_lock'), self.assertRaisesRegex(jobs.GpuLeaseError, 'GPU 4'):
                        recover(result, hidden_key_file=None, gpus=gpus)
            self.assertEqual((docker.transfers, docker.removed), (0, []))
            self.assertEqual((result / 'attempt.json').read_bytes(), before)
            self.assertTrue(recovery.pending_path(result).exists())

    def test_original_runner_lock_prevents_concurrent_manual_recovery(self):
        with tempfile.TemporaryDirectory() as raw:
            with recovery.run_lock(raw), patch('agents.recovery.restore', side_effect=AssertionError('started collecting')):
                with self.assertRaises(BlockingIOError): recover(raw)

    def test_collect_only_commits_awaiting_judge_and_cannot_be_restarted_as_agent_work(self):
        from agents.runner import _finalize_run
        import jobs
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root/'logs').mkdir()
            for name in ('stdout', 'stderr'): (root/f'logs/agent_{name}.log').write_bytes(b'')
            source = root/'download/submission'; source.mkdir(parents=True)
            (source/'model.py').write_text('pass\n')
            context = self.context(); context['args']['defer_evaluation'] = False
            attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(_finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                                              {'backend': 'docker'}, None, attempt, judge=False), 0)
            attempt.finish()
            record = json.loads((root/'agent_run.json').read_text())
            self.assertFalse(record['evaluation_deferred'])
            self.assertEqual(jobs.finished_state(root, record, None)[0], 'judge_failed')
            self.assertFalse((root/'evaluation.json').exists())

    def test_the_runner_labels_its_judging_and_records_it_until_it_ends(self):
        from agents.runner import _finalize_run
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root/'logs').mkdir()
            for name in ('stdout', 'stderr'): (root/f'logs/agent_{name}.log').write_bytes(b'')
            source = root/'download/submission'; source.mkdir(parents=True)
            (source/'model.py').write_text('pass\n')
            context = self.context(); context['args']['defer_evaluation'] = False
            attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
            during = {}
            def judge(*args, **kwargs):
                during.update(json.loads((root/'attempt.json').read_text())['judging'])
                return {'verdict': 'smoke_unscored', 'scorable': False}
            with patch('catalog.check_run_lock', return_value={}), \
                 patch('oj_eval.evaluate', side_effect=judge) as evaluate, contextlib.redirect_stdout(io.StringIO()):
                _finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                              {'backend': 'docker', 'run_label': 'owned'}, None, attempt)
            self.assertEqual(evaluate.call_args.kwargs['owner'], 'owned')
            self.assertEqual((during['owner'], during['host'], 'finished_at' in during), ('owned', lifecycle.host_name(), False))
            self.assertIn('finished_at', json.loads((root/'attempt.json').read_text())['judging'])

    def judged_by_the_runner(self, root, judge):
        """_finalize_run of a finished smoke session in root, judged by `judge` in place of oj_eval.evaluate."""
        from agents.runner import _finalize_run
        (root/'logs').mkdir()
        for name in ('stdout', 'stderr'): (root/f'logs/agent_{name}.log').write_bytes(b'')
        source = root/'download/submission'; source.mkdir(parents=True)
        (source/'model.py').write_text('pass\n')
        context = self.context(); context['args']['defer_evaluation'] = False
        attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
        with patch('catalog.check_run_lock', return_value={}), patch('oj_eval.evaluate', side_effect=judge), \
             contextlib.redirect_stdout(io.StringIO()):
            return _finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                                 {'backend': 'docker', 'run_label': 'owned'}, None, attempt)

    def test_the_runners_judge_attempt_is_logged_and_tied_to_attempt_json_and_its_evaluation(self):
        import hashlib
        import numpy as np
        from judge_log import outputs_entry, read_log
        def judge(*args, outputs=None, **kwargs):
            outputs.append(outputs_entry('submission', 0, 1, {'status': 'ok', 'outputs': {
                'run_mu2': {'curve': np.array([9.0, 4.0, 3.5]), 'nelbo': np.array([3.4])}}}))
            return {'verdict': 'smoke_unscored', 'scorable': False}
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            self.judged_by_the_runner(root, judge)
            evaluation = json.loads((root/'evaluation.json').read_text())
            attempt = json.loads((root/'attempt.json').read_text())
            start, end = read_log(root)
            self.assertEqual((start['by'], start['backend'], end['outcome']), ('runner', 'docker', 'recorded'))
            self.assertEqual(evaluation['judge_attempt']['id'], start['attempt'])
            self.assertEqual(attempt['judging']['judge_attempt'], start['attempt'])
            self.assertEqual([p.get('judge_attempt') for p in attempt['phases'] if p['phase'] == 'judge'], [start['attempt']])
            self.assertEqual(end['evaluation']['sha256'], hashlib.sha256((root/'evaluation.json').read_bytes()).hexdigest())
            kept = json.loads((root/evaluation['judge_outputs']['path']).read_text())
            self.assertEqual(kept['runs'][0]['outputs']['run_mu2']['curve']['values'], [9.0, 4.0, 3.5])
            self.assertEqual(end['outputs'], evaluation['judge_outputs'])

    def test_a_runner_judge_that_fails_leaves_its_trace(self):
        from judge_log import read_log
        for error, outcome, written in ((SystemExit('baseline failed (runtime_error)'), 'recorded', True),
                                        (KeyError('rows'), 'failed', False), (KeyboardInterrupt('signal 15'), 'interrupted', False)):
            def judge(*args, outputs=None, **kwargs):
                outputs.append({'tag': 'baseline', 'seed_index': 0, 'seed': 1, 'status': 'runtime_error', 'outputs': {}})
                raise error
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                if written:              # an exception the runner records as a judge_error evaluation
                    self.judged_by_the_runner(root, judge)
                else:
                    with self.assertRaises(type(error)):
                        self.judged_by_the_runner(root, judge)
                self.assertEqual((root/'evaluation.json').is_file(), written)
                start, end = read_log(root)
                self.assertEqual((end['attempt'], end['outcome'], end['exception_type']),
                                 (start['attempt'], outcome, type(error).__name__))
                self.assertIn(str(error).strip("'"), end['error'])
                self.assertTrue(end['traceback'])
                self.assertTrue((root/end['outputs']['path']).is_file())
                if written:
                    self.assertEqual(json.loads((root/'evaluation.json').read_text())['verdict'], 'judge_error')
                    self.assertEqual(end['verdict'], 'judge_error')

    def test_a_judge_log_that_cannot_be_written_never_stops_the_runners_judging(self):
        import judge_log
        real = judge_log._append
        def broken_start(path, line):
            if line['event'] == 'start':
                raise OSError('Stale file handle')
            real(path, line)
        judge = lambda *args, outputs=None, **kwargs: {'verdict': 'smoke_unscored', 'scorable': False}
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with patch('judge_log._append', side_effect=broken_start), \
                 contextlib.redirect_stderr(io.StringIO()) as warnings:
                self.judged_by_the_runner(root, judge)
            evaluation = json.loads((root/'evaluation.json').read_text())
            self.assertEqual(evaluation['verdict'], 'smoke_unscored')          # judged as without the log
            self.assertNotIn('judge_attempt', evaluation)
            self.assertFalse((root/'judge_log.jsonl').exists())
            self.assertIn('judging without it', warnings.getvalue())
        with tempfile.TemporaryDirectory() as raw:      # nor does attempt.json failing to name the attempt
            root = Path(raw)
            with patch.object(lifecycle.Attempt, 'note_phase', side_effect=OSError('No space left on device')), \
                 contextlib.redirect_stderr(io.StringIO()):
                self.judged_by_the_runner(root, judge)
            start, end = judge_log.read_log(root)
            self.assertEqual(json.loads((root/'evaluation.json').read_text())['judge_attempt']['id'], start['attempt'])
            self.assertEqual(end['outcome'], 'recorded')

    def test_the_runners_judging_gives_the_scoring_its_run_directory(self):
        """The scoring reads the run's own egress log (agents.scoring.lost_model_access), so it needs the run."""
        from agents.runner import _finalize_run
        from agents import scoring
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root/'logs').mkdir()
            for name in ('stdout', 'stderr'): (root/f'logs/agent_{name}.log').write_bytes(b'')
            source = root/'download/submission'; source.mkdir(parents=True)
            (source/'model.py').write_text('pass\n')
            context = self.context(); context['args']['defer_evaluation'] = False
            attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
            with patch('catalog.check_run_lock', return_value={}), \
                 patch('oj_eval.evaluate', return_value={'verdict': 'smoke_unscored', 'scorable': False}), \
                 patch('agents.scoring.apply_agent_attestation', wraps=scoring.apply_agent_attestation) as attest, \
                 contextlib.redirect_stdout(io.StringIO()):
                _finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                              {'backend': 'docker'}, None, attempt)
            self.assertEqual(attest.call_args.kwargs['run'], root)

    def test_archive_content_rejections_name_their_rule_and_stay_value_errors(self):
        cases = (((('model.py', 'file'), ('stolen', 'symlink')), {}, 'member_type', 'unsafe archive member: stolen'),
                 ((('model.py', 'file'), ('model.py', 'file')), {}, 'duplicate_member', 'duplicate archive member: model.py'),
                 ((('model.py', 'file'), ('train.py', 'file')), {'max_bytes': 1}, 'byte_limit', 'archive exceeds byte limit'),
                 ((('model.py', 'file'), ('train.py', 'file')), {'max_members': 1}, 'member_limit', 'unsafe archive member: train.py'),
                 ((('/abs.py', 'file'),), {}, 'absolute_path', 'unsafe archive member: /abs.py'),
                 ((('../up.py', 'file'),), {}, 'parent_reference', 'unsafe archive member: ../up.py'))
        for members, limits, rule, message in cases:
            with self.subTest(rule=rule), tempfile.TemporaryDirectory() as raw:
                with self.assertRaises(ArchiveRejected) as caught:
                    safe_extract(archive(*members), Path(raw), **limits)
                self.assertIsInstance(caught.exception, ValueError)
                self.assertEqual((caught.exception.rule, str(caught.exception)), (rule, message))
        self.assertEqual(ArchiveRejected('unsafe archive member: stolen', rule='member_type', member='stolen',
                                         member_type='symlink').details(),
                         {'rule': 'member_type', 'member': 'stolen', 'error': 'unsafe archive member: stolen',
                          'member_type': 'symlink'})
        # A stream that ends inside a member is a transfer failure, not the submission content: retried as before.
        import tarfile
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as tf:
            info = tarfile.TarInfo('model.py'); info.size = 4096
            tf.addfile(info, io.BytesIO(b'x' * 4096))
        with tempfile.TemporaryDirectory() as raw, self.assertRaises(tarfile.ReadError):
            safe_extract(buffer.getvalue()[:2048], Path(raw))       # copy_archive reports it as a DockerError

    def symlink_submission(self, docker):
        def download(container, source, destination, timeout=None, **limits):
            docker.transfers += 1
            if source.endswith('.abench'):
                raise DockerPathMissing('absent')
            return safe_extract(archive(('model.py', 'file'), ('stolen', 'symlink')), destination, **limits)
        docker.download = download

    def test_rejected_submission_is_collected_empty_with_its_reason_and_a_receipt(self):
        with self.collection() as (result, root, docker):
            env = self.environment(root, docker)
            self.symlink_submission(docker)
            collected = env.collect()
            rejected = {'rule': 'member_type', 'member': 'stolen', 'error': 'unsafe archive member: stolen',
                        'member_type': 'symlink'}
            self.assertEqual(env.record['submission_rejected'], rejected)
            self.assertEqual(list(collected['submission'].iterdir()), [])
            # The rejection is committed like a transfer: collecting again after a crash reads the same outcome.
            transfers, env.record = docker.transfers, {'backend': 'docker'}
            env.collect()
            self.assertEqual(env.record['submission_rejected'], rejected)
            self.assertEqual(docker.transfers, transfers + 1)       # only the absent .abench is asked for again

    def stuck_run(self, result, root, docker):
        """A run stopped by the old collect(): execution saved, the submission download refused, retained."""
        env, context = self.environment(root, docker), self.context()
        context['args']['defer_evaluation'] = False
        lifecycle.Attempt(result, 'TC-FT-001', 'retained').phase('collection')
        recovery.save_execution(result, context, env)
        lifecycle.Attempt(result, 'TC-FT-001', 'retained', resume=True).finish(
            error=ValueError('unsafe archive member: stolen'), pending=True)

    def test_recover_finishes_a_run_stuck_on_a_rejected_submission(self):
        import jobs
        import yaml
        oj = yaml.safe_load((ROOT/'cases/TC-FT-001/case/oj.yaml').read_text())
        with self.collection() as (result, root, docker):
            self.stuck_run(result, root, docker)
            self.assertEqual(jobs.finished_state(result, None, None)[0], 'recollect')
            self.symlink_submission(docker)
            with patch('containers.Docker', return_value=docker), patch('catalog.check_run_lock', return_value=oj), \
                 patch.object(DockerAgentEnvironment, 'execute', side_effect=AssertionError('executed agent')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recover(result), 1)        # the agent succeeded; its submission is invalid
            record = json.loads((result/'agent_run.json').read_text())
            evaluation = json.loads((result/'evaluation.json').read_text())
            self.assertEqual((record['status'], record['agent_wall_seconds']), ('succeeded', 12.5))
            self.assertEqual(record['submission']['kept'], [])
            self.assertEqual(record['submission']['rejected_at_collection']['rule'], 'member_type')
            self.assertEqual(record['submission']['rejected_at_collection']['member'], 'stolen')
            self.assertEqual(evaluation['verdict'], 'submission_invalid')
            self.assertEqual(evaluation['errors'][0],
                             'submission rejected at collection (member_type): unsafe archive member: stolen')
            self.assertFalse(recovery.pending_path(result).exists())
            self.assertEqual(set(docker.removed), {'container', 'volume'})
            self.assertEqual(lifecycle.protected_objects(docker)['containers'], set())
            self.assertFalse(root.exists())
            self.assertEqual(json.loads((result/'attempt.json').read_text())['status'], 'finished')
            self.assertEqual(jobs.finished_state(result, record, evaluation)[0], 'completed')

    def symlink_retrieval_log(self, docker):
        def download(container, source, destination, timeout=None, **limits):
            docker.transfers += 1
            if source.endswith('.abench'):
                return safe_extract(archive(('retrieval_log.jsonl', 'file'), ('stolen', 'symlink')), destination, **limits)
            (destination/'model.py').write_text('pass\n')
            return {'bytes': 5}
        docker.download = download

    def test_rejected_retrieval_log_is_collected_empty_with_its_reason_and_a_receipt(self):
        with self.collection() as (result, root, docker):
            env = self.environment(root, docker)
            self.symlink_retrieval_log(docker)
            collected = env.collect()
            rejected = {'rule': 'member_type', 'member': 'stolen', 'error': 'unsafe archive member: stolen',
                        'member_type': 'symlink'}
            self.assertEqual(env.record['retrieval_log_rejected'], rejected)
            self.assertNotIn('submission_rejected', env.record)
            self.assertFalse(collected['retrieval_log'].exists())
            self.assertEqual(list(collected['retrieval_log'].parent.iterdir()), [])
            # Committed like a transfer: collecting again after a crash reads the same outcome, with no new transfer.
            transfers, env.record = docker.transfers, {'backend': 'docker'}
            env.collect()
            self.assertEqual(env.record['retrieval_log_rejected'], rejected)
            self.assertEqual(docker.transfers, transfers)

    def test_recover_finishes_a_run_stuck_on_a_rejected_retrieval_log(self):
        import jobs
        with self.collection() as (result, root, docker):
            env = self.environment(root, docker)
            lifecycle.Attempt(result, 'TC-FT-001', 'retained').phase('collection')
            recovery.save_execution(result, self.context(), env)
            lifecycle.Attempt(result, 'TC-FT-001', 'retained', resume=True).finish(
                error=ValueError('unsafe archive member: stolen'), pending=True)       # what the old collect() left
            self.assertEqual(jobs.finished_state(result, None, None)[0], 'recollect')
            self.symlink_retrieval_log(docker)
            with patch('containers.Docker', return_value=docker), patch('catalog.check_run_lock'), \
                 patch.object(DockerAgentEnvironment, 'execute', side_effect=AssertionError('executed agent')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recover(result), 0)
            record = json.loads((result/'agent_run.json').read_text())
            self.assertEqual(record['submission']['kept'], ['model.py'])
            self.assertEqual(record['retrieval_log']['entries'], 0)
            self.assertEqual(record['retrieval_log']['rejected_at_collection']['rule'], 'member_type')
            self.assertEqual(record['sandbox']['retrieval_log_rejected']['member'], 'stolen')
            self.assertFalse(recovery.pending_path(result).exists())
            self.assertEqual(json.loads((result/'attempt.json').read_text())['status'], 'finished')
            self.assertEqual(jobs.finished_state(result, record, None)[0], 'awaiting_judge')

    def test_transient_collection_failures_still_leave_the_run_pending(self):
        for error in (DockerError('transport disconnected'), ValueError('truncated archive member')):
            with self.subTest(error=str(error)), self.collection() as (result, root, docker):
                self.stuck_run(result, root, docker)
                def download(container, source, destination, **limits):
                    raise error
                docker.download = download
                with patch('containers.Docker', return_value=docker), patch('catalog.check_run_lock'), \
                     patch('runtime.agent.time.sleep'), self.assertRaises(type(error)):
                    recover(result)
                self.assertFalse((result/'agent_run.json').exists())
                self.assertTrue(recovery.pending_path(result).exists())
                self.assertEqual(docker.removed, [])
                self.assertEqual(lifecycle.protected_objects(docker)['containers'], {'container'})
                self.assertEqual(json.loads((result/'attempt.json').read_text())['status'], 'collection_pending')

    def test_a_failing_trajectory_summary_still_writes_the_run_record(self):
        from agents import get_agent
        from agents.runner import _finalize_run
        for status, error_type in (('succeeded', None), ('failed', 'agent_error')):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                (root/'logs').mkdir()
                for name in ('stdout', 'stderr'): (root/f'logs/agent_{name}.log').write_bytes(b'[1]\n')
                source = root/'download/submission'; source.mkdir(parents=True)
                (source/'model.py').write_text('pass\n')
                context = self.context(); context['status'] = status
                attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
                adapter = get_agent('mock')
                with patch.object(adapter, 'summarize', side_effect=AttributeError("'int' object has no attribute 'get'")), \
                     patch.object(adapter, 'native_summary', side_effect=ValueError('bad session log')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    _finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                                  {'backend': 'docker'}, None, attempt)
                record = json.loads((root/'agent_run.json').read_text())
                self.assertIsNone(record['trajectory'])
                self.assertEqual((record['status'], record['error_type']), (status, error_type))
                self.assertEqual(record['summary_errors'], {
                    'trajectory': {'exception_type': 'AttributeError', 'message': "'int' object has no attribute 'get'"},
                    'native': {'exception_type': 'ValueError', 'message': 'bad session log'}})
                self.assertEqual(record['submission']['kept'], ['model.py'])
                self.assertNotIn('rejected_at_collection', record['submission'])

    def test_credentials_are_redacted_from_the_logs_trajectory_and_final_text(self):
        from agents.runner import _finalize_run
        import hashlib
        key, token, extra, short = 'sk-' + 'dummy-model-key-0123456789', 'dummy-refreshed-token-0123', 'dummy-pass-env-value', 'abc1234'
        stdout = '\n'.join(json.dumps(event) for event in (
            {'type': 'assistant', 'message': {'id': 'm1', 'model': 'fake', 'content': [
                {'type': 'tool_use', 'name': 'Bash', 'input': {'command': f'echo {key}'}}]}},
            {'type': 'user', 'message': {'content': [{'type': 'tool_result', 'content': f'{key} {token} {short}'}]}},
            {'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 1, 'result': f'done {key} {short}'}))
        with tempfile.TemporaryDirectory() as raw, \
             patch.dict(os.environ, {'TEST_KEY': key, 'EXTRA_SECRET': extra, 'SHORT_TOKEN': short}):
            root = Path(raw)
            (root/'logs').mkdir()
            (root/'logs/agent_stdout.log').write_text(stdout + '\n')
            (root/'logs/agent_stderr.log').write_text(f'env: EXTRA_SECRET={extra}\n')
            (root/'logs/preflight_stdout.log').write_text(f'left by an interrupted pass: {key}\n')
            source = root/'download/submission'; source.mkdir(parents=True)
            (source/'model.py').write_text('pass\n')
            context = self.context()
            context['args']['harness'] = 'claude'
            context['passed'] = ['EXTRA_SECRET', 'SHORT_TOKEN']
            context['endpoint'] = {'name': 'fake', 'key_env': 'TEST_KEY', 'model': 'fake', 'parameters': {},
                                   'base_url': 'https://model.invalid', 'api': 'anthropic'}
            context['credential_sha256'] = hashlib.sha256(key.encode()).hexdigest()
            attempt = lifecycle.Attempt(root, 'TC-FT-001', 'retained')
            with contextlib.redirect_stdout(io.StringIO()):
                _finalize_run(root, context, {'submission': source, 'retrieval_log': root/'absent'},
                              {'backend': 'docker'}, None, attempt, secrets=[token])
            text = (root/'agent_run.json').read_text()
            record = json.loads(text)
            logs = {name: (root/'logs'/name).read_text() for name in ('agent_stdout.log', 'agent_stderr.log', 'preflight_stdout.log')}
            for value in (key, token, extra):
                self.assertNotIn(value, text)
                self.assertFalse(any(value in log for log in logs.values()), value)
            self.assertIn(short, logs['agent_stdout.log'])          # shorter than 8 characters: not replaced
            self.assertEqual(record['log_redactions'], {'agent_stdout.log': 4, 'agent_stderr.log': 1, 'preflight_stdout.log': 1})
            self.assertEqual(record['stdout_sha256'], hashlib.sha256((root/'logs/agent_stdout.log').read_bytes()).hexdigest())
            self.assertEqual(record['trajectory']['result']['final_text'], f'done [REDACTED] {short}')
            self.assertEqual(record['trajectory']['bash_commands'], ['echo [REDACTED]'])

    def test_redacted_logs_still_pass_the_recovery_evidence_check(self):
        """Logs redacted before save_execution (the runner) or only during recovery (a run saved by an older runner)
        still match the hashes a later recovery checks, after a finalization that failed once."""
        from agents.credentials import redact_logs
        secret = 'dummy-private-pass-env-value'
        for redacted_when_saved in (True, False):
            with self.subTest(redacted_when_saved=redacted_when_saved), self.collection() as (result, root, docker), \
                 patch.dict(os.environ, {'EXTRA_SECRET': secret}):
                (result/'logs/agent_stdout.log').write_text(f'printenv: EXTRA_SECRET={secret}\n')
                env, context = self.environment(root, docker), self.context()
                if redacted_when_saved:
                    context['log_redactions'] = redact_logs(result/'logs', [secret])
                lifecycle.Attempt(result, 'TC-FT-001', 'retained').phase('collection')
                recovery.save_execution(result, context, env, secrets=[secret])
                docker.fail = False
                import sandbox_runner
                real = sandbox_runner.collect_submission
                with patch('containers.Docker', return_value=docker), patch('catalog.check_run_lock'), \
                     patch.object(DockerAgentEnvironment, 'execute', side_effect=AssertionError('executed agent')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with patch('sandbox_runner.collect_submission', side_effect=OSError('disk full')), \
                         self.assertRaises(OSError):
                        recover(result)                      # fails after the redaction pass, before agent_run.json
                    self.assertTrue(recovery.pending_path(result).exists())
                    with patch('sandbox_runner.collect_submission', side_effect=real):
                        self.assertEqual(recover(result), 0)
                record = json.loads((result/'agent_run.json').read_text())
                self.assertEqual(record['log_redactions'], {'agent_stdout.log': 1})
                self.assertEqual((result/'logs/agent_stdout.log').read_text(), 'printenv: EXTRA_SECRET=[REDACTED]\n')

class OrphanDocker:
    """A daemon still running the agent and sidecar of a runner that died (SIGKILL, OOM kill, reboot), with a stopped
    helper and the run's volumes, all carrying its owner label."""
    def __init__(self, label='TC-FT-001-orphan-1a2b3c4d'):
        self.daemon, self.label = 'this-daemon', label
        self.labels = {'abench.run': label, 'abench.run_id': 'orphan', 'abench.case': 'TC-FT-001'}
        self.containers = {'agent-cid': True, 'sidecar-cid': True, 'helper-cid': False}      # id -> running
        self.volumes = ['workspace-volume', 'socket-volume']
        self.removed, self.listings, self.gc_calls, self.pending_containers = [], [], [], []
    def info(self): return {'raw': {'ID': self.daemon}}
    def run(self, args, **kwargs):
        self.listings.append(list(args))
        if args[-1] != 'label=abench.run=' + self.label:
            return SimpleNamespace(stdout='', returncode=0)
        objects = self.containers if args[0] == 'ps' else self.volumes
        return SimpleNamespace(stdout=''.join(i + '\n' for i in objects if i not in self.removed), returncode=0)
    def inspect(self, identifier):
        if identifier in self.removed or identifier not in (*self.containers, *self.volumes):
            raise DockerError('Error: No such object: ' + identifier)
        return {'State': {'Running': self.containers.get(identifier, False)}, 'Config': {'Labels': dict(self.labels)},
                'Labels': dict(self.labels)}
    def remove(self, identifier):
        self.removed.append(identifier)
        return SimpleNamespace(returncode=0, stderr='')
    remove_volume = remove
    def gc(self, run_id=None, **options):
        self.gc_calls.append(run_id)
        return {}


class OrphanedAgentTests(unittest.TestCase):
    """A runner that dies without SIGINT/SIGTERM leaves its agent running: resume, recover and gc remove it, record it
    in attempt.json, and leave live runners, other hosts' runs, retained collections and older records alone."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for target in (patch('pathlib.Path.home', return_value=self.root / 'home'),
                       patch.dict(os.environ, {'ABENCH_RECOVERY_DIR': str(self.root / 'registry')})):
            target.start()
            self.addCleanup(target.stop)
        self.docker = OrphanDocker()

    def attempt(self, run, **changes):
        """attempt.json of a runner killed during its session, as the runner writes it (host, limits, containers)."""
        now = time.time()
        document = {'schema': 'abench.attempt/v1', 'case_id': 'TC-FT-001', 'run_id': 'orphan', 'started_at': now - 600,
                    'phases': [{'phase': 'agent', 'started_at': now - 500}], 'phase': 'agent', 'updated_at': now - 500,
                    'pid': None, 'status': 'running', 'host': lifecycle.host_name(), 'timeout_seconds': 3600,
                    'judge_seconds': 900, 'session_deadline': int(now + 3100),
                    'containers': {'daemon': 'this-daemon', 'run_label': self.docker.label, 'agent': 'agent-cid',
                                   'sidecar': 'sidecar-cid'}}
        document.update(changes)
        run.mkdir(parents=True, exist_ok=True)
        (run / 'attempt.json').write_text(json.dumps(document))
        return run

    def everything(self):
        return {'agent-cid', 'sidecar-cid', 'helper-cid', 'workspace-volume', 'socket-volume'}

    def test_a_dead_runners_containers_are_removed_by_their_owner_label_and_recorded(self):
        run = self.attempt(self.root / 'orphan')
        entry = recovery.reap_orphan(run, by='jobs resume', docker=self.docker)
        self.assertEqual(set(self.docker.removed), self.everything())
        # Found by the exact owner label, never by the run id that other cases' runs may share.
        self.assertTrue(all(listing[-1] == 'label=abench.run=' + self.docker.label for listing in self.docker.listings))
        document = json.loads((run / 'attempt.json').read_text())
        self.assertEqual(document['reaped'], [entry])
        self.assertEqual((entry['by'], entry['host'], entry['running']),
                         ('jobs resume', lifecycle.host_name(), ['agent-cid', 'sidecar-cid']))
        self.assertEqual(set(entry['removed']['containers']), {'agent-cid', 'sidecar-cid', 'helper-cid'})
        self.assertEqual(entry['remaining'], {'containers': [], 'volumes': []})
        self.assertEqual((document['status'], document['containers']['agent']), ('running', 'agent-cid'))
        self.assertIsNone(recovery.reap_orphan(run, by='jobs resume', docker=self.docker))   # nothing runs any more

    def test_live_retained_finished_foreign_and_older_attempts_are_left_alone(self):
        untouchable = object()                                # any use of it fails: Docker is never asked
        for name, changes, written in (('finished', {}, 'agent_run.json'),             # a finished session's records
                                       ('retained', {}, 'collection_pending.json'),    # stopped, kept for recover
                                       ('exited', {'status': 'failed'}, None)):         # its runner cleaned up
            with self.subTest(name=name):
                run = self.attempt(self.root / name, **changes)
                if written:
                    (run / written).write_text('{}')
                self.assertIsNone(recovery.reap_orphan(run, by='test', docker=untouchable))
        with self.subTest(name='written before hosts and containers were recorded'):
            run = self.attempt(self.root / 'older')
            document = json.loads((run / 'attempt.json').read_text())
            for key in ('host', 'containers', 'timeout_seconds', 'judge_seconds', 'session_deadline'):
                del document[key]
            (run / 'attempt.json').write_text(json.dumps(document))
            self.assertIsNone(recovery.reap_orphan(run, by='test', docker=untouchable))
        self.assertEqual(self.docker.removed, [])
        with self.subTest(name='live runner'):
            run = self.attempt(self.root / 'live')
            with recovery.run_lock(run), self.assertRaisesRegex(recovery.RunnerAlive, 'still executing'):
                recovery.reap_orphan(run, by='test', docker=self.docker)
        with self.subTest(name='another host, within its session'):
            run = self.attempt(self.root / 'remote', host='gpu-host-b')
            with self.assertRaisesRegex(recovery.RunnerAlive, 'on host gpu-host-b .* resume or recover it on gpu-host-b'):
                recovery.reap_orphan(run, by='test', docker=self.docker)
        with self.subTest(name='another daemon'):
            self.docker.daemon = 'other-daemon'
            self.assertIsNone(recovery.reap_orphan(self.attempt(self.root / 'daemon'), by='test', docker=self.docker))
            self.docker.daemon = 'this-daemon'
        with self.subTest(name='nothing running'):
            self.docker.containers = dict.fromkeys(self.docker.containers, False)
            self.assertIsNone(recovery.reap_orphan(self.attempt(self.root / 'stopped'), by='test', docker=self.docker))
            self.docker.containers['agent-cid'] = True
        with self.subTest(name='labels of another run'):
            self.docker.labels['abench.case'] = 'DS-GBM-001'
            with self.assertRaisesRegex(ValueError, 'labels'):
                recovery.reap_orphan(self.attempt(self.root / 'foreign'), by='test', docker=self.docker)
        self.assertEqual(self.docker.removed, [])
        for name in ('live', 'remote', 'daemon', 'stopped', 'foreign'):
            self.assertNotIn('reaped', json.loads((self.root / name / 'attempt.json').read_text()))

    def test_another_hosts_attempt_counts_as_dead_only_past_its_deadline_and_judging_time(self):
        now = time.time()
        recent = {'status': 'running', 'host': 'gpu-host-b', 'pid': 7, 'started_at': now - 600, 'updated_at': now - 500,
                  'session_deadline': now - 100, 'judge_seconds': 900}
        self.assertIn('gpu-host-b', lifecycle.foreign_runner(recent))      # within the hour after its judging time
        long_ago = now - 900 - 3700                         # deadline and last phase change: judging time + 1 h ago
        self.assertIsNotNone(lifecycle.foreign_runner({**recent, 'session_deadline': long_ago}))   # phase changed later
        self.assertIsNone(lifecycle.foreign_runner({**recent, 'session_deadline': long_ago, 'updated_at': long_ago}))
        before_agent = {k: v for k, v in recent.items() if k != 'session_deadline'}
        self.assertIsNotNone(lifecycle.foreign_runner({**before_agent, 'timeout_seconds': 3600}))
        self.assertIn('(unknown)', lifecycle.foreign_runner({**before_agent, 'host': None}))   # no limit: never stale
        # No limits recorded (a recovery of an older run): the case's own limits stand in.
        old = {'status': 'running', 'host': 'gpu-host-b', 'pid': 7, 'started_at': now - 9000, 'updated_at': now - 8900}
        self.assertIsNotNone(lifecycle.foreign_runner(old))
        self.assertIsNotNone(lifecycle.foreign_runner(old, timeout_seconds=3600, judge_seconds=3600))
        self.assertIsNone(lifecycle.foreign_runner(old, timeout_seconds=3600, judge_seconds=0))
        for document in ({**recent, 'host': lifecycle.host_name()}, {**recent, 'status': 'finished'},
                         {k: v for k, v in recent.items() if k != 'host'}):
            self.assertIsNone(lifecycle.foreign_runner(document))
        attempt = lifecycle.Attempt(self.root / 'new', 'TC-FT-001', 'new', timeout_seconds=60, judge_seconds=5)
        attempt.note(session_deadline=123)
        document = json.loads((self.root / 'new/attempt.json').read_text())
        self.assertEqual((document['host'], document['timeout_seconds'], document['judge_seconds'], document['session_deadline']),
                         (lifecycle.host_name(), 60, 5, 123))

    def job(self, name, **changes):
        """A job whose only entry was running when its job process and runner died; the attempt as `attempt` writes
        it (changes applied), or none with changes {'attempt': None}."""
        import catalog
        import jobs
        self.row = next(r for r in catalog.load_catalog() if r['id'] == 'TC-FT-001')
        document = jobs.plan([self.row], ['mock'], [None], inventory=[])
        document.update(id=name, suite='all@2.2.0')
        entry = document['entries'][0]
        run = jobs.run_path(self.root, document, entry)
        entry.update(state='running', run=str(run), pid=None, started_at=time.time() - 600)
        self.docker.labels['abench.run_id'] = run.name
        if changes.pop('attempt', True) is not None:
            self.attempt(run, run_id=run.name, **changes)
        else:
            (run / 'logs').mkdir(parents=True)
        return document, self.root / 'jobs' / name / 'job.json', entry, run

    def resume(self, document, path, docker=None):
        """jobs.execute on the job; each started run finishes and is judged. Returns the commands started.
        docker: the daemon Docker() returns (default self.docker), or an exception that Docker() raises."""
        import jobs
        started = []
        def popen(command, cwd, stdout, stderr, env):
            started.append(command)
            run = self.root / 'runs/mock' / self.row['category'] / self.row['id'] / command[command.index('--run-id') + 1]
            run.mkdir(parents=True, exist_ok=True)
            (run / 'agent_run.json').write_text(json.dumps({'status': 'succeeded', 'error_type': None}))
            (run / 'evaluation.json').write_text(json.dumps({'verdict': 'evaluated'}))
            return SimpleNamespace(poll=lambda: 0, pid=None)
        with patch('catalog.load_catalog', return_value=[self.row]), patch('jobs.gpu_inventory', return_value=[]), \
             patch('jobs.os.cpu_count', return_value=64), patch('jobs.scheduler_docker_info', return_value=None), \
             patch('jobs.time.sleep'), patch('jobs.subprocess.Popen', side_effect=popen), \
             patch('containers.Docker', **({'side_effect': docker} if isinstance(docker, BaseException)
                                           else {'return_value': docker or self.docker})):
            jobs.execute(document, path, root=self.root)
        return started

    def test_resume_removes_a_dead_runners_containers_then_restarts_the_entry(self):
        document, path, entry, run = self.job('dead-runner')
        started = self.resume(document, path)
        self.assertEqual(set(self.docker.removed), self.everything())
        self.assertEqual(json.loads((run / 'attempt.json').read_text())['reaped'][0]['by'], 'jobs resume')
        # As before: the interrupted attempt keeps its record and restarts under a new run id.
        self.assertEqual([c[c.index('--run-id') + 1] for c in started], [run.name + '-restart1'])
        self.assertEqual((entry['state'], entry['interrupted_runs']), ('completed', [str(run)]))
        self.assertEqual(entry['host'], lifecycle.host_name())         # the host that started the restarted run

    def test_resume_leaves_a_live_runner_and_another_hosts_run_alone(self):
        document, path, entry, run = self.job('live-runner')
        with recovery.run_lock(run), self.assertRaisesRegex(recovery.RunnerAlive, 'still executing'):
            self.resume(document, path)
        document, path, entry, run = self.job('live-pid')
        with patch('jobs._alive', return_value=True), self.assertRaisesRegex(RuntimeError, 'still executing'):
            self.resume(document, path)
        for name, changes, recorded_on in (('remote-attempt', {'host': 'gpu-host-b'}, None),
                                           ('remote-entry', {'attempt': None}, 'gpu-host-b')):
            with self.subTest(name=name):
                document, path, entry, run = self.job(name, **changes)
                if recorded_on:
                    entry['host'] = recorded_on
                with self.assertRaisesRegex(RuntimeError, 'on host gpu-host-b .* resume or recover it on gpu-host-b'):
                    self.resume(document, path)
                self.assertEqual(entry['state'], 'running')
        self.assertEqual(self.docker.removed, [])
        self.assertEqual(list((self.root / 'runs').rglob('*-restart*')), [])       # nothing was started again

    def test_resume_treats_another_hosts_run_as_dead_past_its_deadline_and_judging_time(self):
        long_ago = time.time() - 3 * 3600
        document, path, entry, run = self.job('remote-stale', host='gpu-host-b', started_at=long_ago - 600,
                                              updated_at=long_ago, session_deadline=long_ago,
                                              containers={'daemon': 'remote-daemon', 'run_label': self.docker.label,
                                                          'agent': 'agent-cid', 'sidecar': None})
        started = self.resume(document, path)
        self.assertEqual(self.docker.removed, [])            # its containers ran on the other host's daemon
        self.assertNotIn('reaped', json.loads((run / 'attempt.json').read_text()))
        self.assertEqual(([c[c.index('--run-id') + 1] for c in started], entry['state']),
                         ([run.name + '-restart1'], 'completed'))

    def test_a_reap_error_keeps_an_entrys_outcome_and_never_starts_it_beside_its_agent(self):
        from runtime.transport import DockerError
        down = DockerError('Cannot connect to the Docker daemon')
        finished, path_f, entry_f, run_f = self.job('reap-error-failed')
        entry_f['state'] = 'failed'                          # e.g. its runner was killed under a live scheduler
        unfinished, path_u, entry_u, run_u = self.job('reap-error-running')
        for document, path in ((finished, path_f), (unfinished, path_u)):
            self.assertEqual(self.resume(document, path, docker=down), [])
        self.assertEqual((entry_f['state'], entry_f['reap_error']), ('failed', 'DockerError: Cannot connect to the Docker daemon'))
        self.assertEqual((entry_u['state'], entry_u['reap_error']), ('scheduler_error', entry_f['reap_error']))
        self.assertNotIn('restarts', entry_f)
        # With the daemon back, the entry without an outcome is reaped and restarted; the failed one stays failed.
        self.assertEqual([c[c.index('--run-id') + 1] for c in self.resume(unfinished, path_u)], [run_u.name + '-restart1'])
        self.assertEqual(entry_u['state'], 'completed')
        self.assertNotIn('reap_error', entry_u)
        self.assertEqual(json.loads((run_u / 'attempt.json').read_text())['reaped'][0]['by'], 'jobs resume')

    def test_resume_of_records_from_before_this_change_is_unchanged(self):
        document, path, entry, run = self.job('older')
        attempt = json.loads((run / 'attempt.json').read_text())
        for key in ('host', 'containers', 'timeout_seconds', 'judge_seconds', 'session_deadline'):
            del attempt[key]
        (run / 'attempt.json').write_text(json.dumps(attempt))
        started = self.resume(document, path, docker=AssertionError('Docker was asked'))
        self.assertEqual(([c[c.index('--run-id') + 1] for c in started], entry['state']),
                         ([run.name + '-restart1'], 'completed'))
        self.assertNotIn('reaped', json.loads((run / 'attempt.json').read_text()))

    def test_recover_removes_an_orphan_and_says_there_is_no_collection_to_recover(self):
        run = self.attempt(self.root / 'orphan')
        with patch('containers.Docker', return_value=self.docker), \
             self.assertRaisesRegex(ValueError, 'no stopped collection to recover .* were stopped and removed'):
            recover(run)
        self.assertEqual(set(self.docker.removed), self.everything())
        self.assertEqual(json.loads((run / 'attempt.json').read_text())['reaped'][0]['by'], 'recover')
        with patch('containers.Docker', return_value=self.docker), self.assertRaises(ValueError) as caught:
            recover(run)                                    # nothing left: the plain message
        self.assertNotIn('removed', str(caught.exception))

    def test_gc_run_id_removes_an_orphan_first_and_refuses_a_live_runner(self):
        import abench
        from agents import run_dir
        run = self.attempt(run_dir(self.root / 'runs', 'mock', None, 'TC-FT-001', 'orphan'))
        with patch('abench.ROOT', self.root), patch('containers.Docker', return_value=self.docker), \
             contextlib.redirect_stdout(io.StringIO()):
            with recovery.run_lock(run), self.assertRaisesRegex(recovery.RunnerAlive, 'still executing'):
                abench.gc_command(['--run-id', 'orphan'])
            self.assertEqual((self.docker.removed, self.docker.gc_calls), ([], []))
            self.assertEqual(abench.gc_command(['--run-id', 'orphan']), 0)
        self.assertEqual(set(self.docker.removed), self.everything())
        self.assertEqual(self.docker.gc_calls, ['orphan'])
        self.assertEqual(json.loads((run / 'attempt.json').read_text())['reaped'][0]['by'], 'gc')

    def test_what_start_records_is_what_reaping_reads(self):
        """The real DockerAgentEnvironment.start() with the runner's hook (Attempt.note): the daemon and owner label are
        on disk before the first Docker object is created, and reap_orphan finds the run's containers by that record."""
        import yaml
        run = self.root / 'started'
        attempt = lifecycle.Attempt(run, 'TC-FT-001', 'started', timeout_seconds=60, judge_seconds=0)
        environment = DockerAgentEnvironment(SimpleNamespace(case='TC-FT-001', run_id='started', gpus=None, network='none'),
                                             {'root': self.root}, yaml.safe_load((ROOT/'cases/TC-FT-001/case/oj.yaml').read_text()),
                                             'task-image')
        environment.on_identity = lambda identity: attempt.note(containers=identity)      # as agents.runner sets it
        recorded = []
        class Killed(Exception):
            pass
        class Daemon:
            def info(self):
                return {'rootless': True, 'desktop': False, 'platform': 'linux/amd64', 'resources_enforced': True,
                        'raw': {'ID': 'this-daemon'}}
            def volume(self, name, owner, labels):     # the runner dies as it creates its first object
                recorded.append(json.loads((run / 'attempt.json').read_text()).get('containers'))
                raise Killed
        environment.docker = Daemon()
        with self.assertRaises(Killed):
            environment.start()
        self.assertEqual(recorded, [{'daemon': 'this-daemon', 'run_label': environment.label, 'agent': None, 'sidecar': None}])
        daemon = OrphanDocker(environment.label)
        daemon.labels['abench.run_id'], daemon.containers = 'started', {'agent-cid': True}
        self.assertEqual(recovery.reap_orphan(run, by='jobs resume', docker=daemon)['running'], ['agent-cid'])
        self.assertEqual(set(daemon.removed), {'agent-cid', 'workspace-volume', 'socket-volume'})

    def test_the_runner_records_its_containers_as_they_are_created(self):
        recorded = []
        env = DockerAgentEnvironment.__new__(DockerAgentEnvironment)
        env.label, env.on_identity = 'TC-FT-001-run-1a2b3c4d', recorded.append
        env._announce(daemon='this-daemon', run_label=env.label, agent=None, sidecar=None)
        env._announce(sidecar='sidecar-cid')
        env._announce(agent='agent-cid')
        self.assertEqual(recorded[0], {'daemon': 'this-daemon', 'run_label': env.label, 'agent': None, 'sidecar': None})
        self.assertEqual(recorded[-1], {'daemon': 'this-daemon', 'run_label': env.label, 'agent': 'agent-cid',
                                        'sidecar': 'sidecar-cid'})
        self.assertIsNone(DockerAgentEnvironment.on_identity)          # environments built by restore() announce nothing

    def hangup_run(self, ignored):
        """Run the runner with a fake environment whose agent receives a hangup; returns (error, environment)."""
        import signal
        from agents.runner import run
        args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu', run_id='hangup',
                               backend='docker', smoke=False, harness='mock', network='none', model=None, base_url=None,
                               allow_private_model_endpoint=False, claude_model=None, dry_run=False, gpus=None,
                               hidden_key_file=None, defer_evaluation=True, result_root=str(self.root / 'runs'),
                               papers_index=None, models_dir=None, image='task-image', pass_env=[], claude_effort=None,
                               claude_max_budget_usd=None, attempt=1, claude_bin='claude')
        environment = Mock()
        environment.default_path.return_value = '/usr/bin:/bin'
        environment.start.return_value = {'backend': 'docker', 'verified': True}
        environment.record = {'cleanup': {'removed': {'containers': ['agent-cid'], 'volumes': []}, 'failed': [],
                                          'remaining': {'containers': [], 'volumes': []}}}
        def construct(args, paths, *rest, **kwargs):
            environment.paths = paths
            return environment
        def execute(launch, env, timeout, out, err):
            self.agent_env = {**env, **launch.env}            # every name the agent's `docker exec -e` passes
            if ignored:                                      # nohup: a hangup stays ignored, the session goes on
                self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
                raise RuntimeError('agent stopped')
            os.kill(os.getpid(), signal.SIGHUP)             # the terminal is lost during the session
            time.sleep(1)
            return 'succeeded', 0
        environment.execute.side_effect = execute
        def view(case, oj, target, **kwargs):
            target.mkdir(parents=True)
            return {}
        import sandbox_runner
        with contextlib.ExitStack() as stack:
            for target, replacement in (
                    ('agents.runner.DockerAgentEnvironment', Mock(side_effect=construct)),
                    ('images.image_attestation', Mock(return_value={'locked': True})),
                    ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                    ('catalog.snapshot', Mock(return_value={})),
                    ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                    ('sandbox_runner.paper_index_info', Mock(return_value=None)),
                    ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                stack.enter_context(patch(target, replacement))
            stack.enter_context(patch.object(sandbox_runner, 'GpuMeter'))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            try:
                run(args)
            except BaseException as error:
                return error, environment
        return None, environment

    def test_a_hangup_runs_the_runners_cleanup_unless_nohup_ignores_it(self):
        import signal
        from agents import run_dir
        received = []
        previous = signal.signal(signal.SIGHUP, lambda number, frame: received.append(number))   # never the default
        self.addCleanup(signal.signal, signal.SIGHUP, previous)
        guard = signal.getsignal(signal.SIGHUP)
        with patch.dict(os.environ, {'ABENCH_GPU_LEASE': '5', 'ABENCH_REJUDGE_ARCHIVE': '/operator/archive'}):
            error, environment = self.hangup_run(ignored=False)
        self.assertFalse({'ABENCH_GPU_LEASE', 'ABENCH_REJUDGE_ARCHIVE'} & set(self.agent_env))   # host-side only
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assertEqual(received, [])                        # the runner's handler took it, not the one before
        environment.close.assert_called_once()                # the agent's containers were removed
        result = run_dir(self.root / 'runs', 'mock', None, 'TC-FT-001', 'hangup')
        document = json.loads((result / 'attempt.json').read_text())
        self.assertEqual((document['status'], document['phase'], document['failure']['kind']),
                         ('failed', 'agent', 'interrupted'))
        import jobs
        self.assertEqual(jobs.finished_state(result, None, None), (None, 'interrupted'))   # no outcome: it restarts
        self.assertEqual(json.loads((result / 'cleanup.json').read_text())['removed']['containers'], ['agent-cid'])
        self.assertIs(signal.getsignal(signal.SIGHUP), guard)  # restored after the cleanup
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        shutil.rmtree(result)
        error, environment = self.hangup_run(ignored=True)
        self.assertEqual(str(error), 'agent stopped')
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)


class JudgeDocker(OrphanDocker):
    """A daemon still running a judge stage container of a judge that died while judging, beside a stopped stage
    container and the evaluation's input volume, all labelled with the run's owner label (abench.judge_owner)."""
    def __init__(self, owner='TC-FT-001-orphan-1a2b3c4d'):
        super().__init__(owner)
        self.labels = {'abench.run': 'judge-0f1e2d', 'abench.run_id': 'orphan', 'abench.case': 'TC-FT-001',
                       'abench.judge_owner': owner}
        self.containers = {'stage-cid': True, 'stopped-stage-cid': False}
        self.volumes = ['judge-input-volume']
    def run(self, args, **kwargs):
        self.listings.append(list(args))
        if args[-1] != 'label=abench.judge_owner=' + self.label:
            return SimpleNamespace(stdout='', returncode=0)
        objects = self.containers if args[0] == 'ps' else self.volumes
        return SimpleNamespace(stdout=''.join(i + '\n' for i in objects if i not in self.removed), returncode=0)


class InterruptedJudgingTests(unittest.TestCase):
    """A judge that dies while judging (the runner in its judge phase, abench recover or abench judge) leaves its stage
    containers running: resume, recover and gc remove exactly them, found by the run's owner label, and record it."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.docker = JudgeDocker()

    def judged(self, name, **judging):
        """A finished session whose judging attempt.json records as started here and never ended (changes applied)."""
        run = self.root / name
        run.mkdir(parents=True)
        (run / 'agent_run.json').write_text(json.dumps({'case_id': 'TC-FT-001', 'run_id': 'orphan',
                                                        'sandbox': {'run_label': self.docker.label}}))
        document = {'case_id': 'TC-FT-001', 'run_id': 'orphan', 'status': 'running', 'phase': 'judge', 'phases': [],
                    'host': lifecycle.host_name(), 'judging': {**recovery.judging_started(self.docker.label), **judging}}
        (run / 'attempt.json').write_text(json.dumps(document))
        return run

    def test_the_containers_of_an_interrupted_judging_are_removed_and_recorded(self):
        run = self.judged('judged')
        entry = recovery.reap_orphan(run, by='jobs resume', docker=self.docker)
        self.assertEqual(set(self.docker.removed), {'stage-cid', 'stopped-stage-cid', 'judge-input-volume'})
        self.assertTrue(all(listing[-1] == 'label=abench.judge_owner=' + self.docker.label for listing in self.docker.listings))
        document = json.loads((run / 'attempt.json').read_text())
        self.assertEqual(document['reaped'], [entry])
        self.assertEqual((entry['stage'], entry['by'], entry['running']), ('judge', 'jobs resume', ['stage-cid']))
        self.assertEqual(document['judging']['reaped_at'], entry['at'])
        self.assertIsNone(recovery.reap_orphan(run, by='jobs resume', docker=object()))   # Docker is not asked again
        with patch('containers.Docker', return_value=JudgeDocker()), \
             self.assertRaisesRegex(ValueError, 'no stopped collection .* judge died while judging'):
            recover(self.judged('recovered'))
        self.assertEqual(json.loads((self.root / 'recovered/attempt.json').read_text())['reaped'][0]['by'], 'recover')

    def test_ended_foreign_live_and_unlabelled_judgings_are_left_alone(self):
        untouchable = object()
        for name, judging in (('ended', {'finished_at': time.time()}), ('elsewhere', {'host': 'gpu-host-b'}),
                              ('unowned', {'owner': None})):
            with self.subTest(name=name):
                self.assertIsNone(recovery.reap_orphan(self.judged(name, **judging), by='test', docker=untouchable))
        with self.subTest(name='no judging recorded'):
            run = self.judged('older')
            document = json.loads((run / 'attempt.json').read_text())
            del document['judging']
            (run / 'attempt.json').write_text(json.dumps(document))
            self.assertIsNone(recovery.reap_orphan(run, by='test', docker=untouchable))
        with self.subTest(name='live judge'):
            run = self.judged('live')
            with recovery.run_lock(run), self.assertRaisesRegex(recovery.RunnerAlive, 'still being judged'):
                recovery.reap_orphan(run, by='test', docker=self.docker)
        with self.subTest(name='nothing running'):
            self.docker.containers['stage-cid'] = False
            self.assertIsNone(recovery.reap_orphan(self.judged('stopped'), by='test', docker=self.docker))
            self.docker.containers['stage-cid'] = True
        with self.subTest(name='labels of another case'):
            self.docker.labels['abench.case'] = 'DS-GBM-001'
            with self.assertRaisesRegex(ValueError, 'labels'):
                recovery.reap_orphan(self.judged('foreign'), by='test', docker=self.docker)
        self.assertEqual(self.docker.removed, [])

    def test_judge_containers_carry_the_owner_label_and_case(self):
        import oj_eval
        launcher = Mock(image='image', locked=True, lock='published', digest='d', platform='linux/amd64',
                        resources_enforced=True, records=[], input_record={}, hardware_matches=True, gpu_inventory=None)
        with tempfile.TemporaryDirectory() as raw, \
             patch('judge_container.DockerStageLauncher.for_case', return_value=launcher) as for_case, \
             patch.object(oj_eval, 'validate_submission_dir', return_value=['stop after the launcher']):
            oj_eval.evaluate('TC-FT-001', Path(raw), None, backend='docker', run_id='orphan', owner=self.docker.label)
        self.assertEqual((for_case.call_args.kwargs['owner'], for_case.call_args.kwargs['case']),
                         (self.docker.label, 'TC-FT-001'))
        from judge_container import DockerStageLauncher
        labelled = DockerStageLauncher.__new__(DockerStageLauncher)
        info = {'platform': 'linux/amd64', 'raw': {}}
        docker = Mock(info=Mock(return_value=info), inspect=Mock(return_value={'Id': 'sha256:x'}))
        with patch('judge_container.host_scaled', side_effect=lambda resources, info: resources):
            labelled.__init__('image', {'gpus': 0}, docker=docker, run_id='orphan', owner=self.docker.label,
                              case='TC-FT-001')
        self.assertEqual(labelled.labels, {'abench.run_id': 'orphan', 'abench.judge_owner': self.docker.label,
                                           'abench.case': 'TC-FT-001'})


if __name__ == '__main__': unittest.main()
