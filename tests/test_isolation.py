"""Process-group shutdown and regular-file handling, shared by local smoke and Docker orchestration."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/harness_kit"))
import abench_stage
import sandbox_runner


class AgentViewValidation(unittest.TestCase):
    def test_static_check_scans_interfaces_and_never_exempts_private_terms(self):
        import validate_task_statement as validator

        cid = 'LG-RSN-003'
        source = ROOT / 'cases' / cid
        oj = yaml.safe_load((source / 'case/oj.yaml').read_text())
        oj['agent_visible']['interface'] = ['harness/public.py']
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            case = root / 'cases' / cid
            (case / 'case/agent').mkdir(parents=True)
            (case / 'harness').mkdir()
            shutil.copyfile(source / 'case/agent/task.md', case / 'case/agent/task.md')
            interface = case / 'harness/public.py'
            interface.write_text('"""Public label scoring."""\n')
            (case / 'case/oj.yaml').write_text(yaml.safe_dump(oj))
            with patch.object(validator, 'ROOT', root):
                self.assertEqual(validator.check_case(cid)['issues'], [])
                # A visible interface must be checked even when the task statement is clean.
                interface.write_text('"""Private reference recipe."""\n')
                oj['agent_visible']['leak_allow'].append('reference recipe')
                (case / 'case/oj.yaml').write_text(yaml.safe_dump(oj))
                result = validator.check_case(cid)
                self.assertEqual(result['state'], 'draft')
                self.assertTrue(any('harness/public.py' in issue and 'reference recipe' in issue
                                    for issue in result['issues']))


class AgentProcess(unittest.TestCase):
    def test_timeout_kills_the_whole_process_group_and_streams_logs(self):
        marker = "abench-test-" + uuid.uuid4().hex[:10]
        d = Path(tempfile.mkdtemp())
        try:
            # a background child that would outlive its parent if only the parent were killed
            script = ("import subprocess, sys, time\n"
                      f"subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)', '{marker}'])\n"
                      "print('started', flush=True)\n"
                      "time.sleep(300)\n")
            t = time.time()
            status, code = sandbox_runner.run_agent([sys.executable, "-c", script, marker], d, None, b"prompt",
                                                    timeout=2, out_path=d / "o.log", err_path=d / "e.log", grace=1)
            self.assertEqual(status, "timeout")
            self.assertIsNone(code)
            self.assertLess(time.time() - t, 30)
            self.assertIn(b"started", (d / "o.log").read_bytes())
            time.sleep(0.3)
            left = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout.split()
            self.assertEqual(left, [], "a process of the agent's group survived the deadline")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_prompt_reaches_stdin(self):
        d = Path(tempfile.mkdtemp())
        try:
            status, code = sandbox_runner.run_agent(
                [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read()[::-1])"], d, None, b"abc" * 50000,
                timeout=30, out_path=d / "o.log", err_path=d / "e.log")
            self.assertEqual((status, code), ("succeeded", 0))
            self.assertEqual((d / "o.log").read_bytes(), b"cba" * 50000)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class ChildFiles(unittest.TestCase):
    def test_read_regular_refuses_symlinks(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "secret").write_bytes(b"s")
            os.symlink(d / "secret", d / "link")
            self.assertIsNone(abench_stage._read_regular(d / "link"))
            self.assertEqual(abench_stage._read_regular(d / "secret"), b"s")
            self.assertIsNone(abench_stage._read_regular(d / "missing"))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_fresh_dir_replaces_a_planted_symlink(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "elsewhere").mkdir()
            os.symlink(d / "elsewhere", d / "post")
            abench_stage._fresh_dir(d / "post")
            self.assertFalse((d / "post").is_symlink())
            self.assertTrue((d / "post").is_dir())
        finally:
            shutil.rmtree(d, ignore_errors=True)


class RecordingDaemon:
    """Docker as DockerAgentEnvironment.start() uses it, up to creating the agent container, whose options it keeps."""
    class AgentCreated(Exception):
        pass

    def __init__(self):
        self.volumes, self.agent_options = [], None

    def info(self):
        return {'rootless': True, 'desktop': False, 'platform': 'linux/amd64', 'resources_enforced': True,
                'raw': {'ID': 'daemon', 'NCPU': 16, 'MemTotal': 64 * 1024**3}}

    def volume(self, name, owner, labels):
        self.volumes.append({'name': name, 'owner': owner, **labels})
        return name

    def create(self, image, command, owner, options, labels):
        if '0:0' not in options:                    # not a root initialization helper: the agent's container
            self.agent_options = list(options)
            raise self.AgentCreated
        return 'helper-' + uuid.uuid4().hex

    def start(self, container):
        pass

    def exec(self, container, command, **kwargs):
        return subprocess.CompletedProcess(command, 0, '', '')

    def upload(self, container, source, destination):
        pass

    def remove(self, container):
        return subprocess.CompletedProcess(['rm', container], 0, '', '')

    def cached_file_volume(self, sources, image):
        return 'abench-data-public'

    def cached_volume(self, source, image):
        return 'abench-data-' + Path(source).name


class AttemptIsolation(unittest.TestCase):
    """Nothing an earlier attempt of the same case (or run id) wrote can reach a later attempt's agent."""
    def test_every_docker_attempt_gets_its_own_writable_volume_and_only_read_only_shared_ones(self):
        from types import SimpleNamespace
        from runtime.agent import DockerAgentEnvironment
        oj = yaml.safe_load((ROOT / 'cases/TC-FT-001/case/oj.yaml').read_text())
        attempts = []
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for name in ('view', 'control', 'papers'):
                (root / name).mkdir()
            (root / 'view' / 'task.md').write_text('task\n')
            paths = {'root': root, 'view': root / 'view', 'control': root / 'control', 'public_sources': [],
                     'papers': root / 'papers'}
            for _ in range(2):                          # an aborted attempt, then one with the same case and run id
                args = SimpleNamespace(case='TC-FT-001', run_id='same-run', gpus=None, network='none')
                environment = DockerAgentEnvironment(args, dict(paths), oj, 'task-image')
                environment.docker = daemon = RecordingDaemon()
                with self.assertRaises(RecordingDaemon.AgentCreated):
                    environment.start()
                mounts = [daemon.agent_options[i + 1] for i, option in enumerate(daemon.agent_options)
                          if option == '--mount']
                attempts.append((environment, daemon, mounts))
        own = [{volume['name'] for volume in daemon.volumes} for _, daemon, _ in attempts]
        self.assertFalse(own[0] & own[1])
        self.assertNotEqual(attempts[0][0].label, attempts[1][0].label)
        for (environment, daemon, mounts), names in zip(attempts, own):
            self.assertEqual({volume['owner'] for volume in daemon.volumes}, {environment.label})
            writable = [mount for mount in mounts if 'readonly' not in mount.split(',')]
            self.assertEqual(len(writable), 1, mounts)
            fields = dict(field.split('=', 1) for field in writable[0].split(',') if '=' in field)
            # The workspace, holding the submission, TMPDIR and HOME, is a volume this attempt created.
            self.assertEqual(fields['dst'], '/abench/workspace')
            self.assertIn(fields['src'], names)
            self.assertTrue(any('dst=/abench/papers' in mount for mount in mounts))   # shared caches: read-only

    def test_each_attempt_starts_with_an_empty_private_workspace_that_an_abort_removes(self):
        """A run stopped during its session (SIGTERM raises KeyboardInterrupt in the runner), then the next attempt: the
        second agent finds an empty submission directory in a new temporary root, and the host's paper index copy is
        the only thing outside the run that stays."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import Mock
        from agents.runner import run
        seen = []
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            index = root / 'index.sqlite'
            index.write_bytes(b'paper index')
            for run_id in ('aborted', 'next'):
                args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu',
                                       run_id=run_id, backend='docker', smoke=False, harness='mock', network='none',
                                       model=None, base_url=None, allow_private_model_endpoint=False, claude_model=None,
                                       dry_run=False, gpus=None, hidden_key_file=None, defer_evaluation=True,
                                       result_root=str(root / 'runs'), papers_index=None, models_dir=None,
                                       image='task-image', pass_env=[], claude_effort=None, claude_max_budget_usd=None,
                                       attempt=1, claude_bin='claude')
                environment = Mock()
                environment.default_path.return_value = '/usr/bin:/bin'
                environment.start.return_value = {'backend': 'docker', 'verified': True}
                environment.record = {}
                host = {}
                def construct(args, paths, *rest, **kwargs):
                    host.update(paths)
                    environment.paths = paths
                    return environment
                def execute(launch, env, timeout, out, err):
                    seen.append((host['root'], sorted(os.listdir(host['submission']))))
                    (host['submission'] / 'model.pt').write_bytes(b'partial work')
                    raise KeyboardInterrupt('signal 15')
                environment.execute.side_effect = execute
                def view(case, oj, target, **kwargs):
                    target.mkdir(parents=True)
                    return {}
                with contextlib.ExitStack() as stack:
                    for target, replacement in (
                            ('agents.runner.DockerAgentEnvironment', Mock(side_effect=construct)),
                            ('images.image_attestation', Mock(return_value={'locked': True})),
                            ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                            ('catalog.snapshot', Mock(return_value={})),
                            ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                            ('sandbox_runner.paper_index_info', Mock(return_value={'path': str(index)})),
                            ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                        stack.enter_context(patch(target, replacement))
                    stack.enter_context(patch.object(sandbox_runner, 'GpuMeter'))
                    stack.enter_context(patch.dict(os.environ, {'ABENCH_CACHE_DIR': str(root / 'cache')}))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    with self.assertRaises(KeyboardInterrupt):
                        run(args)
                environment.close.assert_called_once()                   # its containers and volumes go
                self.assertFalse(host['root'].exists())                  # and its private host directory
                self.assertEqual((host['papers'] / 'current.sqlite').read_bytes(), b'paper index')
                self.assertTrue(host['papers'].is_relative_to(root / 'cache' / 'papers'))
            for path in (root / 'cache').rglob('*'):            # the copy's directory is read-only
                if path.is_dir():
                    path.chmod(0o700)
        self.assertEqual([files for _, files in seen], [[], []])
        self.assertNotEqual(seen[0][0], seen[1][0])
