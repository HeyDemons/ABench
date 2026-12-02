"""The agy harness (Antigravity CLI with a subscription login) without Docker, a login or a model: its bundle, launch,
login cache, egress hosts, error classification, provider-side tool detection and the runner's preflight path.

Fixtures: tests/fixtures/harness_errors/agy-{401,429,503}.* are recordings of agy 1.5.16 in API-key mode against a
fake endpoint, agy-auth.* a recording with no login; agy-{402,500}.*, harness_streams/agy.jsonl and
agy_transcripts_synthetic/ are synthetic, written on the recorded schema (each file says which)."""
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from agents import HARNESSES, get_agent  # noqa: E402
from agents import agy as agy_module  # noqa: E402
from agents import credentials  # noqa: E402
from agents.errors import run_error_type  # noqa: E402
from agents.models import resolve  # noqa: E402
from catalog import category_of  # noqa: E402
from egress_proxy import decide, load_policy, policy_for_case  # noqa: E402

ERRORS = ROOT / 'tests/fixtures/harness_errors'
TRANSCRIPTS = ROOT / 'tests/fixtures/agy_transcripts_synthetic'
PATHS = {'workspace': Path('/abench/workspace'), 'view': Path('/abench/view'), 'home': Path('/abench/workspace/.home')}
DNS = [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('142.250.0.1', 443))]
TOKEN = json.dumps({'access_token': 'ya29.test-access-token', 'token_type': 'Bearer',
                    'refresh_token': '1//test-refresh-token', 'expiry': '2026-11-25T10:00:00Z'})
# Registered tools that stay enabled: they run inside the container (files, shell, subagents, scheduling).
LOCAL_TOOLS = {'ask_custom_permission', 'ask_permission', 'ask_question', 'command_status', 'define_subagent',
               'delete_knowledge', 'find_by_name', 'finish', 'grep_search', 'invoke_subagent', 'list_dir',
               'list_permissions', 'list_plugin_accounts', 'manage_inbox', 'manage_subagents', 'manage_task',
               'multi_replace_file_content', 'notebook_edit', 'notebook_execution', 'replace_file_content', 'run_command',
               'run_workflow', 'schedule', 'sed_file', 'send_command_input', 'send_message', 'view_file', 'wait',
               'wait_5_seconds', 'write_to_file'}


def endpoint():
    with patch('agents.models.socket.getaddrinfo', return_value=DNS):
        return resolve(get_agent('agy'))


def b64(data):
    return base64.b64encode(data if isinstance(data, bytes) else data.encode()).decode()


def private_cache(directory, content=TOKEN):
    path = Path(directory) / 'antigravity-oauth-token'
    path.write_text(content)
    path.chmod(0o600)
    return path


class BundleTest(unittest.TestCase):
    def test_a_pinned_download_without_node(self):
        import harness_bundles
        import images
        spec = images.manifest()['harnesses']['agy']
        download = spec['download']
        self.assertEqual((spec['version'], download['member'], download['platform']), ('1.5.16', 'antigravity', 'linux/amd64'))
        self.assertTrue(download['url'].startswith('https://') and '/1.5.16-' in download['url'])
        script = harness_bundles.script('agy')
        for value in (download['url'], download['sha256'], download['member_sha256'], '"$P/bin/agy"', 'chmod 755'):
            self.assertIn(value, script)
        self.assertNotIn('node', script)
        self.assertNotIn('npm', script)
        self.assertEqual(harness_bundles.builder_image('agy'), images.manifest()['images']['egress']['source'])
        self.assertTrue(harness_bundles.builder_image('dsh').startswith('node:'))
        with self.assertRaisesRegex(ValueError, 'published as a linux/amd64 binary only'):
            harness_bundles.build('agy', SimpleNamespace(info=lambda: {'platform': 'linux/arm64'}), 'linux/arm64')

    def test_the_fetch_step_checks_both_hashes_and_takes_only_the_member(self):
        import harness_bundles
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            binary = b'\x7fELF fake agy binary'
            archive = root / 'cli.tar.gz'
            with tarfile.open(archive, 'w:gz') as tf:
                for name, data in (('antigravity', binary), ('README', b'other member')):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            member = hashlib.sha256(binary).hexdigest()

            def fetch(archive_sha, member_sha, target):
                return subprocess.run([sys.executable, '-c', harness_bundles.FETCH, archive.as_uri(), archive_sha,
                                       'antigravity', member_sha, str(target)], capture_output=True, text=True)
            ok = fetch(digest, member, root / 'agy')
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual((root / 'agy').read_bytes(), binary)
            self.assertIn('is not the pinned', fetch('0' * 64, member, root / 'bad1').stderr)
            self.assertFalse((root / 'bad1').exists())
            self.assertIn('is not the pinned', fetch(digest, '0' * 64, root / 'bad2').stderr)
            self.assertFalse((root / 'bad2').exists())

    def test_build_keeps_the_identity_and_content_rules(self):
        import harness_bundles
        import images
        sys.path.insert(0, str(ROOT / 'tests'))
        from test_harness_bundles import FakeDocker, bundle_tar
        with tempfile.TemporaryDirectory() as raw, \
                patch.dict(os.environ, {'ABENCH_HARNESS_DIR': str(Path(raw) / 'harness')}), \
                patch.object(images, 'local_lock_path', return_value=Path(raw) / 'lock.yaml'):
            docker = FakeDocker(bundle_tar({'bin/agy': (b'\x7fELF', 0o755)}))
            built = harness_bundles.build('agy', docker, 'linux/amd64')
            self.assertEqual(docker.calls[0][-4:-1], [harness_bundles.builder_image('agy'), 'sh', '-c'])
            self.assertEqual((Path(built['directory']) / 'bin/agy').stat().st_mode & 0o777, 0o755)
            self.assertEqual(built['content_sha256'], harness_bundles.content_digest(Path(built['directory'])))
            self.assertTrue(harness_bundles.build('agy', docker, 'linux/amd64')['reused'])
            self.assertEqual(harness_bundles.lock('agy', docker, 'linux/amd64')['locked_local'], built['content_sha256'])


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.agent = get_agent('agy')
        self.ep = endpoint()

    def test_launch_flags_settings_environment_and_hook(self):
        self.assertIn('agy', HARNESSES)
        launch = self.agent.launch(None, PATHS, 'PROMPT', self.ep)
        self.assertEqual(launch.argv[:3], ['python3', '/abench/control/agy_auth.py', 'agy'])
        argv = launch.argv[2:]
        for flag, value in (('--output-format', 'stream-json'), ('--mode', 'accept-edits'),
                            ('--model', 'gemini-4-neon-high'), ('--add-dir', '/abench/view')):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertIn('--dangerously-skip-permissions', argv)
        self.assertIn('--disable-slash-commands', argv)
        self.assertNotIn('--effort', argv)
        settings = json.loads(argv[argv.index('--settings') + 1])
        self.assertEqual(settings, agy_module.SETTINGS)
        self.assertIs(settings['useG1Credits'], False)
        self.assertEqual(settings['permissions']['deny'], ['read_url(*)', 'execute_url(*)', 'mcp(*)'])
        self.assertEqual(launch.env, {'AGY_CLI_DISABLE_AUTO_UPDATE': 'true', 'AGY_CLI_FORCE_FILE_TOKEN_STORAGE': 'true'})
        self.assertEqual(launch.stdin, b'PROMPT')
        hooks = json.loads(launch.files['.gemini/config/hooks.json'])
        rule, = hooks['abench-deny-provider-tools']['PreToolUse']
        command = rule['hooks'][0]['command']
        self.assertEqual(json.loads(subprocess.run(['sh', '-c', command], capture_output=True, text=True).stdout),
                         {'decision': 'deny', 'reason': 'disabled by ABench'})
        self.assertEqual(rule['matcher'], agy_module.DENY_PATTERN)
        self.assertEqual(list(launch.files), ['.gemini/config/hooks.json'])       # never a credential
        self.assertNotIn(credentials.AGY_TOKEN_FILE, json.dumps(launch.files))

    def test_every_registered_tool_is_denied_or_local(self):
        tools = set(agy_module.EXPECTED_TOOLS)
        denied = {t for t in tools if agy_module.provider_tool(t)}
        self.assertEqual(tools - denied, LOCAL_TOOLS)
        self.assertEqual(set(self.agent.disabled_tools), denied)
        for name in ('search_web', 'read_url_content', 'generate_image', 'search_marketplace', 'call_mcp_tool',
                     'browser_subagent', 'open_browser_url', 'capture_browser_screenshot', 'browser_future_tool'):
            self.assertTrue(agy_module.provider_tool(name), name)
        for name in ('run_command', 'view_file', 'invoke_subagent', 'search_webx', 'xsearch_web', ''):
            self.assertFalse(agy_module.provider_tool(name), name)

    def test_effort_is_refused_and_only_the_subscription_runs(self):
        with self.assertRaisesRegex(ValueError, 'model id carries it'):
            self.agent.launch(None, PATHS, 'P', {**self.ep, 'parameters': {'effort': 'high'}})
        with self.assertRaisesRegex(ValueError, 'does not support model parameters'):
            self.agent.launch(None, PATHS, 'P', {**self.ep, 'parameters': {'temperature': 0}})
        with self.assertRaisesRegex(ValueError, 'Antigravity subscription login'):
            self.agent.launch(None, PATHS, 'P', {**self.ep, 'auth': None})
        capabilities = self.agent.capabilities()
        self.assertEqual((capabilities['parameters'], capabilities['efforts']), ([], []))

    def test_preflight_is_a_small_non_writing_cli_turn(self):
        check = self.agent.preflight(self.ep)
        self.assertEqual(check.argv[:3], ['python3', '/abench/control/agy_auth.py', 'agy'])
        self.assertEqual(check.argv[check.argv.index('--mode') + 1], 'plan')
        self.assertNotIn('--dangerously-skip-permissions', check.argv)
        self.assertEqual(check.stdin, agy_module.PREFLIGHT_PROMPT.encode())
        self.assertGreaterEqual(self.agent.preflight_timeout, 180)
        self.assertEqual({get_agent(n).preflight_timeout for n in HARNESSES if n != 'agy'}, {60})

    def test_version_and_logs(self):
        self.assertEqual(self.agent.version_probe(None).argv, ['agy', '--version'])
        self.assertEqual(self.agent.parse_cli_version(b'1.5.16\n'), '1.5.16')
        self.assertIsNone(self.agent.parse_cli_version(b'agy 1.5.16'))
        self.assertEqual(self.agent.requested_cli_version, '1.5.16')
        for log in self.agent.session_logs:      # never the token file's directory or a parent of it
            for private in self.agent.private_files:
                self.assertFalse(private.startswith(log.rstrip('/') + '/') or private == log, (log, private))
        self.assertNotIn('.gemini/antigravity-cli', self.agent.session_logs)
        self.assertEqual({get_agent(n).private_files for n in HARNESSES if n != 'agy'}, {()})


class HelperTest(unittest.TestCase):
    def run_helper(self, home, env):
        command = [sys.executable, str(ROOT / 'tools/agents/agy_auth.py'), sys.executable, '-c',
                   "import os; print(sorted(k for k in os.environ if k in ('ABENCH_AGY_AUTH_B64', 'GEMINI_API_KEY', 'GOOGLE_API_KEY')))"]
        return subprocess.run(command, env={'PATH': os.environ['PATH'], 'HOME': str(home), **env},
                              capture_output=True, text=True)

    def test_installs_the_cache_privately_once_and_drops_the_variables(self):
        with tempfile.TemporaryDirectory() as raw:
            home = Path(raw)
            (home / '.gemini/config').mkdir(parents=True)
            (home / '.gemini/config/hooks.json').write_text('{}')
            data = b'\x00opaque\xffbytes of a login'
            env = {'ABENCH_AGY_AUTH_B64': b64(data), 'GEMINI_API_KEY': 'k', 'GOOGLE_API_KEY': 'k'}
            proc = self.run_helper(home, env)
            self.assertEqual((proc.returncode, proc.stdout.strip()), (0, '[]'), proc.stderr)
            token = home / credentials.AGY_TOKEN_FILE
            self.assertEqual(token.read_bytes(), data)
            self.assertEqual(token.stat().st_mode & 0o777, 0o600)
            self.assertEqual((home / '.gemini/config/hooks.json').stat().st_mode & 0o777, 0o444)
            token.write_bytes(b'refreshed by agy')            # the preflight's refresh survives the agent's launch
            self.assertEqual(self.run_helper(home, env).returncode, 0)
            self.assertEqual(token.read_bytes(), b'refreshed by agy')
            self.assertNotEqual(self.run_helper(Path(raw) / 'other', {'ABENCH_AGY_AUTH_B64': b64(b'  ')}).returncode, 0)


class CredentialTest(unittest.TestCase):
    def test_the_cache_is_read_as_opaque_private_bytes_outside_the_repository(self):
        ep = {'auth': 'antigravity', 'key_env': 'ABENCH_AGY_AUTH_B64'}
        with tempfile.TemporaryDirectory() as raw:
            path = private_cache(raw)
            with patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(path)}):
                self.assertEqual(credentials.auth_path(ep), path)
                self.assertEqual(base64.b64decode(credentials.credential(ep)).decode(), TOKEN)
                secrets = credentials.credential_secrets(ep)
                for value in ('ya29.test-access-token', '1//test-refresh-token', TOKEN, b64(TOKEN)):
                    self.assertIn(value, secrets)
                self.assertNotIn('Bearer', secrets)
                path.chmod(0o640)
                with self.assertRaisesRegex(ValueError, 'chmod 600'):
                    credentials.credential(ep)
            with patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(Path(raw) / 'missing')}):
                with self.assertRaisesRegex(ValueError, 'ABENCH_AGY_AUTH_FILE'):
                    credentials.credential(ep)
        with tempfile.TemporaryDirectory() as raw, patch.object(credentials, 'ROOT', Path(raw)):
            inside = private_cache(Path(raw))                     # as if this directory were the repository
            with patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(inside)}):
                with self.assertRaisesRegex(ValueError, 'outside the repository'):
                    credentials.credential(ep)
        with patch.dict(os.environ, {}, clear=True), patch.object(Path, 'home', return_value=Path('/h')):
            os.environ['HOME'] = '/h'
            self.assertEqual(credentials.auth_path(ep), Path('/h/.gemini/antigravity-cli/antigravity-oauth-token'))

    def test_secrets_of_unknown_formats(self):
        wrapped = 'go-keyring-base64:' + b64(json.dumps({'token': {'access_token': 'ya29.wrapped-access'}}))
        self.assertIn('ya29.wrapped-access', credentials.antigravity_secrets(wrapped.encode()))
        opaque = b'\x01\x02' + b'x' * 40
        self.assertIn(opaque.decode('utf-8', 'replace'), credentials.antigravity_secrets(opaque))
        with self.assertRaises(ValueError):
            credentials.antigravity_bytes(b64(b'   '))
        with self.assertRaises(ValueError):
            credentials.antigravity_bytes('not base64!')

    def test_one_run_per_cache_and_atomic_write_back(self):
        ep = {'auth': 'antigravity', 'key_env': 'ABENCH_AGY_AUTH_B64'}
        with tempfile.TemporaryDirectory() as raw:
            path = private_cache(raw)
            with patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(path)}):
                original = credentials.credential(ep)
                with credentials.auth_lock(ep):
                    with self.assertRaisesRegex(ValueError, 'Antigravity subscription auth cache is in use'):
                        with credentials.auth_lock(ep):
                            pass
                refreshed = json.loads(TOKEN) | {'access_token': 'ya29.refreshed-access'}
                credentials.persist_auth(original, b64(json.dumps(refreshed)), ep)
                self.assertEqual(json.loads(path.read_text())['access_token'], 'ya29.refreshed-access')
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(sorted(p.name for p in Path(raw).iterdir()),
                                 ['antigravity-oauth-token', 'antigravity-oauth-token.abench.lock'])
                with self.assertRaisesRegex(ValueError, 'changed externally'):
                    credentials.persist_auth(original, b64(json.dumps(refreshed | {'access_token': 'ya29.other'})), ep)
                current = credentials.credential(ep)
                with self.assertRaisesRegex(ValueError, 'another form'):
                    credentials.persist_auth(current, b64('garbage written by the agent'), ep)
                with self.assertRaisesRegex(ValueError, 'another form'):
                    credentials.persist_auth(current, b64('{"access_token": "only"}'), ep)
                credentials.persist_auth(current, current, ep)           # unchanged: nothing written
                self.assertEqual(credentials.credential(ep), current)

    def test_capture_reads_the_token_file_back_and_ignores_a_destroyed_one(self):
        ep = {'auth': 'antigravity', 'key_env': 'ABENCH_AGY_AUTH_B64'}
        with tempfile.TemporaryDirectory() as raw:
            def environment(output, code=0):
                def execute(launch, env, timeout, out, err):
                    self.assertIn("'.gemini/antigravity-cli/antigravity-oauth-token'", launch.argv[2])
                    out.write_text(output)
                    return 'succeeded', code
                return SimpleNamespace(execute=execute)
            self.assertEqual(credentials.capture_auth(environment(b64(TOKEN)), {}, ep, raw), b64(TOKEN))
            self.assertEqual((Path(raw) / 'private-auth').stat().st_mode & 0o777, 0o700)
            self.assertIsNone(credentials.capture_auth(environment(''), {}, ep, raw))
            self.assertIsNone(credentials.capture_auth(environment(b64(TOKEN), 1), {}, ep, raw))
            self.assertIsNone(credentials.capture_auth(environment('x'), {}, {'auth': None}, raw))

    def test_jobs_key_one_cache_by_its_path(self):
        import jobs
        ep = endpoint()
        with tempfile.TemporaryDirectory() as raw:
            path = private_cache(raw)
            with patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(path)}):
                before = jobs.provider_key(ep)
                path.write_text(TOKEN.replace('test-access', 'rotated-access'))
                self.assertEqual(jobs.provider_key(ep), before)


class ModelAndEgressTest(unittest.TestCase):
    def test_model_configuration(self):
        ep = endpoint()
        self.assertEqual({k: ep[k] for k in ('name', 'api', 'auth', 'model', 'key_env', 'host')},
                         {'name': 'agy-neon-high', 'api': 'antigravity', 'auth': 'antigravity',
                          'model': 'gemini-4-neon-high', 'key_env': 'ABENCH_AGY_AUTH_B64',
                          'host': 'cloudcode-pa.googleapis.com'})
        with patch('agents.models.socket.getaddrinfo', return_value=DNS):
            with self.assertRaisesRegex(ValueError, 'no base-url override'):
                resolve(get_agent('agy'), base_url='https://elsewhere.example')
            for name in ('claude', 'codex', 'gemini', 'dsh', 'zcode'):
                with self.assertRaises(ValueError):
                    resolve(get_agent(name), 'agy-neon-high')
            with self.assertRaises(ValueError):
                resolve(get_agent('agy'), 'gemini-4-argon')
        with tempfile.TemporaryDirectory() as raw:
            for cfg, error in (({'api': 'antigravity', 'base_url': 'https://cloudcode-pa.googleapis.com', 'model': 'm',
                                 'key_env': 'ABENCH_AGY_AUTH_B64'}, 'go together'),
                               ({'api': 'antigravity', 'auth': 'antigravity', 'base_url': 'https://other.googleapis.com',
                                 'model': 'm', 'key_env': 'ABENCH_AGY_AUTH_B64'}, 'model host of its egress policy')):
                models = Path(raw) / 'models.yaml'
                models.write_text(json.dumps({'models': {'x': cfg}}))
                with self.assertRaisesRegex(ValueError, error):
                    resolve(get_agent('agy'), 'x', path=models)

    def test_exact_subscription_hosts_only(self):
        hosts = load_policy()['harness_allow']['agy']
        self.assertTrue(hosts and all(not h.startswith('.') and '*' not in h for h in hosts))
        self.assertIn('www.googleapis.com', hosts)     # agy's eligibility check (oauth2/v2/userinfo); owner's decision
        pol = policy_for_case({}, 'agy', endpoint())
        self.assertEqual(decide(pol, 'cloudcode-pa.googleapis.com', 443), (True, 'model_api'))
        for host in hosts:
            self.assertTrue(decide(pol, host, 443)[0], host)
        for host in ('play.googleapis.com', 'www.gstatic.com', 'lh3.googleusercontent.com', 'storage.googleapis.com',
                     'generativelanguage.googleapis.com', 'aiplatform.googleapis.com',
                     'antigravity-cli-auto-updater-974169037036.us-central1.run.app', 'huggingface.co'):
            self.assertFalse(decide(pol, host, 443)[0], host)
        self.assertTrue(decide(pol, 'arxiv.org', 443)[0])
        for name in ('claude', 'codex', 'gemini', 'dsh', 'zcode'):     # no other harness gains these hosts
            self.assertFalse(set(hosts) & set(policy_for_case({}, name)['allow']), name)
        self.assertIn('cloudcode-pa.googleapis.com', policy_for_case({}, 'agy')['allow'])
        case = {'agent_network': {'deny': ['oauth2.googleapis.com']}}
        self.assertFalse(decide(policy_for_case(case, 'agy', endpoint()), 'oauth2.googleapis.com', 443)[0])

    def test_thousands_of_denied_telemetry_entries_keep_the_log_summary_and_the_score(self):
        from egress_proxy import EgressProxy, _Log, summarize_log
        from agents.scoring import apply_agent_attestation
        with tempfile.TemporaryDirectory() as raw:
            log = _Log(Path(raw) / 'egress.jsonl')      # a 24-hour session retries telemetry about 17,000 times
            for i in range(20000):
                log.write({'t': i, 'method': 'CONNECT', 'host': 'play.googleapis.com', 'port': 443, 'allowed': False,
                           'why': 'not on the allow list', 'bytes_up': 0, 'bytes_down': 0, 'seconds': 0.0})
            log.write({'t': 20000, 'method': 'CONNECT', 'host': 'cloudcode-pa.googleapis.com', 'port': 443,
                       'allowed': True, 'why': 'model_api', 'bytes_up': 10, 'bytes_down': 20, 'seconds': 1.0})
            started = time.monotonic()
            summary = summarize_log(log.path)
            self.assertLess(time.monotonic() - started, 10)
            self.assertTrue(summary['chain_ok'])
            self.assertEqual((summary['denied'], summary['allowed'], summary['log_entries']), (20000, 1, 20001))
            self.assertEqual(summary['hosts']['play.googleapis.com']['n'], 20000)
            self.assertLess(log.path.stat().st_size, 2 * 1024**3 / 100)    # far below the collection limit
            # the real proxy, with denied CONNECTs as agy's telemetry sends them
            proxy = EgressProxy(policy_for_case({}, 'agy', endpoint()), Path(raw) / 'live.jsonl').start()
            for _ in range(300):
                with socket.create_connection(('127.0.0.1', proxy.port)) as client:
                    client.sendall(b'CONNECT play.googleapis.com:443 HTTP/1.1\r\nHost: play.googleapis.com\r\n\r\n')
                    self.assertIn(b'403', client.recv(4096))
            deadline = time.monotonic() + 10
            while proxy.stats['connections'] < 300 and time.monotonic() < deadline:
                time.sleep(.05)
            stopped = proxy.stop()
            live = summarize_log(Path(raw) / 'live.jsonl')
            self.assertTrue(live['chain_ok'])
            self.assertEqual((live['denied'], stopped['denied'], stopped['log_sha256']), (300, 300, live['log_sha256']))
        record = {'run_mode': 'benchmark', 'isolation': 'container', 'status': 'succeeded', 'harness': 'agy',
                  'network': {'mode': 'egress', 'summary': summary}, 'budget': {'over_budget': False},
                  'sandbox': {'backend': 'docker', 'verified': True, 'resources_enforced': True, 'platform': 'linux/amd64',
                              'image_attestation': {'locked': True}, 'hardware_matches': True,
                              'sidecar': {'image_attestation': {'locked': True}}}}
        with patch.dict(os.environ, {'ABENCH_STRICT': ''}):
            self.assertTrue(apply_agent_attestation({'scorable': True}, record)['scorable'])


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.agent = get_agent('agy')

    def fixture(self, name):
        return (ERRORS / f'agy-{name}.stdout').read_bytes(), (ERRORS / f'agy-{name}.stderr').read_bytes()

    def test_recorded_failures_and_not_logged_in(self):
        for name, kind, status in (('401', 'provider_auth', 401), ('429', 'provider_rate_limit', 429),
                                   ('503', 'provider_unavailable', 503), ('auth', 'provider_auth', None)):
            summary = self.agent.summarize(*self.fixture(name))
            self.assertEqual(run_error_type('failed', summary), kind, name)
            self.assertEqual(summary['provider_error']['status'], status)
        recorded = self.agent.summarize(*self.fixture('429'))
        self.assertEqual(recorded['cli_error'], {'status': 'RESOURCE_EXHAUSTED', 'error_code': 429, 'code_kind': 'http',
                                                 'retryable': True})
        self.assertEqual(recorded['tool_list'], {'count': 60, 'matches_pinned': True, 'added': [], 'removed': []})
        self.assertIsNone(self.agent.summarize(*self.fixture('auth'))['tool_list'])      # a result without init

    def test_subscription_texts(self):
        from agents.trajectory import agy_error_type
        cases = {(None, None, None, 'Authentication expired. Please log back in.'): 'provider_auth',
                 (None, None, None, 'No valid OAuth token or refresh token found in stored token'): 'provider_auth',
                 (None, None, None, 'selected model "x" is not among the models available to this account'): 'model_not_found',
                 (429, False, 'RESOURCE_EXHAUSTED', 'GEMINI_ENTERPRISE_USER_QUOTA_EXHAUSTED'): 'provider_quota',
                 (429, False, 'RESOURCE_EXHAUSTED', 'You have exhausted your quota for this model'): 'provider_quota',
                 (429, True, 'RESOURCE_EXHAUSTED', 'Resource has been exhausted (e.g. check quota).'): 'provider_rate_limit',
                 (None, True, 'UNAVAILABLE', 'MODEL_CAPACITY_EXHAUSTED'): 'provider_unavailable',
                 (None, False, 'UNKNOWN', 'error sending request: Post "https://x": Forbidden'): 'provider_unavailable',
                 (403, False, 'PERMISSION_DENIED', 'caller does not have permission'): 'provider_auth',
                 (None, False, 'UNKNOWN', 'tool loop exceeded'): None}
        for (code, retryable, status, text), kind in cases.items():
            self.assertEqual(agy_error_type(code, retryable, status, text), kind, text)

    def test_odd_streams(self):
        self.assertIsNone(self.agent.summarize(b''))
        self.assertIsNone(self.agent.summarize(b'not json\n'))
        only_stderr = self.agent.summarize(b'', b'Error: --settings: unknown setting "x"\n')
        self.assertTrue(only_stderr['result']['is_error'])
        self.assertEqual((only_stderr['events'], run_error_type('failed', only_stderr)), (0, 'agent_error'))
        dead = self.agent.summarize(b'', b'error: x\nAGY_ERROR: {"short_error":"Error 401","status":"UNAUTHENTICATED",'
                                         b'"error_code":401,"code_kind":"http","retryable":false}\n')
        self.assertEqual(run_error_type('failed', dead), 'provider_auth')
        unfinished = b'{"event":"step_update","step_update":{"conversation_id":"c","step_index":0,"state":"DONE","step_type":"user_input"}}\n'
        old_warning = self.agent.summarize(unfinished, b'error: transient warning earlier\n')
        self.assertEqual(run_error_type('timeout', old_warning), 'timeout')    # a loose line explains nothing

    def test_provider_tool_steps_in_stdout(self):
        def step(index, state, name='search_web'):
            return json.dumps({'event': 'step_update', 'step_update': {'conversation_id': 'c', 'step_index': index,
                               'state': state, 'step_type': 'tool', 'tool_name': name, 'tool_info': {'name': name}}})
        raw = '\n'.join([step(1, 'ACTIVE'), step(1, 'ERROR'),            # denied by the hook
                         step(2, 'ACTIVE'), step(2, 'DONE'),             # ran at the provider
                         step(3, 'ACTIVE', 'read_url_content'),          # still running when the run ended
                         step(4, 'ACTIVE', 'run_command'), step(4, 'DONE', 'run_command'),
                         '{"event":"result","result":{"status":"SUCCESS","response":"ok"}}']).encode()
        summary = self.agent.summarize(raw)
        self.assertEqual(summary['tool_calls'], {'search_web': 2, 'read_url_content': 1, 'run_command': 1})
        self.assertEqual(summary['provider_tools']['denied'], 1)
        self.assertEqual([(c['step_index'], c['tool'], c['state']) for c in summary['provider_tools']['completed']],
                         [(2, 'search_web', 'DONE'), (3, 'read_url_content', 'ACTIVE')])
        subagent = {'event': 'step_update', 'step_update': {'conversation_id': 'c', 'step_index': 5, 'state': 'DONE',
                    'step_type': 'subagent', 'tool_name': 'invoke_subagent',
                    'subagent_info': {'subagents': [{'role': 'researcher', 'conversation_id': 'sub-1'}]}}}
        self.assertEqual(self.agent.summarize(raw + b'\n' + json.dumps(subagent).encode())['subagents'], ['sub-1'])
        changed = '{"event":"init","init":{"tools":["run_command","google_search"]}}\n'.encode() + raw
        tool_list = self.agent.summarize(changed)['tool_list']
        self.assertFalse(tool_list['matches_pinned'])
        self.assertEqual(tool_list['added'], ['google_search'])
        self.assertIn('search_web', tool_list['removed'])

    def test_transcripts_count_subagents_and_set_the_preflight_apart(self):
        with tempfile.TemporaryDirectory() as raw:
            for name in ('main', 'subagent', 'preflight'):
                logs = Path(raw) / '.gemini/antigravity-cli/brain' / f'conv-{name}' / '.system_generated/logs'
                (logs / 'chunks/transcript_full').mkdir(parents=True)
                shutil.copyfile(TRANSCRIPTS / f'{name}.jsonl', logs / 'transcript_full.jsonl')
                shutil.copyfile(TRANSCRIPTS / f'{name}.jsonl', logs / 'chunks/transcript_full/00000000.jsonl')
            native = self.agent.native_summary(raw)
        self.assertEqual((native['conversations'], native['preflight_conversations'], native['responses']), (2, 1, 5))
        self.assertEqual(native['conversation_ids'], ['conv-main', 'conv-subagent'])
        self.assertEqual(native['actual_models'], ['gemini-4-neon-high', 'gemini-4-neon-low'])
        self.assertEqual(native['usage'], {'input_tokens': 500, 'output_tokens': 35, 'cache_read_tokens': 200,
                                           'thinking_tokens': 25})
        self.assertEqual(native['tool_calls'], {'run_command': 1, 'search_web': 2, 'invoke_subagent': 1, 'read_url_content': 1})
        self.assertEqual(native['provider_tools']['denied'], 1)              # the main conversation's search
        self.assertEqual([(c['conversation_id'], c['tool'], c['state']) for c in native['provider_tools']['completed']],
                         [('conv-subagent', 'search_web', 'DONE'), ('conv-subagent', 'read_url_content', 'unfinished')])
        self.assertIsNone(self.agent.native_summary(Path(raw) / 'nothing'))


class RecordTest(unittest.TestCase):
    def test_provider_tool_use_reaches_the_record_and_makes_the_run_unscorable(self):
        from agents.runner import provider_tool_use
        from agents.scoring import apply_agent_attestation
        stdout = {'provider_tools': {'completed': [{'tool': 'search_web', 'conversation_id': 'c', 'step_index': 2}], 'denied': 1},
                  'subagents': ['sub', 'lost']}
        native = {'files': ['a', 'b'], 'conversation_ids': ['c', 'sub'], 'provider_tools': {'completed': [
            {'tool': 'search_web', 'conversation_id': 'c', 'step_index': 2},           # the same call, from the transcript
            {'tool': 'search_web', 'conversation_id': 'sub', 'step_index': 4}], 'denied': 0}}
        used = provider_tool_use(stdout, native, {'native_log_transfers': {'.gemini/antigravity-cli/brain': 'collected'}})
        self.assertEqual([(c['conversation_id'], c['step_index']) for c in used['completed']], [('c', 2), ('sub', 4)])
        self.assertEqual((used['tools'], used['denied']), (['search_web'], 1))
        self.assertEqual(used['examined']['transcripts'], 2)
        self.assertEqual(used['examined']['subagents_without_transcript'], ['lost'])     # reported, not scored
        self.assertIsNone(provider_tool_use({'result': {}}, None, {}))       # other harnesses: no field
        result = apply_agent_attestation({'scorable': True}, {'provider_tool_use': used, 'status': 'succeeded'})
        self.assertFalse(result['scorable'])
        self.assertIn('disabled provider-side tool ran outside the logged egress proxy (search_web)',
                      result['scoreability_reason'])
        clean = apply_agent_attestation({'scorable': True}, {'provider_tool_use': {'completed': []}, 'status': 'succeeded'})
        self.assertNotIn('provider-side tool', clean.get('scoreability_reason', ''))
        # A run started with ABENCH_ALLOW_PROVIDER_TOOLS=1 says so in its own record: the steps stay recorded, unscored
        allowed = apply_agent_attestation({'scorable': True}, {'provider_tool_use': used, 'status': 'succeeded',
                                                               'harness_restrictions': {'provider_tools': 'allowed'}})
        self.assertNotIn('provider-side tool', allowed.get('scoreability_reason', ''))
        self.assertEqual(allowed['provider_tools'], 'allowed')
        with patch.dict(os.environ, {'ABENCH_ALLOW_PROVIDER_TOOLS': '1'}):      # the shell never decides a rejudge
            self.assertFalse(apply_agent_attestation({'scorable': True}, {'provider_tool_use': used,
                                                                          'status': 'succeeded'})['scorable'])

    def test_provider_tools_on_drops_the_hook_and_the_settings_deny(self):
        args = SimpleNamespace(provider_tools='on')
        paths = {'workspace': Path('/w'), 'view': Path('/v'), 'home': Path('/h')}
        endpoint = {'name': 'agy-neon-high', 'api': 'antigravity', 'model': 'gemini-4-neon-high', 'auth': 'antigravity',
                    'parameters': {}}
        launch = get_agent('agy').launch(args, paths, 'P', endpoint)
        self.assertEqual(launch.files, {})
        settings = json.loads(launch.argv[launch.argv.index('--settings') + 1])
        self.assertNotIn('permissions', settings)
        self.assertEqual(settings, {k: v for k, v in agy_module.SETTINGS.items() if k != 'permissions'})
        args.provider_tools = 'off'
        self.assertIn('.gemini/config/hooks.json', get_agent('agy').launch(args, paths, 'P', endpoint).files)

    def test_credential_files_are_never_collected(self):
        from agents.native_logs import collect_native_logs
        with tempfile.TemporaryDirectory() as raw:
            source = Path(raw) / 'native'
            for rel in ('.gemini/antigravity-cli/brain/c/transcript_full.jsonl', credentials.AGY_TOKEN_FILE,
                        '.config/antigravity/credential-user-scope', '.config/antigravityx/kept.txt'):
                (source / rel).parent.mkdir(parents=True, exist_ok=True)
                (source / rel).write_text('{}')
            record = collect_native_logs(source, Path(raw) / 'out', [], private=get_agent('agy').private_files)
        self.assertEqual([f['path'] for f in record['files']],
                         ['.config/antigravityx/kept.txt', '.gemini/antigravity-cli/brain/c/transcript_full.jsonl'])
        self.assertEqual(sorted(w['path'] for w in record['withheld']),
                         ['.config/antigravity/credential-user-scope', credentials.AGY_TOKEN_FILE])


class RunnerPreflightTest(unittest.TestCase):
    """The runner's subscription path for agy, with a mocked container: only agy's helper in the control volume, the
    long preflight deadline, its failure classified from stdout and stderr, token values redacted, a refreshed token
    file written back and auth_cache.json written."""
    def test_a_dry_run_prints_the_plan_and_leaves_the_login_alone(self):
        """A dry run creates no run directory, so it neither writes auth_cache.json nor touches the token file."""
        from agents.runner import run
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cache = private_cache(root)
            args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu',
                run_id='agy-dry-run', backend='docker', smoke=False, harness='agy', network='none',
                model=None, base_url=None, allow_private_model_endpoint=False, claude_model=None,
                dry_run=True, gpus=None, hidden_key_file=None, defer_evaluation=True, result_root=str(root / 'runs'),
                papers_index=None, models_dir=None, image='abench-image', pass_env=[],
                claude_effort=None, claude_max_budget_usd=None, attempt=1, claude_bin='claude')
            environment = Mock()
            environment.default_path.return_value = '/opt/abench/harness/bin:/usr/bin:/bin'

            def construct(args, paths, *rest, **kwargs):
                environment.paths = paths
                return environment

            def view(case, oj, target, **kwargs):
                target.mkdir(parents=True)
                return {}
            output = io.StringIO()
            with contextlib.ExitStack() as stack:
                for target, replacement in (
                    ('agents.models.socket.getaddrinfo', Mock(return_value=DNS)),
                    ('agents.runner.DockerAgentEnvironment', Mock(side_effect=construct)),
                    ('images.image_attestation', Mock(return_value={'locked': True})),
                    ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                    ('catalog.snapshot', Mock(return_value={})),
                    ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                    ('sandbox_runner.paper_index_info', Mock(return_value=None)),
                    ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                    stack.enter_context(patch(target, replacement))
                stack.enter_context(patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(cache)}))
                stack.enter_context(contextlib.redirect_stdout(output))
                self.assertEqual(run(args), 0)
            plan = json.loads(output.getvalue())
            self.assertEqual((plan['run_id'], plan['model_endpoint']['name']), (args.run_id, 'agy-neon-high'))
            environment.start.assert_not_called()
            environment.execute.assert_not_called()
            # No runs/ directory and no auth lock file beside the token; the token file keeps its bytes.
            self.assertEqual(sorted(p.name for p in root.iterdir()), [cache.name])
            self.assertEqual(cache.read_text(), TOKEN)
            for secret in ('ya29.test-access-token', '1//test-refresh-token', b64(TOKEN)):
                self.assertNotIn(secret, output.getvalue())

    def test_a_failed_preflight_still_writes_the_refreshed_login_back(self):
        from agents.runner import run
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            cache = private_cache(root)
            args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu',
                run_id='agy-preflight', backend='docker', smoke=False, harness='agy', network='none',
                model=None, base_url=None, allow_private_model_endpoint=False, claude_model=None,
                dry_run=False, gpus=None, hidden_key_file=None, defer_evaluation=True, result_root=str(root / 'runs'),
                papers_index=None, models_dir=None, image='abench-image', pass_env=[],
                claude_effort=None, claude_max_budget_usd=None, attempt=1, claude_bin='claude')
            environment = Mock()
            environment.default_path.return_value = '/opt/abench/harness/bin:/usr/bin:/bin'
            environment.start.return_value = {'backend': 'docker', 'verified': True}
            environment.record = {'cleanup': {'removed': [], 'failed': [], 'remaining': []}}
            seen = {}
            rotated = json.loads(TOKEN) | {'access_token': 'ya29.rotated-during-preflight'}

            def construct(args, paths, *rest, **kwargs):
                environment.paths = paths
                seen['control'] = sorted(p.name for p in paths['control'].iterdir())
                return environment

            def execute(launch, env, timeout, out, err):
                if launch.argv == ['agy', '--version']:
                    out.write_bytes(b'1.5.16\n')
                    err.write_bytes(b'')
                    return 'succeeded', 0
                if launch.argv[:2] == ['python3', '-c']:              # capture_auth reading the token file back
                    out.write_text(b64(json.dumps(rotated)))
                    return 'succeeded', 0
                seen.update(timeout=timeout, argv=launch.argv, key=env.get('ABENCH_AGY_AUTH_B64'))
                out.write_bytes((ERRORS / 'agy-auth.stdout').read_bytes() + b'echoed ya29.test-access-token\n')
                err.write_bytes((ERRORS / 'agy-auth.stderr').read_bytes())
                return 'failed', 1
            environment.execute.side_effect = execute

            def view(case, oj, target, **kwargs):
                target.mkdir(parents=True)
                return {}
            with contextlib.ExitStack() as stack:
                for target, replacement in (
                    ('agents.models.socket.getaddrinfo', Mock(return_value=DNS)),
                    ('agents.runner.DockerAgentEnvironment', Mock(side_effect=construct)),
                    ('images.image_attestation', Mock(return_value={'locked': True})),
                    ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                    ('catalog.snapshot', Mock(return_value={})),
                    ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                    ('sandbox_runner.paper_index_info', Mock(return_value={'path': '/operator/papers/current.sqlite'})),
                    ('sandbox_runner.cached_paper_index', Mock(return_value=(root / 'papers', {'hit': True}))),
                    ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                    stack.enter_context(patch(target, replacement))
                stack.enter_context(patch.dict(os.environ, {'ABENCH_AGY_AUTH_FILE': str(cache)}))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                with self.assertRaisesRegex(ValueError, r'model preflight failed \(provider_auth\)'):
                    run(args)
            self.assertIn('agy_auth.py', seen['control'])
            self.assertNotIn('codex_auth.py', seen['control'])
            self.assertEqual(seen['timeout'], get_agent('agy').preflight_timeout)
            self.assertEqual(base64.b64decode(seen['key']).decode(), TOKEN)
            self.assertIn('--mode', seen['argv'])
            result = root / 'runs/agy-agy-neon-high' / category_of(args.case) / args.case / args.run_id
            self.assertEqual(json.loads((result / 'preflight.json').read_text())['error_type'], 'provider_auth')
            self.assertEqual(json.loads((result / 'auth_cache.json').read_text()), {'status': 'saved'})
            self.assertEqual(json.loads(cache.read_text())['access_token'], 'ya29.rotated-during-preflight')
            for path in result.rglob('*'):
                if path.is_file():
                    for secret in (b'ya29.test-access-token', b'1//test-refresh-token', b'ya29.rotated-during-preflight'):
                        self.assertNotIn(secret, path.read_bytes(), path)
            self.assertIn('[REDACTED]', (result / 'logs/preflight_stdout.log').read_text())

    def test_the_runner_reads_the_provider_tools_variable_once_and_records_it(self):
        """Through the runner (dry run, DSH on an API key): the variable is read when the run starts, the record lists
        what was allowed, and the run is filed under <model>+provider-tools; unset, the plan is the default one."""
        from agents.runner import run
        tools = list(get_agent('dsh').disabled_tools)
        for value, label, restrictions in (
                (None, 'deepseek-flash', {'disabled_provider_tools': tools}),
                ('1', 'deepseek-flash+provider-tools', {'disabled_provider_tools': [], 'provider_tools': 'allowed',
                                                        'allowed_provider_tools': tools})):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all@2.2.0', device='cpu',
                    run_id='dsh-tools', backend='docker', smoke=False, harness='dsh', network='none',
                    model='deepseek-flash', base_url=None, allow_private_model_endpoint=False, claude_model=None,
                    dry_run=True, gpus=None, hidden_key_file=None, defer_evaluation=True, result_root=str(root / 'runs'),
                    papers_index=None, models_dir=None, image='abench-image', pass_env=[],
                    claude_effort=None, claude_max_budget_usd=None, attempt=1, claude_bin='claude')

                def view(case, oj, target, **kwargs):
                    target.mkdir(parents=True)
                    return {}
                environment = Mock()
                environment.default_path.return_value = '/opt/abench/harness/bin:/usr/bin:/bin'

                def construct(args, paths, *rest, **kwargs):
                    environment.paths = paths
                    return environment
                output = io.StringIO()
                with contextlib.ExitStack() as stack:
                    for target, replacement in (
                        ('agents.models.socket.getaddrinfo', Mock(return_value=DNS)),
                        ('agents.runner.DockerAgentEnvironment', Mock(side_effect=construct)),
                        ('images.image_attestation', Mock(return_value={'locked': True})),
                        ('catalog.suite_cases', Mock(return_value=([{'id': args.case}], 'all@2.2.0'))),
                        ('catalog.snapshot', Mock(return_value={})),
                        ('sandbox_runner.build_agent_view', Mock(side_effect=view)),
                        ('sandbox_runner.paper_index_info', Mock(return_value=None)),
                        ('sandbox_runner.agent_prompt', Mock(return_value='test prompt'))):
                        stack.enter_context(patch(target, replacement))
                    env = {'DEEPSEEK_API_KEY': 'sk-test-only'}
                    if value:
                        env['ABENCH_ALLOW_PROVIDER_TOOLS'] = value
                    stack.enter_context(patch.dict(os.environ, env))
                    if not value:
                        os.environ.pop('ABENCH_ALLOW_PROVIDER_TOOLS', None)
                    stack.enter_context(contextlib.redirect_stdout(output))
                    self.assertEqual(run(args), 0)
                plan = json.loads(output.getvalue())
                self.assertEqual(plan['harness_restrictions'], restrictions)
                self.assertEqual(plan['run_config']['model'], label)
                self.assertEqual(plan['run_config']['run_lock']['agent'].get('provider_tools'),
                                 'allowed' if value else None)
                self.assertNotIn('sk-test-only', output.getvalue())

if __name__ == '__main__':
    unittest.main()
