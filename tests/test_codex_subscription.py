"""Subscription auth boundary: private injection, endpoint restrictions and token rotation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from agents import get_agent
from agents.credentials import credential, credential_secrets, auth_lock, persist_auth
from agents.models import resolve
from egress_proxy import policy_for_case, decide


def cache(access='test-access-token', refresh='test-refresh-token'):
    return json.dumps({'auth_mode': 'chatgpt', 'OPENAI_API_KEY': None,
                       'tokens': {'access_token': access, 'refresh_token': refresh,
                                  'id_token': 'test-id-token', 'account_id': 'test-account'}})


class SubscriptionTest(unittest.TestCase):
    def test_official_endpoint_and_cli_preflight_only(self):
        agent = get_agent('codex')
        with patch('agents.models.socket.getaddrinfo', return_value=[]):
            ep = resolve(agent, 'codex-chatgpt')
            with self.assertRaises(ValueError):
                resolve(agent, 'codex-chatgpt', base_url='https://elsewhere.example')
            with self.assertRaises(ValueError):
                resolve(get_agent('dsh'), 'codex-chatgpt')
        paths = {'home': Path('/abench/workspace/.home'), 'workspace': Path('/abench/workspace')}
        launch = agent.launch(None, paths, 'prompt', ep)
        config = launch.files['.codex/config.toml']
        self.assertIn('forced_login_method = "chatgpt"', config)
        self.assertNotIn('env_key', config)
        self.assertNotIn('base_url', config)
        self.assertIn('codex_auth.py', ' '.join(launch.argv))
        self.assertIn('codex', agent.preflight(ep).argv)
        pol = policy_for_case({}, 'codex', ep)
        self.assertTrue(decide(pol, 'chatgpt.com', 443)[0])
        self.assertTrue(decide(pol, 'auth.openai.com', 443)[0])
        self.assertFalse(decide(pol, 'api.openai.com', 443)[0])
        self.assertFalse(decide(pol, 'huggingface.co', 443)[0])

    def test_private_cache_injection_does_not_overwrite_refresh(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / 'auth.json'
            env = {**os.environ, 'CODEX_HOME': raw, 'ABENCH_CODEX_AUTH_JSON': cache(),
                   'OPENAI_API_KEY': 'must-not-be-inherited'}
            command = [sys.executable, str(ROOT/'tools/agents/codex_auth.py'), sys.executable, '-c',
                       "import os; assert 'ABENCH_CODEX_AUTH_JSON' not in os.environ; "
                       "assert 'OPENAI_API_KEY' not in os.environ; print('ok')"]
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), 'ok')
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.read_text(), cache())
            path.write_text(cache('refreshed-access', 'refreshed-refresh'))
            subprocess.run(command, env=env, capture_output=True, check=True)
            self.assertEqual(json.loads(path.read_text())['tokens']['access_token'], 'refreshed-access')

    def test_rotation_is_atomic_and_cannot_overwrite_an_external_login(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw)/'auth.json'
            path.write_text(cache())
            ep = {'auth': 'chatgpt', 'key_env': 'ABENCH_CODEX_AUTH_JSON'}
            with patch.dict(os.environ, {'ABENCH_CODEX_AUTH_FILE': str(path)}):
                self.assertEqual(credential(ep), cache())
                self.assertIn('test-refresh-token', credential_secrets(ep))
                with auth_lock(ep):
                    with self.assertRaisesRegex(ValueError, 'in use'):
                        with auth_lock(ep):
                            pass
                    persist_auth(cache(), cache('new-access', 'new-refresh'))
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                with self.assertRaisesRegex(ValueError, 'externally'):
                    persist_auth(cache(), cache('newer-access', 'newer-refresh'))
                path.write_text(json.dumps({'auth_mode': 'apikey', 'OPENAI_API_KEY': 'key'}))
                with self.assertRaisesRegex(ValueError, 'ChatGPT login'):
                    credential(ep)


    def test_rotated_tokens_are_also_secrets(self):
        ep = {'auth': 'chatgpt', 'key_env': 'ABENCH_CODEX_AUTH_JSON', 'refreshed': cache('rotated-access', 'rotated-refresh')}
        self.assertIn('rotated-access', credential_secrets(ep))
        self.assertIn('rotated-refresh', credential_secrets(ep))


if __name__ == '__main__':
    unittest.main()
