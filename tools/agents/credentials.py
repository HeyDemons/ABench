"""Operator-side credentials. Only credential names and auth mode belong in run records.

A subscription login (auth: chatgpt for Codex, auth: antigravity for agy) is a private cache file on the operator's
host. The runner passes its content to the container in the model configuration's key_env, a helper there installs
it in the CLI's HOME with mode 0600, and the refreshed file is written back after the run, one run per cache."""
import base64
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]

# auth mode -> its harness, the variable naming the operator's cache file (and its default) and the container helper
SUBSCRIPTIONS = {
    'chatgpt': {'harness': 'codex', 'label': 'Codex subscription', 'file_env': 'ABENCH_CODEX_AUTH_FILE',
                'default': '~/.codex/auth.json', 'key_env': 'ABENCH_CODEX_AUTH_JSON', 'helper': 'codex_auth.py'},
    # agy's own file when it logs in with AGY_CLI_FORCE_FILE_TOKEN_STORAGE=true (without it a desktop keyring is used)
    'antigravity': {'harness': 'agy', 'label': 'Antigravity subscription', 'file_env': 'ABENCH_AGY_AUTH_FILE',
                    'default': '~/.gemini/antigravity-cli/antigravity-oauth-token', 'key_env': 'ABENCH_AGY_AUTH_B64',
                    'helper': 'agy_auth.py'},
}
AGY_TOKEN_FILE = '.gemini/antigravity-cli/antigravity-oauth-token'     # HOME-relative, inside the container
AGY_CACHE_BYTES = 1024 * 1024


def subscription(endpoint):
    """The subscription login an endpoint authenticates with (SUBSCRIPTIONS entry), or None for an API key."""
    return SUBSCRIPTIONS.get((endpoint or {}).get('auth'))


def auth_path(endpoint=None):
    """The operator's cache file of a subscription endpoint (the Codex cache when none is given)."""
    entry = subscription(endpoint) or SUBSCRIPTIONS['chatgpt']
    return Path(os.environ.get(entry['file_env']) or entry['default']).expanduser()


def validate_chatgpt(text):
    try:
        data = json.loads(text)
        tokens = data['tokens']
        if (data.get('auth_mode') not in (None, 'chatgpt') or data.get('OPENAI_API_KEY')
                or not all(isinstance(tokens.get(k), str) and tokens[k]
                           for k in ('access_token', 'refresh_token', 'id_token'))):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError('Codex auth cache must contain a ChatGPT login; run codex login first') from None
    return data


def antigravity_bytes(text):
    """The login cache carried as base64 text (its format is not known to ABench, so its bytes are opaque): checked
    only for being non-empty and small."""
    try:
        data = base64.b64decode(text, validate=True)
    except ValueError:
        raise ValueError('Antigravity login cache is not valid base64') from None
    if not data.strip() or len(data) > AGY_CACHE_BYTES:
        raise ValueError('Antigravity login cache is empty or too large; log in with agy again')
    return data


def read_antigravity(path):
    """The operator's agy token file as base64 text, refused unless it is private (no group or other access) and
    outside the repository, where an export or commit could carry it."""
    path = Path(path)
    if path.stat().st_mode & 0o077:
        raise ValueError(f'Antigravity login cache {path} must be private: chmod 600 it')
    if path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Antigravity login cache must be kept outside the repository')
    text = base64.b64encode(path.read_bytes()).decode()
    antigravity_bytes(text)
    return text


def antigravity_secrets(data):
    """Strings of an agy token file that a log could contain: the content as text (raw, stripped, JSON-escaped) and,
    when it is JSON (also inside go-keyring's base64 wrapping), its string values except descriptive fields."""
    text = data.decode('utf-8', 'replace')
    stripped = text.strip()
    values, layers = [text, stripped, json.dumps(stripped)[1:-1]], [stripped]
    if stripped.startswith('go-keyring-base64:'):
        try:
            layers.append(base64.b64decode(stripped.split(':', 1)[1]).decode('utf-8', 'replace'))
        except ValueError:
            pass

    def leaves(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from leaves(v, k)
        elif isinstance(value, list):
            for v in value:
                yield from leaves(v, key)
        elif isinstance(value, str) and key not in ('token_type', 'expiry', 'expires_at', 'scope', 'scopes', 'type'):
            yield value
    for layer in layers:
        try:
            values += list(leaves(json.loads(layer)))
        except ValueError:
            continue
    return values


def credential(endpoint):
    if not endpoint:
        return ''
    if endpoint.get('auth') == 'antigravity':
        try:
            return read_antigravity(auth_path(endpoint))
        except OSError:
            raise ValueError('Antigravity login cache unavailable; set ABENCH_AGY_AUTH_FILE to the '
                             'antigravity-oauth-token file of an agy login') from None
    if endpoint.get('auth') != 'chatgpt':
        return os.environ.get(endpoint['key_env'], '')
    try:
        text = auth_path().read_text()
    except OSError:
        raise ValueError('Codex ChatGPT auth cache unavailable; set ABENCH_CODEX_AUTH_FILE to auth.json') from None
    validate_chatgpt(text)
    return text


def credential_secrets(endpoint):
    """Secret strings to keep out of collected logs; endpoint['refreshed'] supplies a cache rotated during the run."""
    text = endpoint.get('refreshed') if endpoint and endpoint.get('refreshed') else credential(endpoint)
    values = [text] if text else []
    if text and endpoint.get('auth') == 'chatgpt':
        values += list(validate_chatgpt(text)['tokens'].values())
    elif text and endpoint.get('auth') == 'antigravity':
        values += antigravity_secrets(antigravity_bytes(text))
    return [v for v in values if isinstance(v, str) and len(v) >= 8]


REDACTED = b'[REDACTED]'
# The logs a run collects under logs/ (the harness's native session logs are withheld instead, native_logs.py).
COLLECTED_LOGS = ('agent_stdout.log', 'agent_stderr.log', 'preflight_stdout.log', 'preflight_stderr.log',
                  'harness_version_stdout.log', 'harness_version_stderr.log')


def redact_logs(logs, secrets, names=COLLECTED_LOGS):
    """Rewrite each named log with every secret value of 8 characters or more replaced by [REDACTED].

    Returns the replacements made per file name, never the values. A file without a secret is not rewritten, so a
    second pass with the same values changes nothing."""
    values = sorted({s.encode() for s in secrets if isinstance(s, str) and len(s) >= 8}, key=len, reverse=True)
    counts = {}
    for name in names if values else ():
        path = Path(logs) / name
        if path.is_symlink() or not path.is_file():
            continue
        data, found = path.read_bytes(), 0
        for value in values:                   # longest first: a value containing another is replaced whole
            found += data.count(value)
            data = data.replace(value, REDACTED)
        if found:
            temp = path.with_name('.' + name + '.redacting')
            temp.write_bytes(data)
            temp.replace(path)
            counts[name] = found
    return counts


@contextmanager
def auth_lock(endpoint, enabled=True):
    # NFS flock also serializes refresh-token rotation across the two GPU hosts.
    entry = subscription(endpoint)
    if not enabled or not entry:
        yield
        return
    with Path(str(auth_path(endpoint)) + '.abench.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{entry['label']} auth cache is in use by another run; retry after it finishes") from None
        yield


# How each login cache is read back from the container: Codex's auth.json as text, agy's token file as base64.
READ_BACK = {
    'chatgpt': "import os,pathlib; print((pathlib.Path(os.environ['CODEX_HOME'])/'auth.json').read_text(),end='')",
    'antigravity': ("import base64,os,pathlib; print(base64.b64encode((pathlib.Path(os.environ['HOME'])/"
                    f"'{AGY_TOKEN_FILE}').read_bytes()).decode(),end='')"),
}


def capture_auth(environment, env, endpoint, directory):
    """Read refreshed credentials into a private temporary directory, never the result tree."""
    if not subscription(endpoint):
        return None
    from .base import Launch
    folder = Path(directory) / 'private-auth'
    folder.mkdir(mode=0o700, exist_ok=True)
    out, err = folder / 'auth.json', folder / 'error'
    out.touch(mode=0o600)
    err.touch(mode=0o600)
    status, rc = environment.execute(Launch(['python3', '-c', READ_BACK[endpoint['auth']]]), env, 15, out, err)
    if status != 'succeeded' or rc != 0:
        return None
    text = out.read_text()
    if endpoint['auth'] == 'antigravity':
        try:
            antigravity_bytes(text)
        except ValueError:
            return None             # emptied or replaced by the agent: nothing to write back
        return text
    validate_chatgpt(text)
    return text


def _same_login(before, after):
    """While agy's cache format is unknown, a refresh may change its values but must keep its form: when the original is
    a JSON object, the refreshed file must be one that still has every field whose name mentions a token."""
    try:
        old = json.loads(before)
    except ValueError:
        return
    try:
        new = json.loads(after)
    except ValueError:
        new = None
    if isinstance(old, dict) and not (isinstance(new, dict) and {k for k in old if 'token' in k.lower()} <= set(new)):
        raise ValueError('agy rewrote its login cache in another form during the run; it was not written back')


def persist_auth(original, refreshed, endpoint=None):
    """Write a cache refreshed during the run back to the operator's file, atomically, unless it changed meanwhile.
    endpoint selects the login (the Codex cache when none is given)."""
    endpoint = endpoint or {'auth': 'chatgpt'}
    if not refreshed or refreshed == original:
        return
    path = auth_path(endpoint)
    if endpoint.get('auth') == 'antigravity':
        before, after = antigravity_bytes(original), antigravity_bytes(refreshed)
        _same_login(before, after)
        if path.read_bytes() != before:
            raise ValueError('Antigravity login cache changed externally; refreshed cache was not written over it')
        data = after
    else:
        before, after = validate_chatgpt(original), validate_chatgpt(refreshed)
        if before['tokens'].get('account_id') != after['tokens'].get('account_id'):
            raise ValueError('Codex changed ChatGPT account during the run; auth cache was not updated')
        if path.read_text() != original:
            raise ValueError('Codex auth cache changed externally; refreshed cache was not written over it')
        data = refreshed.encode()
    fd, name = tempfile.mkstemp(prefix='.abench-auth-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
