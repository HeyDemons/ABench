"""One tiny authenticated request per model protocol, sent from the agent container before the timed session.

It uses the same base URL, credential variable and proxy path as the harness, so an unreachable endpoint or a
rejected key stops the run before any development time or budget is spent. On an OpenAI protocol the harness may name
the role its own requests give the system prompt (system or developer; Agent.preflight): the request then carries a
system prompt in that role, so an endpoint that refuses the role fails here, as a provider error, not in the session."""
import json

from .base import Launch

CODE = r'''import json, os, urllib.error, urllib.request
api, base, model = os.environ['ABENCH_PREFLIGHT_API'], os.environ['ABENCH_PREFLIGHT_URL'].rstrip('/'), os.environ['ABENCH_PREFLIGHT_MODEL']
key = os.environ[os.environ['ABENCH_PREFLIGHT_KEY_ENV']]
role = os.environ.get('ABENCH_PREFLIGHT_ROLE')
ask = 'Reply pong'
instruction = [{'role': role, 'content': 'You are a connectivity check.'}] if role else []
if api == 'anthropic':
    url, headers = base + '/v1/messages', {'x-api-key': key, 'anthropic-version': '2023-06-01'}
    body = {'model': model, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': ask}]}
elif api == 'openai-responses':
    url, headers = base + '/responses', {'Authorization': 'Bearer ' + key}
    body = {'model': model, 'input': instruction + [{'role': 'user', 'content': ask}] if role else ask, 'max_output_tokens': 64}
elif api == 'openai-chat':
    url, headers = base + '/chat/completions', {'Authorization': 'Bearer ' + key}
    body = {'model': model, 'max_tokens': 16, 'messages': instruction + [{'role': 'user', 'content': ask}]}
elif api == 'gemini':
    url, headers = base + '/v1beta/models/' + model + ':generateContent', {'x-goog-api-key': key}
    body = {'contents': [{'role': 'user', 'parts': [{'text': ask}]}], 'generationConfig': {'maxOutputTokens': 64}}
else:
    raise SystemExit('unsupported protocol ' + api)
request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', **headers})
try:
    with urllib.request.urlopen(request, timeout=45) as response:
        reply = json.load(response)
except urllib.error.HTTPError as error:
    print(json.dumps({'abench_preflight_error': {'status': error.code, 'message': error.read(2000).decode('utf-8', 'replace'),
                                                 **({'role': role} if role else {})}}))
    raise SystemExit(3)
except (urllib.error.URLError, OSError, ValueError) as error:
    print(json.dumps({'abench_preflight_error': {'status': None, 'message': 'connection error: ' + str(getattr(error, 'reason', error))}}))
    raise SystemExit(3)
if not isinstance(reply, dict) or 'error' in reply:
    raise SystemExit('model preflight returned no usable response')
print('authenticated')
'''


def preflight_failure(output: bytes, stderr: bytes = b'', summarize=None) -> dict:
    """Classified failure of a preflight run from its output; a connection failure counts as provider_unavailable.
    summarize: the harness's own summary of a subscription preflight, which runs the CLI itself (Codex by default)."""
    from .errors import classify
    for line in reversed(output.decode('utf-8', 'replace').splitlines()):
        if '"abench_preflight_error"' in line:
            try:
                error = json.loads(line)['abench_preflight_error']
            except (ValueError, KeyError):
                break
            kind = classify(error.get('status'), error.get('message', '')) or (
                'provider_unavailable' if error.get('status') is None else 'provider_rejected')
            failure = {'error_type': kind, 'status': error.get('status'), 'message': str(error.get('message', ''))[:500]}
            if error.get('role') == 'developer' and error.get('status') in (400, 422):
                failure['hint'] = ('the request gave the system prompt the developer role, as the harness will; if the '
                                   'endpoint does not accept it, set compat: {supports_developer_role: false} on its '
                                   'spec/models.yaml entry')
            return failure
    # Subscription preflight runs the CLI itself, which reports provider failures in its own events (and agy on stderr).
    from .trajectory import summarize_codex
    trace = (summarize or summarize_codex)(output, stderr)
    if trace:
        provider = trace.get('provider_error') or {}
        message = provider.get('message') or trace['result'].get('error')
        if message:
            return {'error_type': provider.get('error_type') or 'provider_unavailable',
                    'status': provider.get('status'), 'message': message[:500]}
    return {'error_type': 'provider_unavailable', 'status': None, 'message': 'preflight produced no response'}


def protocol_preflight(endpoint, instruction_role=None) -> Launch:
    """instruction_role: on openai-chat and openai-responses, the role (system or developer) the harness gives its
    system prompt; None sends the user message alone."""
    if instruction_role not in (None, 'system', 'developer'):
        raise ValueError(f'unknown preflight instruction role {instruction_role!r}')
    return Launch(['python3', '-c', CODE], {'ABENCH_PREFLIGHT_API': endpoint['api'],
                                            'ABENCH_PREFLIGHT_URL': endpoint['base_url'],
                                            'ABENCH_PREFLIGHT_MODEL': endpoint['model'],
                                            'ABENCH_PREFLIGHT_KEY_ENV': endpoint['key_env'],
                                            **({'ABENCH_PREFLIGHT_ROLE': instruction_role} if instruction_role else {})})
