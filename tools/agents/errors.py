"""Classify why a harness run failed, from the harness's own structured events and diagnostics (never tool output).

A provider error (bad key, exhausted quota, rate limit, provider outage, unknown model, a request format the endpoint
refuses before the model answered) means the run did not measure the agent: it is unscorable, and jobs retry the
transient kinds instead of counting a failure. Every other failure (agent_error, timeout, context_length) is the
agent's own result, except that the judge also checks a failed session's egress log: one that lost its model provider
when it ended (model_access_lost) is unscorable as well (agents.scoring), while agent_run.json keeps the error_type
recorded here."""
from __future__ import annotations

import re
import time

PROVIDER_ERRORS = ('provider_auth', 'provider_quota', 'provider_rate_limit', 'provider_unavailable', 'model_not_found',
                   'provider_rejected')
# provider_rejected: a preflight request refused for another reason, or a session's first request refused for its
# format (rejected_request): the endpoint and the harness's configuration for it do not fit (e.g. models.yaml compat).
RETRYABLE = ('provider_rate_limit', 'provider_unavailable')

# keyword groups, checked in order: quota before rate limit (OpenAI reports insufficient_quota with status 429)
_KEYWORDS = (
    ('provider_quota', ('insufficient balance', 'insufficient_quota', 'quota', 'billing', 'payment required', 'credit balance')),
    ('provider_auth', ('invalid api key', 'invalid_api_key', 'unauthorized', 'unauthenticated', 'authentication',
                       'auth_failed', 'api key not valid', 'permission denied', 'permission_denied')),
    ('provider_rate_limit', ('rate limit', 'rate_limit', 'too many requests', 'resource_exhausted', 'rate_limited')),
    ('model_not_found', ('model_not_found', 'model not found', 'unknown model', 'does not exist')),
    ('context_length', ('context length', 'context_length', 'context window', 'maximum context', 'prompt is too long',
                        'too many tokens')),
    ('provider_unavailable', ('overloaded', 'server error', 'server_error', 'internal error', 'service unavailable',
                              'bad gateway', 'gateway timeout', 'high demand', 'temporarily unavailable',
                              'connection refused', 'connection reset', 'econnrefused', 'enotfound', 'fetch failed',
                              'network error', 'timed out')),
)
_STATUS = re.compile(r'(?:status|code|error|api error)\D{0,4}([45]\d\d)\b', re.IGNORECASE)
# A request refused for its format: a role, field or parameter the harness sends for this endpoint that the endpoint
# does not take ("422 messages[0].role: unknown variant `developer`", "Unsupported parameter: 'store'"). Only these
# wordings with HTTP 400 or 422, below every other kind (a context-length error stays context_length); an oversized
# body (413) or other 400s keep their classification. run_error_type further requires that the model had not answered.
_REJECTED_REQUEST = ('unknown variant', 'unknown field', 'unsupported parameter', 'unrecognized request argument',
                     'extra inputs are not permitted')
# the status a harness diagnostic leads with after its own code: DSH's "INVALID_REQUEST: 422 ..." or "PI_AI_ERROR: 422 ..."
_LEADING_STATUS = re.compile(r'^(?:[a-z_]+:\s*)?([45]\d\d)\b', re.IGNORECASE)


def status_of(text: str) -> int | None:
    match = _STATUS.search(text or '')
    return int(match[1]) if match else None


def rejected_request(status: int | None, text: str) -> bool:
    """Whether a failure is the endpoint refusing the request's format (a role, field or parameter), from its HTTP
    status (or the one its message leads with) and its wording."""
    lowered = (text or '').lower()
    leading = _LEADING_STATUS.match(lowered.strip())
    status = status or status_of(lowered) or (int(leading[1]) if leading else None)
    return status in (400, 422) and (any(w in lowered for w in _REJECTED_REQUEST)
                                     or 'role' in lowered and 'developer' in lowered)


def model_responded(summary: dict | None) -> bool:
    """Whether a session got anything from its model before it ended: a tool call, counted tokens or reply text."""
    summary = summary or {}
    usage = summary.get('usage') or {}
    return bool(summary.get('tool_calls') or (summary.get('result') or {}).get('final_text')
                or any(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in usage.values()))


def classify(status: int | None = None, text: str = '') -> str | None:
    """error_type of one failure from its HTTP status and message; None when neither identifies it."""
    lowered = (text or '').lower()
    status = status or status_of(lowered)
    if status == 402:
        return 'provider_quota'
    for kind, words in _KEYWORDS:
        if any(w in lowered for w in words):
            return kind
    if rejected_request(status, lowered):
        return 'provider_rejected'
    if status in (401, 403):
        return 'provider_auth'
    if status == 429:
        return 'provider_rate_limit'
    if status == 404:
        return 'model_not_found'
    if status and status >= 500:
        return 'provider_unavailable'
    return None


def run_error_type(status: str, summary: dict | None) -> str | None:
    """Why a run failed; None when it succeeded. A provider error counts only when it ended the run: the harness's
    last event, or what it was still retrying when the session deadline arrived. A request refused for its format
    (provider_rejected) counts only before the model answered anything: later requests carry what the model produced
    (tool calls, a long context), which the agent may have shaped."""
    summary = summary or {}
    result = summary.get('result') or {}
    if status == 'succeeded' and not result.get('is_error'):
        return None
    provider = summary.get('provider_error') or {}
    if (provider.get('terminal') and provider.get('error_type')
            and not (provider['error_type'] == 'provider_rejected' and model_responded(summary))):
        return provider['error_type']
    if status == 'timeout':
        return 'timeout'
    if classify(None, str(result.get('error') or result.get('final_text') or '')) == 'context_length':
        return 'context_length'
    return 'agent_error'


def provider_hosts(record: dict, official=()) -> set[str]:
    """Hosts of a run's model provider: its model endpoint host and, for a subscription login (model_endpoint.auth),
    those of the harness's official hosts (official: egress policy harness_allow) that the run's own egress policy kept."""
    endpoint = record.get('model_endpoint') or {}
    hosts = {str(endpoint['host']).lower()} if endpoint.get('host') else set()
    if endpoint.get('auth'):
        kept = {str(h).lower() for h in (((record.get('network') or {}).get('policy') or {}).get('allow') or [])}
        hosts |= {str(h).lower() for h in official if str(h).lower() in kept}
    return hosts


def model_access_lost(entries, hosts, session_end: float, *, min_failures: int = 2, window: float = 300.0,
                      slack: float = 5.0) -> dict | None:
    """Evidence that a session lost its model provider through the infrastructure when it ended, from its egress log
    entries (egress_proxy records: t = end in Unix seconds, seconds, allowed, error, bytes_up, bytes_down); None when
    the log does not show it. Only the proxy writes these entries, never the agent or the harness.

    Each allowed connection to one of hosts that started by session_end (plus slack: started_at has whole seconds) is
    unreachable (the proxy recorded an error and moved no byte: it could not reach the provider and answered 502),
    reached (no error, the provider sent bytes) or neutral (anything else, e.g. a client that hung up). Access was lost
    when at least min_failures unreachable connections started after the last reached one ended, and the last of them
    ended at most window seconds before session_end: the harness kept retrying and never got through again."""
    hosts = {str(h).lower().rstrip('.') for h in hosts if h}
    attempts = []
    for e in entries:
        if not isinstance(e, dict) or e.get('allowed') is not True or not isinstance(e.get('t'), (int, float)):
            continue
        if str(e.get('host', '')).lower().rstrip('.') not in hosts:
            continue
        started = e['t'] - float(e.get('seconds') or 0)
        if started <= session_end + slack:
            attempts.append((started, e))
    reached = [e['t'] for _, e in attempts if not e.get('error') and (e.get('bytes_down') or 0) > 0]
    after = max(reached, default=None)
    failed = sorted(((started, e) for started, e in attempts
                     if e.get('error') and not e.get('bytes_up') and not e.get('bytes_down')
                     and (after is None or started >= after)), key=lambda x: x[1]['t'])
    if len(failed) < min_failures or session_end - failed[-1][1]['t'] > window:
        return None

    def iso(t):
        return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t)) if t is not None else None
    return {'basis': 'egress_log', 'hosts': sorted(hosts), 'unreachable_connections': len(failed),
            'first_started_at': iso(failed[0][0]), 'last_ended_at': iso(failed[-1][1]['t']),
            'last_reached_ended_at': iso(after), 'session_ended_at': iso(session_end),
            'seconds_before_session_end': round(session_end - failed[-1][1]['t'], 1),
            'errors': sorted({str(e['error'])[:200] for _, e in failed})}


# Why judging a collected submission stopped, by exception class (the first match along its MRO), in the manner of a
# central policy table: Docker, transfer and connection failures are the infrastructure's, so the same submission is
# judged again without rerunning the agent; anything else (a changed case, a rejected container configuration, a
# hash mismatch) is final.
JUDGE_FAILURES = {'DockerError': ('judge_infrastructure', True), 'TimeoutExpired': ('judge_infrastructure', True),
                  'TimeoutError': ('judge_infrastructure', True), 'ConnectionError': ('judge_infrastructure', True)}


def judge_failure(exc: BaseException) -> dict:
    """phase, exception_type, kind and retryable of an exception that stopped judging."""
    kind, retryable = next((JUDGE_FAILURES[c.__name__] for c in type(exc).__mro__ if c.__name__ in JUDGE_FAILURES),
                           ('judge_error', False))
    return {'phase': 'judge', 'exception_type': type(exc).__name__, 'kind': kind, 'retryable': retryable}


def retryable_judge_failure(evaluation: dict | None) -> bool:
    """A judge_error evaluation caused by the infrastructure: the collected submission can be judged again."""
    evaluation = evaluation or {}
    failure = evaluation.get('failure') or {}
    return evaluation.get('verdict') == 'judge_error' and failure.get('phase') == 'judge' and failure.get('retryable') is True
