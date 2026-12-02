"""Apply the recorded agent's restrictions to an independently produced judge result."""
from __future__ import annotations


def lost_model_access(agent_record: dict, run) -> dict | None:
    """errors.model_access_lost from the run's own egress log (run/egress_log.jsonl), used only when the file is the one
    agent_run.json summarized (the same sha256) and its hash chain was intact; None otherwise."""
    import calendar
    import hashlib
    import json
    import time
    from pathlib import Path
    from agents.errors import model_access_lost, provider_hosts
    network = agent_record.get('network') or {}
    summary = network.get('summary') or {}
    path = Path(run) / 'egress_log.jsonl'
    if network.get('mode') != 'egress' or summary.get('chain_ok') is not True or path.is_symlink() or not path.is_file():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary.get('log_sha256'):
        return None
    try:
        started = calendar.timegm(time.strptime(str(agent_record.get('started_at')), '%Y-%m-%dT%H:%M:%SZ'))
        session_end = started + float(agent_record['agent_wall_seconds'])
    except (KeyError, TypeError, ValueError):
        return None
    official = ()
    if (agent_record.get('model_endpoint') or {}).get('auth'):
        from egress_proxy import load_policy
        official = (load_policy().get('harness_allow') or {}).get(agent_record.get('harness')) or ()
    entries = []
    for line in raw.splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:
            return None          # cannot happen with an intact chain; never judge from part of a log
    return model_access_lost(entries, provider_hosts(agent_record, official), session_end)


def apply_agent_attestation(evaluation: dict, agent_record: dict, run=None) -> dict:
    """Only reduce scoreability; judging can never upgrade the agent's recorded isolation or run mode.
    Image digest locks and the CLI version are required in strict mode (ABENCH_STRICT=1) only; they stay recorded.
    run: the run directory, whose egress log shows whether a failed session lost its model provider (lost_model_access);
    the runner's own judging and `abench judge` pass it."""
    from strictness import strict
    sandbox = agent_record.get('sandbox') or {}
    network = agent_record.get('network') or {}
    attestation = sandbox.get('image_attestation') or {}
    evaluation['agent_isolation'] = {'kind': agent_record.get('isolation'), 'sandbox': sandbox}
    reasons = []
    if agent_record.get('run_mode') != 'benchmark':
        reasons.append('agent run was not a benchmark')
    if agent_record.get('isolation') != 'container' or sandbox.get('backend') != 'docker':
        reasons.append('agent used host_soft isolation')
    if not sandbox.get('verified') or (strict() and not attestation.get('locked')):
        reasons.append('agent container or published image digest not verified')
    from agents import HARNESSES
    if strict() and agent_record.get('harness') in HARNESSES:
        cli = sandbox.get('harness_cli_version') or {}
        if (cli.get('verified') is not True or not cli.get('requested_version')
                or cli.get('actual_version') != cli.get('requested_version')):
            reasons.append('actual harness CLI version not verified')
        # The bundle's content lock is reported (image_locks) but not required: the verified CLI version above
        # identifies the harness, and a copy whose file modes differ is the same CLI (user, 2026-11-04).
    if sandbox.get('resources_enforced') is not True:
        reasons.append('container resource limits are not enforced')
    remaining = (sandbox.get('cleanup') or {}).get('remaining') or {}
    if any(remaining.values()):
        reasons.append('agent Docker cleanup is incomplete')
    if sandbox.get('shared_gpu_validation'):
        reasons.append('shared GPU validation; exclusive GPU allocation is not guaranteed')
    if sandbox.get('validation_cpu_override'):
        reasons.append('CPU validation override of a GPU case')
    elif sandbox.get('hardware_matches') is not True and not sandbox.get('shared_gpu_validation'):
        reasons.append('agent development resource allocation is unverified or does not match the case requirements')
    # A GPU model other than the case's reference class is reported, not penalised.
    evaluation['agent_hardware'] = {'gpu_class_matches': sandbox.get('gpu_class_matches'),
                                    'gpus': [{k: g.get(k) for k in ('name', 'class', 'memory_mb')}
                                             for g in sandbox.get('gpu_inventory') or []]}
    locks = {'agent': attestation.get('lock'), 'judge': (evaluation.get('judge_dependency') or {}).get('image_lock'),
             'sidecar': ((sandbox.get('sidecar') or {}).get('image_attestation') or {}).get('lock'),
             'harness': (sandbox.get('harness_bundle') or {}).get('lock')}
    evaluation['image_locks'] = locks
    if 'local' in locks.values():
        evaluation['image_lock_note'] = ('scored with host-local locks (spec/env/images.local.lock.yaml): the images '
                                         'and harness bundles are unpublished and cannot be pulled elsewhere')
    if sandbox.get('platform') != 'linux/amd64':
        reasons.append('non-reference platform')
    if network.get('mode') not in ('none', 'egress'):
        reasons.append('open or unverified agent network')
    if network.get('mode') == 'egress':
        if not (network.get('summary') or {}).get('chain_ok'):
            reasons.append('egress log chain not verified')
        if strict() and not (sandbox.get('sidecar', {}).get('image_attestation') or {}).get('locked'):
            reasons.append('egress sidecar image has no verified published digest')
    budget = agent_record.get('budget') or {}
    if budget.get('over_budget') is True:
        reasons.append('development budget exceeded')
    elif budget.get('over_budget') is not False:
        reasons.append('development budget not attested (resource use was not metered)')
    if agent_record.get('harness') == 'oracle':
        reasons.append('reference calibration run')
    used = (agent_record.get('provider_tool_use') or {}).get('completed') or []
    # From the run's own record, never the current environment: a run started with ABENCH_ALLOW_PROVIDER_TOOLS=1
    # allowed these tools (it is filed as <model>+provider-tools); a record without the field disabled them.
    allowed = (agent_record.get('harness_restrictions') or {}).get('provider_tools') == 'allowed'
    if allowed:
        evaluation['provider_tools'] = 'allowed'
    if used and not allowed:
        # e.g. agy's search_web runs at the model provider: neither the egress proxy nor the case blocklist saw it
        names = ', '.join(sorted({str(call.get('tool')) for call in used}))
        reasons.append(f'disabled provider-side tool ran outside the logged egress proxy ({names})')
    from agents.errors import PROVIDER_ERRORS
    if agent_record.get('error_type') in PROVIDER_ERRORS:
        reasons.append(f"model provider error ({agent_record['error_type']}): the run does not measure the agent")
    elif run is not None and agent_record.get('status') == 'failed' and agent_record.get('error_type') == 'agent_error':
        # A session that failed after its model provider became unreachable through the egress proxy (e.g. the
        # upstream proxy went down) lost its model to the infrastructure: like a provider error, it does not measure
        # the agent. Decided from the proxy's own log, never from harness or tool output; agent_run.json is unchanged.
        # A timed-out session is not checked: its deadline ended it (owner, 2026-11-30).
        lost = lost_model_access(agent_record, run)
        if lost:
            evaluation['agent_outcome'] = {'error_type': 'provider_unavailable', 'recorded_error_type': 'agent_error',
                                           'evidence': lost}
            reasons.append(f"model provider error (provider_unavailable): the model endpoint was unreachable through "
                           f"the egress proxy when the session failed ({lost['unreachable_connections']} failed "
                           f"connections, {lost['first_started_at']} to {lost['last_ended_at']}), so the run does not "
                           f"measure the agent")
    # A session that hit its deadline or ended with an error is judged on the submission it left, like any other run
    # (owner, 2026-11-26; upstream main's behaviour): its status and error_type stay in agent_run.json as information.
    if reasons:
        evaluation['scorable'] = False
        previous = evaluation.get('scoreability_reason')
        # The judge may already give the same reason (a CPU override or cap applies to both containers).
        pieces = [piece for x in [previous, *reasons] if x for piece in x.split('; ')]
        evaluation['scoreability_reason'] = '; '.join(dict.fromkeys(pieces))
    return evaluation
