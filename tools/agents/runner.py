"""Orchestrate view construction, environment execution, collection and independent judging."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import yaml
from agents import get_agent, run_dir
from agents.models import label, resolve
from agents.credentials import credential, credential_secrets, auth_lock, capture_auth, persist_auth, redact_logs
from agents.credentials import subscription
from agents.workspace import resource_limits
from runtime.agent import DockerAgentEnvironment, HostSoftEnvironment
from runtime.cleanup import shielded
from strictness import enforce, policy_name, strict, warn


def verify_harness_version(adapter, args, environment, env, result, *, secrets=()):
    """Verify the installed executable before authentication or metering, retaining failed setup evidence.
    secrets: values redacted from the version logs before they are hashed (redact_logs)."""
    probe = adapter.version_probe(args)
    if probe is None:
        return None
    logs = result / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    stdout, stderr = logs / 'harness_version_stdout.log', logs / 'harness_version_stderr.log'
    # Never expose credentials to the version subprocess, or allow it to inherit the model's proxy/endpoint.
    version_env = {k: v for k, v in env.items() if k in ('HOME', 'TMPDIR', 'PATH', 'LANG', 'LC_ALL', 'CODEX_HOME')}
    record = {'harness': adapter.name, 'requested_version': adapter.requested_cli_version,
              'actual_version': None, 'verified': False, 'argv': probe.argv,
              'status': 'unavailable', 'exit_code': None}
    failure = None
    try:
        status, code = environment.execute(probe, version_env, 30, stdout, stderr)
        record.update(status=status, exit_code=code)
        if status != 'succeeded' or code != 0:
            failure = 'version command did not finish successfully'
        else:
            record['actual_version'] = adapter.parse_cli_version(stdout.read_bytes())
            if record['actual_version'] is None:
                failure = 'unrecognized version output'
            elif record['actual_version'] != record['requested_version']:
                failure = 'installed CLI does not match the requested version'
            else:
                record['verified'] = True
    except (OSError, RuntimeError, ValueError) as exc:
        failure = 'version command could not be verified (' + type(exc).__name__ + ')'
    redactions = redact_logs(logs, secrets, (stdout.name, stderr.name))
    if redactions:
        record['log_redactions'] = redactions
    for stream, path in (('stdout', stdout), ('stderr', stderr)):
        record[stream + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if failure:
        record['error'] = failure
    (result / 'harness_version.json').write_text(json.dumps(record, indent=2) + '\n')
    if failure:
        message = (f"{adapter.name} CLI version verification failed: {failure}; "
                   f"requested {record['requested_version']}, actual {record['actual_version']}")
        if failure not in ('unrecognized version output', 'installed CLI does not match the requested version'):
            raise ValueError(message)
        enforce(message)        # development mode: recorded as unverified, the run continues
    return record


def _resolve_endpoint(args, adapter, oj):
    """Resolve and validate model overrides before preparing a run."""
    endpoint = resolve(adapter,args.model,args.base_url,args.allow_private_model_endpoint,oj)
    if args.claude_model:
        if args.harness != 'claude' or endpoint is None:
            raise ValueError('--claude-model requires the Claude harness')
        endpoint['model'] = args.claude_model
        endpoint['model_override_source'] = '--claude-model'
    if getattr(args,'effort',None):
        if endpoint is None:
            raise ValueError('--effort requires a harness with a model')
        endpoint['parameters'] = {**(endpoint.get('parameters') or {}),'effort':args.effort}
        endpoint['effort_source'] = '--effort'
    # Reject unsupported options before building views, copying indexes or preparing images.
    adapter.options(endpoint)
    if adapter.name == 'claude' and getattr(args, 'claude_effort', None):
        adapter.check_effort(endpoint, args.claude_effort)
    if endpoint and not args.dry_run and not credential(endpoint):
        raise ValueError('missing model credential environment variable: '+endpoint['key_env'])
    return endpoint


def require_paper_index(papers, endpoint, args):
    """Refuse a model session without the offline paper index its task statement offers: such a run would differ from
    the others without anyone noticing. --allow-no-papers lets a development run go on with a warning and returns True
    (run_config records it, agent_run.json has paper_index null); ABENCH_STRICT=1 refuses it as well. Offline adapters
    (no model endpoint), smoke runs and dry runs are not affected."""
    if papers is not None or endpoint is None or args.smoke or args.dry_run:
        return False
    from agents.workspace import DEFAULT_PAPER_INDEX
    message = ('no paper index: the agent would have no offline paper search, which its task statement offers; '
               f'install it as {DEFAULT_PAPER_INDEX} or pass --papers-index or ABENCH_PAPERS_INDEX '
               '(abench doctor checks it)')
    if not getattr(args, 'allow_no_papers', False):
        raise ValueError(message + ', or --allow-no-papers for a development run without it')
    if strict():
        raise ValueError(message + '; --allow-no-papers is refused under ABENCH_STRICT=1')
    warn('starting a model session without a paper index (--allow-no-papers): the agent has no offline paper search')
    return True


def _select_gpus(args, oj, shared_gpu):
    """Validate the requested allocation and retain its hardware evidence."""
    from jobs import gpu_inventory, available_for_case
    ids = str(args.gpus or '').split(',') if args.gpus else []
    # A failed nvidia-smi query raises GpuQueryError (jobs retry it as an infrastructure failure); none installed is [].
    inventory = {g['index']:g for g in gpu_inventory(check=True)}
    resources = oj['resources']
    if len(ids) != int(resources['gpus']) or len(set(ids)) != len(ids) or any(i not in inventory for i in ids):
        raise ValueError('supply distinct --gpus matching the case resource count')
    if any(not available_for_case({'resources':resources},inventory[i],shared_gpu) for i in ids):
        raise ValueError('selected GPU lacks sufficient free low-load resources; sharing requires --allow-shared-gpu')
    selected_gpus = [inventory[i] for i in ids]
    # The GPU model does not affect scoring; it is recorded and reported with the result.
    gpu_class_matches = all(g['class'] == resources['gpu_class'] for g in selected_gpus)
    hardware_matches = not shared_gpu
    if resources['budget_tier'] == 'pro':
        hardware_matches = hardware_matches and len(inventory) == 4
    if not gpu_class_matches and not args.allow_nonreference_gpu and strict():
        raise ValueError('non-reference GPU requires --allow-nonreference-gpu (scored; the GPU model is reported)')
    return selected_gpus, hardware_matches, gpu_class_matches


def _close_environment(environment, result):
    """Keep cleanup evidence without masking an error already in flight."""
    pending_error = sys.exc_info()[0] is not None
    try:
        environment.close()
    except Exception:
        if not pending_error:
            raise
    finally:
        # Setup can fail before agent_run.json exists. Keep the cleanup outcome independently, and
        # never let writing this diagnostic replace the original authentication/transport failure.
        state = getattr(environment,'record',None)
        if isinstance(state,dict) and state.get('cleanup') is not None and result.is_dir():
            try:
                (result/'cleanup.json').write_text(json.dumps(state['cleanup'],indent=2)+'\n')
            except (OSError,TypeError,ValueError):
                pass


def name_collection_rejection(evaluation, record):
    """A submission refused at collection is judged as the empty one it left; its format errors start with why."""
    rejected = (record.get('submission') or {}).get('rejected_at_collection')
    if rejected and evaluation.get('verdict') == 'submission_invalid':
        evaluation['errors'] = [f"submission rejected at collection ({rejected.get('rule')}): {rejected.get('error')}",
                                *(evaluation.get('errors') or [])]
    return evaluation


def _judge_attempt(result, args, mode, attempt, by):
    """Open this run's judge log entry (judge_log.JudgeAttempt) and name it on attempt.json's judge phase. Neither
    stops judging when it cannot be written (a warning instead), as an error after this point would leave the run
    without an evaluation."""
    from judge_log import start_attempt
    log = start_attempt(result, by=by, backend=args.backend, gpus=args.gpus, run_mode=mode, case=args.case,
                        run_id=args.run_id)
    if log.id:
        try:
            attempt.note_phase(judge_attempt=log.id)
        except Exception as failure:
            print(f'warning: attempt.json: judge attempt {log.id} not named on the judge phase: '
                  f'{type(failure).__name__}: {failure}', file=sys.stderr)
    return log


def _finalize_run(result, context, collected, sandbox, key, attempt, *, judge=True, secrets=(), by='runner'):
    """by: who judges, for the judge log ('runner', or 'recover' for abench recover)."""
    import sandbox_runner as s
    import oj_eval
    import egress_proxy
    from catalog import check_run_lock
    from types import SimpleNamespace
    args = SimpleNamespace(**context['args'])
    adapter = get_agent(args.harness)
    oj, endpoint, net, attestation = (context[name] for name in ('oj','endpoint','net','attestation'))
    view, cutoff, papers, run_config, catalog = (context[name] for name in ('view','cutoff','papers','run_config','catalog'))
    restrictions, recorded_argv, passed, cli_version = (context[name] for name in ('restrictions','recorded_argv','passed','cli_version'))
    budget, gpu, status, code, wall, started, mode = (context[name] for name in ('budget','gpu','status','code','wall','started','mode'))
    logs = result / 'logs'
    attempt.phase('finalize')
    from agents.native_logs import collect_native_logs
    try:
        secret = credential(endpoint)
    except ValueError:
        secret = ''  # collection recovery still works without the original subscription cache
    matches = not endpoint or hashlib.sha256(secret.encode()).hexdigest() == context['credential_sha256']
    if (result/'agent_run.json').exists():
        raise ValueError('agent run record already exists and is immutable')
    # The runner redacted the logs as they were written; this pass covers a run saved for recovery by an older runner
    # (and anything left), before any hash or summary below. Only the counts are recorded, never the values.
    redactions = dict(context.get('log_redactions') or {})
    try:
        known = credential_secrets(endpoint)
    except ValueError:
        known = []
    found = redact_logs(logs, known + list(secrets) + _recovery_credentials(SimpleNamespace(pass_env=passed), None))
    for name, count in found.items():
        redactions[name] = redactions.get(name, 0) + count
    if found:
        from agents.recovery import pending_path, redacted
        if pending_path(result).is_file():
            redacted(result, redactions)       # a later recovery checks the logs against these hashes
    if matches:
        native_logs = collect_native_logs(collected.get('native'), result/'native_logs',
                                          credential_secrets(endpoint) + list(secrets), private=adapter.private_files)
    else:
        native_logs = {'files': [], 'withheld': [{'path': '*', 'reason': 'recovery needs the original credential to inspect native logs'}], 'bytes': 0}
    if collected.get('egress_log') and collected['egress_log'].is_file():
        shutil.copyfile(collected['egress_log'],result/'egress_log.jsonl')
        net['summary'] = egress_proxy.summarize_log(result/'egress_log.jsonl')
        sandbox.setdefault('sidecar',{})['log_sha256'] = net['summary']['log_sha256']
    if (result/'submission').exists():
        shutil.rmtree(result/'submission')  # only an uncommitted prior finalization; agent_run.json is absent
    kept,dropped = s.collect_submission(collected['submission'],result/'submission',oj)
    retrieval = s.collect_retrieval_log(collected['retrieval_log'],result/'retrieval_log.jsonl')
    cpu = context["host_cpu_seconds"]
    if args.backend == 'host' and 'host_cpu_baseline' in context:
        current = os.times()
        cpu = current.children_user + current.children_system - context['host_cpu_baseline']
    if args.backend == 'docker':
        # Host-side children are only the docker CLI; without the container cgroup, CPU use is unknown.
        usage, baseline = sandbox.get('cpu_usage_usec'), sandbox.get('cpu_baseline_usec')
        cpu = max(0,usage-baseline)/1e6 if usage is not None and baseline is not None else None
    out,err = (logs/'agent_stdout.log').read_bytes(),(logs/'agent_stderr.log').read_bytes()
    # A summary is derived evidence (the raw logs stay authoritative): failing to build it never costs the record.
    summary_errors = {}
    try:
        trajectory = adapter.summarize(out,err)
    except Exception as exc:
        trajectory = None
        summary_errors['trajectory'] = {'exception_type':type(exc).__name__,'message':str(exc)[:500]}
    try:
        native = adapter.native_summary(result/'native_logs')
    except Exception as exc:
        native = None
        summary_errors['native'] = {'exception_type':type(exc).__name__,'message':str(exc)[:500]}
    if trajectory is not None and native:
        # The harness's own session logs are complete where its stdout was truncated, and name the models.
        trajectory['native'] = native
        if not trajectory.get('actual_models'):
            trajectory['actual_models'] = native['actual_models']
    provider_tools = provider_tool_use(trajectory, native, sandbox)
    terminal = (trajectory or {}).get('result') or {}
    if terminal.get('is_error') or str(terminal.get('subtype','')).startswith('error'):
        status = 'failed' if status == 'succeeded' else status
    from agents.errors import run_error_type
    error_type = run_error_type(status,trajectory)
    if endpoint and trajectory:
        endpoint['actual_models'] = trajectory.get('actual_models',[])
    record = {'schema_version':'2.0','case_id':args.case,'run_id':args.run_id,'run_mode':mode,
        'provenance':'smoke_real' if args.smoke else 'benchmark_real','runner_version':'sandbox-runner-v3-docker',
        'harness':args.harness,'isolation':'container' if args.backend == 'docker' else 'host_soft',
        'harness_cli_version':cli_version,
        'wrapper_attestation':{'kind':'container' if args.backend == 'docker' else 'host_soft','scoreable':bool(sandbox.get('verified') and attestation.get('locked')), 'accepted':bool(sandbox.get('verified')),'reason':'Docker policy attestation replaces wrapper policy','policy_version':'abench.container_policy/v1','launcher':'docker' if args.backend == 'docker' else None,'policy':None,'wrapper_id':'docker' if args.backend == 'docker' else 'host_soft'},
        'status':status,'error_type':error_type,'provider_error':(trajectory or {}).get('provider_error'),'exit_code':code,'agent_wall_seconds':round(wall,3),'agent_child_cpu_seconds':None if cpu is None else round(cpu,3),
        'started_at':started,'finished_at':s.now(),'network':net,'cleanup':sandbox.get('cleanup'),
        'host':context['host'],'agent_view':view,
        'prompt_sha256':context['prompt_sha256'],'passed_env_names':passed,'agent_env_names':context['agent_env_names'],
        'argv':recorded_argv,'launch_files':context['launch_files'],'harness_restrictions':restrictions,
        'harness_capabilities':context['harness_capabilities'] if 'harness_capabilities' in context else adapter.capabilities(),'native_logs':native_logs,'submission':{'kept':kept,'dropped_self_reported_or_disallowed':dropped,
          'tree_sha256':oj_eval.tree_hash(result/'submission')},'knowledge_cutoff':cutoff,'paper_index':papers,
        'retrieval_log':retrieval,'stdout_sha256':s.sha256_bytes(out),'stderr_sha256':s.sha256_bytes(err),
        'trajectory':trajectory,'gpu_use':gpu,'budget':s.budget_check(budget,gpu,cpu),
        'sandbox':sandbox,'model_endpoint':endpoint,'run_config':run_config,'catalog':catalog,'evaluation_deferred':bool(args.defer_evaluation)}
    # Credential values replaced in the logs, per file, e.g. {'agent_stdout.log': 2}; {} when none was found.
    record['log_redactions'] = redactions
    if sandbox.get('submission_rejected'):
        # Collected as empty: the archive of the agent's submission was refused (DockerAgentEnvironment.collect).
        record['submission']['rejected_at_collection'] = sandbox['submission_rejected']
    if sandbox.get('retrieval_log_rejected'):
        # Collected as an empty retrieval log: the archive of /abench/workspace/.abench was refused.
        record['retrieval_log']['rejected_at_collection'] = sandbox['retrieval_log_rejected']
    if summary_errors:
        record['summary_errors'] = summary_errors
    if provider_tools is not None:
        # Provider-side tool steps that ran: disabled ones that ran anyway make the run unscorable
        # (apply_agent_attestation); in a run that allowed them they are only recorded.
        record['provider_tool_use'] = provider_tools
    (result/'submission.sha256').write_text(''.join(f'{s.sha256_file(result/"submission"/k)}  submission/{k}\n' for k in kept))
    from agents.lifecycle import atomic_json
    if (result/'agent_run.json').exists():
        raise ValueError('agent run record already exists and is immutable')
    atomic_json(result/'agent_run.json', record)
    attempt.phase('judge')
    judging_now = not args.defer_evaluation and judge
    from contextlib import nullcontext
    # judge_log.jsonl records this judge attempt whatever its outcome; attempt.json's judge phase names it.
    with (_judge_attempt(result, args, mode, attempt, by) if judging_now else nullcontext()) as log:
        if not judging_now:
            evaluation = {'verdict':'not_evaluated','scorable':False,'note':'--defer-evaluation'}
        else:
            drift = []
            # The judge containers carry the run's owner label; attempt.json records the judging until it ends, so
            # that agents.recovery.reap_orphan can remove them if this process dies while judging.
            owner = sandbox.get('run_label') if args.backend == 'docker' else None
            judging = None
            try:
                contract = check_run_lock(record, drift=drift)
                if owner:
                    from agents.recovery import judging_started
                    judging = dict(judging_started(owner), judge_attempt=log.id)
                    attempt.note(judging=judging)
                evaluation = oj_eval.evaluate(args.case,result/'submission',key,mode,backend=args.backend,gpus=args.gpus,
                                              run_id=args.run_id, oj=contract, owner=owner, outputs=log.outputs)
            except (SystemExit,RuntimeError,ValueError,OSError,subprocess.SubprocessError) as exc:
                from agents.errors import judge_failure
                log.caught(exc)
                # failure.retryable: the infrastructure failed, so jobs judge this submission again (abench judge)
                evaluation = {'schema_version':'2.0','case_id':args.case,'verdict':'judge_error','metrics':None,'scorable':False,
                              'error':str(exc),'failure':judge_failure(exc)}
            finally:
                if judging:
                    attempt.note(judging=dict(judging, finished_at=time.time()))
            if drift:
                evaluation['contract_drift'] = drift
            name_collection_rejection(evaluation, record)
        from agents.scoring import apply_agent_attestation
        apply_agent_attestation(evaluation,record,run=result)
        evaluation['agent_run_sha256'] = s.sha256_file(result/'agent_run.json')
        if judging_now:
            log.link(evaluation)                                  # judge_attempt, and judge_outputs if a stage ran
            atomic_json(result/'evaluation.json', evaluation)     # jobs read it as soon as it exists
            log.recorded(result/'evaluation.json', evaluation)
        elif not judge and not args.defer_evaluation:
            attempt.phase('awaiting_judge')
    print(json.dumps({'run_id':args.run_id,'result_dir':str(result),'agent_status':status,'verdict':evaluation.get('verdict')},indent=2))
    return 0 if status == 'succeeded' and evaluation.get('verdict') in ('evaluated','judge_pending','smoke_unscored','not_evaluated') else 1


def provider_tool_use(trajectory, native, sandbox):
    """Steps of disabled provider-side tools that were not denied, from the harness's stdout and its own transcripts
    (subagents appear only there), with what was examined; None for a harness whose summaries do not report them."""
    sources = [x.get('provider_tools') for x in (trajectory or {}, native or {})]
    if not any(isinstance(x, dict) for x in sources):
        return None
    completed, seen = [], set()
    for source in sources:
        for call in (source or {}).get('completed') or []:
            key = (call.get('conversation_id'), call.get('step_index'), call.get('tool'))
            if call.get('step_index') is None or key not in seen:   # the main conversation is in both
                seen.add(key)
                completed.append(call)
    # Subagents stdout names whose transcript was not collected (e.g. dropped at collection): not examined.
    unexamined = sorted(set((trajectory or {}).get('subagents') or []) - set((native or {}).get('conversation_ids') or []))
    return {'completed': completed, 'tools': sorted({str(c.get('tool')) for c in completed}),
            'denied': sum(int((x or {}).get('denied') or 0) for x in sources),
            'examined': {'stdout': trajectory is not None, 'transcripts': len((native or {}).get('files') or []),
                         'subagents_without_transcript': unexamined,
                         'native_log_transfers': (sandbox or {}).get('native_log_transfers')}}


def recover(result, *, hidden_key_file=None, gpus=None, collect_only=False):
    """Finish collection/finalization of this exact execution; no agent command or metering is invoked.
    Judging leases its GPUs (gpus, else the run's own allocation) as `abench judge` does."""
    from contextlib import ExitStack
    from agents import recovery
    from agents.lifecycle import Attempt, atomic_json
    from catalog import check_run_lock
    from jobs import gpu_lease
    from runtime.cleanup import sigterm_interrupts
    import sandbox_runner as s
    result = Path(result).expanduser().resolve()
    with recovery.run_lock(result), sigterm_interrupts(), ExitStack() as leases:
        if not recovery.pending_path(result).is_file():
            # No stopped collection: the runner may have died mid-session (SIGKILL, OOM kill, reboot) with its agent
            # still running. Holding the run lock shows it is gone from this host; its containers are removed.
            reaped = recovery.reap_orphan(result, by='recover', locked=True)
            raise ValueError(f'no stopped collection to recover in {result}' + (
                ': its judge died while judging; the judge containers it left running were stopped and removed '
                '(attempt.json "reaped"); judge it again with abench judge' if reaped and reaped.get('stage') == 'judge'
                else ': its runner died mid-session; the containers it left running were stopped and removed (attempt.json '
                '"reaped"), and jobs resume restarts such an attempt under a new run id' if reaped else ''))
        context, environment, retained = recovery.restore(result)
        check_run_lock({'case_id': context['args']['case'], 'run_config': context['run_config']})
        judging = not collect_only and not context['args']['defer_evaluation']
        leases.enter_context(gpu_lease(gpus if gpus is not None else context['args']['gpus'] if judging else None))
        attempt = Attempt(result, context['args']['case'], context['args']['run_id'], resume=True)
        original_error = None
        try:
            attempt.phase('collection')
            artifacts = recovery.collected_paths(result)
            if artifacts is None:
                artifacts = environment.collect(native=get_agent(context['args']['harness']).session_logs)
                recovery.collected(result, environment, artifacts)
            environment.close()
            recovery.cleanup_state(result, environment)
            atomic_json(result / 'cleanup.json', environment.record.get('cleanup') or {})
            if (result/'agent_run.json').exists():
                # The previous process committed its immutable result just before it was interrupted.
                recovery.finish(result, retained)
                if not (result/'evaluation.json').exists() and not context['args']['defer_evaluation'] and not collect_only:
                    from abench import judge_run
                    options = ['--run', str(result)]
                    if hidden_key_file:
                        options += ['--hidden-key-file', str(hidden_key_file)]
                    if gpus:
                        options += ['--gpus', gpus]
                    return judge_run(options, locked=True, by='abench recover')   # this recovery holds the run lock
                return 0
            key = None
            if not collect_only and not context['args']['defer_evaluation'] and context['mode'] == 'benchmark':
                key = s.validate_hidden_key(str(hidden_key_file or Path.home() / '.abench/hidden.key'))
            if gpus is not None:
                context['args']['gpus'] = gpus     # judging allocation only; original agent run_config stays fixed
            return _finalize_run(result, context, artifacts, environment.record, key, attempt, judge=not collect_only,
                                 by='recover')
        except BaseException as error:
            original_error = error
            raise
        finally:
            keep = not (result/'agent_run.json').is_file()
            with shielded():
                if not keep:
                    environment.close()
                    recovery.finish(result, retained)
                attempt.finish(error=original_error, pending=keep, cleanup=environment.record.get('cleanup'))


def _recovery_credentials(args, endpoint):
    """Pass-env configuration values must not rewrite the saved run mode or status."""
    from redact_records import _sensitive
    names = {name for name in args.pass_env if _sensitive(name)}
    if endpoint:
        names.add(endpoint['key_env'])
    return [value for name in names if len(value := os.environ.get(name, '')) >= 8] + credential_secrets(endpoint)


def _log_secrets(args, endpoint, refreshed=None):
    """Values redacted from every collected log: the endpoint credential and the sensitive --pass-env values
    (_recovery_credentials), and the tokens of a subscription cache refreshed during the run."""
    rotated = credential_secrets({**endpoint, 'refreshed': refreshed}) if endpoint and refreshed else []
    return _recovery_credentials(args, endpoint) + rotated


def _judge_seconds(case, oj):
    """The judge's own time limits for this case (jobs.evaluation_hours), recorded in attempt.json: how long after the
    session the runner may still be judging (lifecycle.stale_after). None when the pipeline does not declare them."""
    from jobs import evaluation_hours
    try:
        return round(evaluation_hours({'id': case, 'oj': oj}) * 3600)
    except (ValueError, OSError, KeyError, SyntaxError):
        return None


def run(args):
    """A run given --gpus leases them as the scheduler does (jobs.gpu_lease) before anything is created, and holds the
    leases until it ends, judging included; a child of the scheduler or of a flock wrapper is covered by
    ABENCH_GPU_LEASE."""
    from jobs import gpu_lease
    with gpu_lease(None if getattr(args, 'dry_run', False) else getattr(args, 'gpus', None)):
        return _run(args)


def _run(args):
    import sandbox_runner as s
    import egress_proxy
    from catalog import case_lock, effective_oj, snapshot, suite_cases
    from images import resolve_image, image_attestation
    oj = effective_oj(args.case, s.ROOT)        # oj.yaml with the case's frozen data lock overlaid
    limit = float(oj['resources']['wall_clock_limit_h'])*3600
    args.timeout_seconds = args.timeout_seconds if args.timeout_seconds is not None else limit
    if not 0 < args.timeout_seconds <= limit:
        raise ValueError('timeout must be positive and within the declared session wall-clock limit')
    # Only this case's frozen identity is checked: a change to another case does not block this run.
    selected,args.suite = suite_cases(args.suite,only={args.case})
    locked_case = case_lock(args.case)
    args.device = args.device or (oj.get('judge') or {}).get('device','cpu')
    args.run_id = args.run_id or time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',args.run_id):
        raise ValueError('invalid run-id')
    if args.backend == 'host' and not args.smoke:
        raise ValueError('host backend requires --smoke')
    adapter = get_agent(args.harness)
    args.network = args.network or ('egress' if adapter.needs_network else 'none')
    if args.backend == 'host' and args.network == 'none':
        # Host smoke cannot enforce a network namespace.
        args.network = 'open'
    endpoint = _resolve_endpoint(args, adapter, oj)
    # Before the run directory, the view or any copy of the index exists.
    papers = s.paper_index_info(args.papers_index)
    papers_waived = require_paper_index(papers, endpoint, args)
    selected_gpus = []
    hardware_matches = int(oj.get('resources',{}).get('gpus',0)) == 0
    gpu_class_matches = True
    shared_gpu = bool(getattr(args,'allow_shared_gpu',False))
    if shared_gpu and oj['resources']['budget_tier'] == 'pro':
        raise ValueError('Pro runs require exclusive hardware')
    pol = egress_proxy.policy_for_case(oj,args.harness,endpoint) if args.network == 'egress' else None
    if args.backend == 'docker' and int(oj.get('resources',{}).get('gpus',0)) and os.environ.get('ABENCH_CALIBRATION_CPU') != '1':
        selected_gpus, hardware_matches, gpu_class_matches = _select_gpus(args, oj, shared_gpu)
    key = s.validate_hidden_key(args.hidden_key_file) if args.hidden_key_file else None
    mode = 'smoke' if args.smoke else 'benchmark'
    judge_kind = (oj.get('judge') or {}).get('kind')
    if mode == 'benchmark' and judge_kind not in (None,'pending') and key is None and not args.defer_evaluation:
        raise ValueError('benchmark requires --hidden-key-file or --defer-evaluation')
    # Read once, here: the adapters, the record and the scoring follow args.provider_tools from now on.
    from agents.base import provider_tools_allowed
    args.provider_tools = 'on' if adapter.disabled_tools and provider_tools_allowed() else 'off'
    # <configuration>+custom when --base-url or --claude-model changed its endpoint, then +provider-tools when the run
    # turns provider-side tools on (jobs.run_path labels it alike)
    model = label(endpoint['name'], args.base_url, args.claude_model,
                  provider_tools=args.provider_tools == 'on') if endpoint else None
    result = run_dir(args.result_root or s.ROOT / 'runs', args.harness, model, args.case, args.run_id)
    if result.exists() and any(result.iterdir()):
        raise ValueError('run record already exists and is immutable: '+str(result))
    from contextlib import nullcontext
    from agents.recovery import run_lock
    with auth_lock(endpoint, not args.dry_run), (nullcontext() if args.dry_run else run_lock(result)):
        original_auth = credential(endpoint) if not args.dry_run else ''
        refreshed_auth = None
        if not args.dry_run and any(path.name != '.operator.lock' for path in result.iterdir()):
            raise ValueError('run record already exists and is immutable: ' + str(result))
        from agents.lifecycle import Attempt
        attempt = Attempt(result, args.case, args.run_id, timeout_seconds=args.timeout_seconds,
                          judge_seconds=_judge_seconds(args.case, oj)) if not args.dry_run else None
        pending = None
        original_error = None
        tmp = Path(tempfile.mkdtemp(prefix='abench-agent-'))
        paths = {'root':tmp,'view':tmp/'view','workspace':tmp/'workspace','control':tmp/'control'}
        for k,rel in {'home':'.home','tmp':'.tmp','model':'model_store','checkpoint':'checkpoint','submission':'submission',
                      'retrieval_log':'.abench/retrieval_log.jsonl'}.items():
            paths[k] = paths['workspace']/rel
        for k in ('workspace','home','tmp','model','checkpoint','submission','control'):
            paths[k].mkdir(parents=True,exist_ok=True)
        paths['retrieval_log'].parent.mkdir(parents=True,exist_ok=True)
        environment = None
        old_signals = {}
        try:
            # From the start of the attempt, SIGINT, SIGTERM and a hangup (SIGHUP, unless nohup ignores it) run the
            # cleanup below instead of ending the runner with its containers left running.
            def interrupted(sig, frame):
                raise KeyboardInterrupt(f'signal {sig}')
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                if sig != signal.SIGHUP or signal.getsignal(sig) != signal.SIG_IGN:
                    old_signals[sig] = signal.signal(sig,interrupted)
            view = s.build_agent_view(args.case,oj,paths['view'],copy_data=args.backend != 'docker')
            paths['public_sources'] = view.get('public_sources',[])
            if papers:
                exclude = (oj.get('agent_visible') or {}).get('paper_exclude') or []
                if args.backend == 'docker':
                    # The host's copy for this index and exclude list, built once: Docker mounts a read-only volume
                    # made from it (as for frozen models), so the agent never reaches the shared file.
                    paths['papers'], papers['staging'] = s.cached_paper_index(papers, exclude)
                else:
                    paths['papers'] = tmp/'papers'; paths['papers'].mkdir()
                    s.stage_paper_index(papers['path'],exclude,paths['papers']/'current.sqlite')
            mdir = args.models_dir or (oj.get('data') or {}).get('models_dir')
            if mdir:
                p = Path(mdir).expanduser()
                paths['models'] = p if p.is_absolute() else s.ROOT/p
                if not paths['models'].is_dir():
                    raise ValueError('frozen model directory missing: '+str(paths['models']))
            control = paths['control']
            for src,name in ((s.TOOLS/'egress_proxy.py','egress_proxy.py'),(s.TOOLS/'runtime/forwarder.py','forwarder.py'),
                             (s.TOOLS/'agents/oracle.py','oracle.py'),(s.ROOT/'sandbox/mock_agent.sh','mock_agent.sh'),
                             (s.TOOLS/'agents/secret_config.py','secret_config.py')):
                shutil.copyfile(src,control/name)
            if subscription(endpoint):
                # only where the subscription's CLI needs it (codex_auth.py, agy_auth.py)
                helper = subscription(endpoint)['helper']
                shutil.copyfile(s.TOOLS/'agents'/helper, control/helper)
            if pol:
                (control/'policy.json').write_text(json.dumps(pol))
            if args.harness == 'oracle':
                shutil.copytree(s.ROOT/'cases'/args.case/'example_submission',control/'example_submission',
                                ignore=shutil.ignore_patterns('__pycache__','checkpoint'))
                cal = yaml.safe_load((s.ROOT/'sandbox/calibration/cases.yaml').read_text()) or {}
                (control/'oracle.json').write_text(json.dumps({'mode':oj.get('mode'),'calibration':cal.get(args.case)}))
            image = args.image
            attestation = {'locked':False}
            if args.backend == 'docker':
                # Local images can exercise the pipeline, but never establish published-image attestation.
                # Every agent runs in the case's profile image (the task environment); a harness CLI is its bundle.
                image = image or resolve_image(oj['environment'],allow_unlocked=True)
                attestation = image_attestation(image,oj['environment'])
                sidecar_image = resolve_image('egress',allow_unlocked=True) if pol else None
                environment = DockerAgentEnvironment(args,paths,oj,image,sidecar_image,pol,
                                                     harness=args.harness if adapter.protocols else None)
            else:
                environment = HostSoftEnvironment(args,paths,policy=pol)
            runpaths = environment.paths
            env, passed = s.agent_env(args,runpaths)
            env['PATH'] = environment.default_path() if args.backend == 'docker' else os.environ.get('PATH','')
            env['ABENCH_RETRIEVAL_LOG'] = str(runpaths['retrieval_log'])
            if papers:
                env['ABENCH_PAPERS_INDEX'] = '/abench/papers/current.sqlite' if args.backend == 'docker' else str(paths['papers']/'current.sqlite')
            if mdir:
                env['ABENCH_MODELS_DIR'] = '/abench/models' if args.backend == 'docker' else str(paths['models'])
            cutoff = oj.get('knowledge_cutoff')
            if cutoff:
                env['ABENCH_CUTOFF'] = str(cutoff)
            budget = oj.get('agent_budget') or {}
            if budget.get('gpu_hours') is not None:
                env['ABENCH_DEV_BUDGET_GPU_HOURS'] = str(budget['gpu_hours'])
            if endpoint:
                # The alias exists only in subprocess environment, never in argv/record.
                env[endpoint['key_env']] = original_auth
                for name in adapter.credential_env(endpoint):
                    env[name] = env[endpoint['key_env']]
            if pol:
                env.update({k:'http://127.0.0.1:3128' for k in ('HTTP_PROXY','HTTPS_PROXY','http_proxy','https_proxy')})
                env.update(NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
                env.update(adapter.proxy_env('http://127.0.0.1:3128'))
            # Build prompt using host-readable view, then substitute only runner-owned paths.
            prompt = s.agent_prompt(paths,args.network)
            if args.backend == 'docker':
                for name in ('submission','checkpoint','workspace','view'):
                    prompt = prompt.replace(str(paths[name]),str(runpaths[name]))
            if args.smoke:
                prompt += '\nThis is an unscored smoke run: prioritize a complete baseline submission, self-check, report and references within the deadline before further experiments.\n'
            launch = adapter.launch(args,runpaths,prompt,endpoint)
            if args.backend == 'host':
                launch.argv[:] = [str(control/x.removeprefix('/abench/control/')) if x.startswith('/abench/control/') else x for x in launch.argv]
            # A harness that takes the prompt as an argument (zcode) records its hash, not the text, among the argv.
            recorded_argv = ['<prompt sha256:'+s.sha256_bytes(prompt.encode())+'>' if x == prompt else x for x in launch.argv]
            catalog = snapshot(selected[0])
            run_config = {'case':args.case,'harness':args.harness,'harness_version':adapter.version,
                          'requested_cli_version':adapter.requested_cli_version,'actual_cli_version':None,
                          'model':model,
                          'harness_options':{'effort':args.claude_effort or ((endpoint or {}).get('parameters') or {}).get('effort'),
                                             'max_budget_usd':args.claude_max_budget_usd},
                          'attempt':args.attempt,'image_digest':image,'suite':args.suite,
                          'gpus':args.gpus,'allow_shared_gpu':shared_gpu,'lock_policy':policy_name()}
            if selected[0].get('suite_drift'):
                run_config['suite_drift'] = selected[0]['suite_drift']
            if papers_waived:
                run_config['paper_index_waived'] = True     # --allow-no-papers: started without the paper search
            # What this run is judged with (checked again before judging) and what ran the agent.
            run_config['run_lock'] = {'schema':'abench.run_lock/v1','case':locked_case,
                                      'agent':{'harness':args.harness,'harness_version':adapter.version,
                                               'requested_cli_version':adapter.requested_cli_version,'image':image,
                                               'model':endpoint['name'] if endpoint else None,
                                               'base_url':endpoint.get('base_url') if endpoint else None}}
            if args.harness == 'oracle':
                from prepare.calibration_evidence import reference_source_hash
                run_config['run_lock']['reference_source_sha256'] = reference_source_hash(control/'example_submission')
            restrictions = {'disabled_provider_tools':list(adapter.blocked_tools(args))}
            if args.provider_tools == 'on':
                # ABENCH_ALLOW_PROVIDER_TOOLS=1: these ran unrestricted; their use is recorded and does not unscore the run
                restrictions['provider_tools'] = 'allowed'
                restrictions['allowed_provider_tools'] = list(adapter.disabled_tools)
                run_config['run_lock']['agent']['provider_tools'] = 'allowed'
            plan = {'case_id':args.case,'run_id':args.run_id,'run_mode':mode,'argv':recorded_argv,'launch_files':sorted(launch.files),
                    'harness_restrictions':restrictions,
                    'agent_view':view,'model_endpoint':endpoint,'run_config':run_config,'catalog':catalog}
            if args.dry_run:
                print(json.dumps(plan,indent=2)); return 0
            result.mkdir(parents=True, exist_ok=True)
            (result/'run_lock.json').write_text(json.dumps(run_config['run_lock'],ensure_ascii=False,indent=2))
            logs = result/'logs'; logs.mkdir(exist_ok=True)
            attempt.phase('environment_setup')
            if args.backend == 'docker':
                # attempt.json names the daemon, owner label, agent and sidecar as each comes to exist (reap_orphan).
                environment.on_identity = lambda identity: attempt.note(containers=identity)
            sandbox = environment.start()
            sandbox['hardware_matches'] = hardware_matches
            sandbox['gpu_class_matches'] = gpu_class_matches
            sandbox['shared_gpu_validation'] = shared_gpu
            sandbox['gpu_inventory'] = selected_gpus
            sandbox['image_attestation'] = attestation
            # Recorded for the operator only; the agent's prompt and environment stay as on main.
            allocation = resource_limits(oj, sandbox, args.timeout_seconds)
            run_config['resource_limits'] = allocation
            (result/'resource_limits.json').write_text(json.dumps(allocation,ensure_ascii=False,indent=2) + '\n')
            net = {'mode':args.network,'policy':pol}
            if pol:
                net.update(policy_version=pol['policy_version'],policy_sha256=pol['policy_sha256'],
                           case_deny=pol['case_deny'],proxy_port=3128,upstream=bool(os.environ.get('ABENCH_EGRESS_UPSTREAM')),
                           firewall={'enforced':bool(sandbox.get('verified')),'method':'container network and Unix socket policy'})
            # Harness configuration files (never secrets) go into the agent's HOME before anything runs.
            environment.write_files(launch.files)
            attempt.phase('harness_identity')
            # Credentials are redacted from every log as soon as it is written, before anything is derived from it.
            redactions = {}
            cli_version = verify_harness_version(adapter,args,environment,env,result,secrets=_log_secrets(args,endpoint))
            if cli_version:
                sandbox['harness_cli_version'] = cli_version
                run_config['actual_cli_version'] = cli_version['actual_version']
                redactions.update(cli_version.get('log_redactions') or {})
            attempt.phase('authentication')
            # Authentication is outside development time and budget.
            if endpoint:
                check = adapter.preflight(endpoint)
                if check:
                    if args.backend == 'host':
                        check.argv[:] = [str(control/x.removeprefix('/abench/control/')) if x.startswith('/abench/control/') else x for x in check.argv]
                    status,code = environment.execute(check,{**env, **launch.env},adapter.preflight_timeout,
                                                      logs/'preflight_stdout.log',logs/'preflight_stderr.log')
                    refreshed_auth = capture_auth(environment, {**env, **launch.env}, endpoint, tmp)
                    redactions.update(redact_logs(logs, _log_secrets(args, endpoint, refreshed_auth),
                                                  ('preflight_stdout.log', 'preflight_stderr.log')))
                    preflight_ok = status == 'succeeded' and code == 0
                    # A subscription preflight runs the CLI itself, which can exit 0 after reporting a failure.
                    cli_check = adapter.summarize if subscription(endpoint) else None
                    if cli_check:
                        trace = cli_check((logs/'preflight_stdout.log').read_bytes(), (logs/'preflight_stderr.log').read_bytes())
                        preflight_ok = preflight_ok and bool(trace) and not trace['result']['is_error']
                    if not preflight_ok:
                        from agents.preflight import preflight_failure
                        failure = preflight_failure((logs/'preflight_stdout.log').read_bytes(),
                                                    (logs/'preflight_stderr.log').read_bytes(), cli_check)
                        # Jobs read this to retry transient provider failures instead of counting a failed run.
                        (result/'preflight.json').write_text(json.dumps(failure,indent=2))
                        raise ValueError(f"model preflight failed ({failure['error_type']}): {failure['message'][:200]}"
                                         + (f"; {failure['hint']}" if failure.get('hint') else ''))
            attempt.phase('agent')
            env['ABENCH_DEADLINE'] = str(int(time.time()+args.timeout_seconds))   # integer Unix seconds, as on main
            attempt.note(session_deadline=int(env['ABENCH_DEADLINE']))
            if hasattr(environment,'begin_meter'):
                environment.begin_meter()
            started = s.now(); t0 = time.perf_counter(); c0 = os.times()
            meter = s.GpuMeter(gpu_ids=args.gpus or []).start()
            try:
                status,code = environment.execute(launch,env,args.timeout_seconds,logs/'agent_stdout.log',logs/'agent_stderr.log')
            finally:
                gpu = meter.stop()
                gpu['shared_allocation'] = shared_gpu
            wall = time.perf_counter()-t0
            # A cache the agent emptied or broke reads back as nothing: the preflight's refresh is still written back.
            refreshed_auth = capture_auth(environment, {**env, **launch.env}, endpoint, tmp) or refreshed_auth
            # Before save_execution hashes the logs for recovery, and before the trajectory is built from them.
            redactions.update(redact_logs(logs, _log_secrets(args, endpoint, refreshed_auth),
                                          ('agent_stdout.log', 'agent_stderr.log')))
            if args.backend == 'docker':
                environment.prepare_collection()  # freeze background work before operator diagnostics or fsync
            context = {'args': {name: getattr(args, name) for name in ('case','run_id','backend','harness','smoke','gpus','defer_evaluation')},
                       'oj': oj, 'endpoint': endpoint, 'net': net, 'attestation': attestation, 'view': view,
                       'cutoff': cutoff, 'papers': papers, 'run_config': run_config, 'catalog': catalog,
                       'restrictions': restrictions, 'recorded_argv': recorded_argv, 'passed': passed,
                       'cli_version': cli_version, 'budget': budget, 'gpu': gpu, 'status': status, 'code': code,
                       'wall': wall, 'started': started, 'mode': mode, 'prompt_sha256': s.sha256_bytes(prompt.encode()),
                       'agent_env_names': sorted(env), 'launch_files': sorted(launch.files), 'harness_capabilities': adapter.capabilities(),
                       'host': {'platform': platform.platform(), 'python': platform.python_version()},
                       'host_cpu_seconds': None, 'host_cpu_baseline': c0.children_user+c0.children_system,
                       'credential_sha256': hashlib.sha256(original_auth.encode()).hexdigest() if endpoint else None,
                       'log_redactions': redactions}
            attempt.phase('collection')
            if args.backend == 'docker':
                from agents.recovery import save_execution
                pending = save_execution(result, context, environment, secrets=_recovery_credentials(args, endpoint))
            collected = environment.collect(native=adapter.session_logs)
            if pending:
                from agents.recovery import collected as commit_collection
                commit_collection(result, environment, collected)
            environment.close()
            if pending:
                from agents.recovery import cleanup_state
                cleanup_state(result, environment)
                pending['record'] = sandbox
            attempt.phase('collected')
            # Tokens refreshed during the run are also kept out of the collected native logs.
            rotated = credential_secrets({**endpoint, 'refreshed': refreshed_auth}) if refreshed_auth else []
            return _finalize_run(result, context, collected, sandbox, key, attempt, secrets=rotated)
        except BaseException as error:
            original_error = error
            raise
        finally:
            # A second Ctrl-C or SIGTERM waits until the cleanup is done; it then reaches the caller's handlers.
            with shielded(restore=old_signals):
                retained = pending is not None and not (result/'agent_run.json').is_file()
                if attempt:
                    # A run stopped before its logs were redacted (e.g. during its preflight) is scrubbed too. Logs
                    # already redacted are not rewritten, so the hashes kept for recovery still match.
                    try:
                        redact_logs(result/'logs', _log_secrets(args, endpoint, refreshed_auth))
                    except Exception:
                        pass        # best effort: never replace the error in flight
                try:
                    if environment and not retained:
                        _close_environment(environment, result)
                    if subscription(endpoint) and not args.dry_run:
                        # Persist rotation even if collection fails. Keep cleanup independent of cache errors.
                        # A dry run has no run directory and never read or locked the login cache.
                        try:
                            persist_auth(original_auth, refreshed_auth, endpoint)
                            auth_status = {'status': 'saved' if refreshed_auth else 'unchanged'}
                        except (OSError, ValueError):
                            auth_status = {'status': 'not_saved', 'reason': 'cache changed or could not be updated; check login before retrying'}
                        (result/'auth_cache.json').write_text(json.dumps(auth_status) + '\n')
                    if not retained:
                        if pending:
                            from agents.recovery import finish
                            pending['record'] = environment.record
                            finish(result, pending)
                        s.make_writable(paths['view'])
                        shutil.rmtree(tmp,ignore_errors=True)
                finally:
                    if attempt:
                        cleanup = (getattr(environment, 'record', {}) or {}).get('cleanup') if environment else None
                        attempt.finish(error=original_error or sys.exc_info()[1], pending=retained, cleanup=cleanup)
