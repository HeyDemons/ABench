"""Persistent jobs, independent run processes and hardware-aware resource allocation."""
from __future__ import annotations

import hashlib
import ast
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

from agents.errors import PROVIDER_ERRORS, RETRYABLE, retryable_judge_failure
from catalog import ROOT, TIERS, snapshot

PROVIDER_BACKOFF_BASE = 5.0
# A card counts as idle (for scheduling and for judging) when it computes nothing and other processes hold at most
# this much memory, e.g. a long-idle process left by another user (user, 2026-11-04).
IDLE_MEMORY_MB = 5120

INFRA_ERRORS = ('cannot connect to the docker daemon', 'error response from daemon', 'no space left on device',
                'failed to create task', 'connection reset by peer', 'docker daemon', 'context deadline exceeded',
                'docker create failed', 'docker start failed', 'docker exec failed', 'docker cp failed',
                'docker run failed', 'docker inspect failed', 'could not select device driver', 'tls handshake timeout',
                # GpuQueryError from the runner's own GPU check, which fails before attempt.json exists
                'nvidia-smi query failed', 'unparsable nvidia-smi output')


GPU_QUERY_ATTEMPTS = 5            # consecutive failed nvidia-smi queries, with nothing running, before a job stops
GPU_QUERY_RETRY_SECONDS = 2.0

# Skip reasons of the job's own conditions, which every execution checks again: a credential the operator can export
# before resuming, and the job's GPU-hour cap. Any other skip (this machine's hardware or GPU options, or a reason
# written by hand) stands on resume unless it is asked to retry skipped entries: the operator may have run that case
# in another job meanwhile, and reviving the entry would run it twice.
MISSING_CREDENTIAL = 'missing credential variable '
GPU_HOURS_CAP = 'max GPU hours would be exceeded'
TRANSIENT_SKIPS = (MISSING_CREDENTIAL, GPU_HOURS_CAP)


def transient_skip(entry: dict) -> bool:
    """Whether a skipped entry was skipped for one of the job's own conditions (TRANSIENT_SKIPS)."""
    return (entry.get('skip_reason') or '').startswith(TRANSIENT_SKIPS)


class GpuQueryError(RuntimeError):
    """nvidia-smi is installed, but this query failed (timeout, non-zero exit or unparsable output)."""


def gpu_inventory(*, check: bool = False) -> list[dict]:
    """The machine's GPUs; [] without nvidia-smi. A failed query also gives [], or GpuQueryError with check=True."""
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
    except FileNotFoundError:
        return []
    except (OSError, subprocess.SubprocessError) as error:
        if check:
            raise GpuQueryError(f'nvidia-smi query failed: {type(error).__name__}: {error}') from error
        return []
    gpus = []
    for line in r.stdout.splitlines():
        values = [v.strip() for v in line.split(',')]
        if len(values) != 6:
            if check and line.strip():
                raise GpuQueryError('unparsable nvidia-smi output: ' + line.strip()[:200])
            continue
        index, uuid, name, total, used, util = values
        try:
            total, used, util = float(total), float(used), float(util)
        except ValueError:
            continue
        kind = 'h100' if 'H100' in name and total >= 75000 else 'reference24' if '4090' in name and 23000 <= total <= 26000 else 'other'
        gpus.append({'index': index, 'uuid': uuid, 'name': name, 'memory_mb': total,
                     'used_memory_mb': used, 'free_memory_mb': max(0., total - used), 'utilization': util, 'class': kind,
                     'idle': used <= IDLE_MEMORY_MB and util < 5})
    return gpus


def pipeline_limits(path: Path) -> list[dict]:
    """Read repository pipeline constants without importing case training dependencies."""
    context = {'__builtins__': {'range': range, 'int': int, 'float': float, 'list': list,
                              'tuple': tuple, 'dict': dict, 'len': len}}
    def value(node):
        for item in ast.walk(node):
            if isinstance(item, ast.Attribute) and item.attr not in ('values', 'keys', 'items'):
                raise ValueError('nonconstant attribute')
            if isinstance(item, ast.Name) and item.id.startswith('__'):
                raise ValueError('nonconstant name')
        return eval(compile(ast.Expression(node), str(path), 'eval'), context)
    def assign(target, val):
        if isinstance(target, ast.Name):
            context[target.id] = val
        elif isinstance(target, (ast.List, ast.Tuple)):
            for child, item in zip(target.elts, val):
                assign(child, item)
    def statements(body):
        for node in body:
            try:
                if isinstance(node, ast.Assign):
                    val = value(node.value)
                    for target in node.targets:
                        assign(target, val)
                elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and isinstance(node.op, ast.Add):
                    context[node.target.id] += value(node.value)
                elif isinstance(node, ast.For):
                    for item in value(node.iter):
                        assign(node.target, item)
                        statements(node.body)
            except (ValueError, NameError, TypeError, KeyError, AttributeError):
                # Some dictionaries hold training Config() instances. Their literal keys are enough for
                # comprehensions over evaluation settings; never construct the training objects on the host.
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                    try:
                        val = {value(key): None for key in node.value.keys}
                        for target in node.targets:
                            assign(target, val)
                    except (ValueError, NameError, TypeError, KeyError, AttributeError):
                        pass
                continue
    statements(ast.parse(path.read_text()).body)
    pipeline = context.get('PIPELINE')
    if not pipeline or any('timeout' not in stage for stage in pipeline):
        raise ValueError(f'{path}: cannot determine pipeline time limits')
    return pipeline


def evaluation_hours(row: dict, root: Path = ROOT) -> float:
    judge = row['oj'].get('judge') or {}
    pipeline = pipeline_limits(root / 'cases' / row['id'] / judge.get('stages', 'harness/stages.py'))
    seconds = sum(float(stage['timeout']) + float(stage.get('tail_slack', 5)) for stage in pipeline)
    return seconds * max(1, len(judge.get('seeds') or [])) * (2 if judge.get('baseline') else 1) / 3600


def estimate(row: dict) -> dict:
    resources, budget = row['resources'], row['oj'].get('agent_budget') or {}
    count = int(resources['gpus'])
    verify = evaluation_hours(row)
    return {'reference_gpu_hours': float(budget.get('gpu_hours', 0)) + verify * count if count and row['resource_tier'] != 'pro' else 0.,
            'h100_hours': float(budget.get('h100_hours', 0)) + verify * count if row['resource_tier'] == 'pro' else 0.,
            'cpu_core_hours': float(budget.get('cpu_core_hours', 0)) + verify * int(resources['cpus']) if not count else 0.}


def available_for_case(row: dict, gpu: dict, allow_shared: bool = False) -> bool:
    """Keep formal allocation idle; explicit Budget validation can use 24 GiB of free low-load memory."""
    resources = row['resources']
    if not int(resources['gpus']):
        return True
    if allow_shared and resources['budget_tier'] == 'pro':
        return False
    if gpu.get('idle', False):
        return True
    if not allow_shared or resources['budget_tier'] == 'pro' or resources.get('gpu_class') != 'reference24':
        return False
    return float(gpu.get('free_memory_mb', 0)) >= 24576 and float(gpu.get('utilization', float('inf'))) <= 10


def compatible_gpus(row: dict, inventory: list[dict], allow_nonreference: bool = False,
                    allow_shared: bool = False) -> list[str]:
    resources = row['resources']
    if not int(resources['gpus']):
        return []
    # Any GPU model is scored and reported (Budget and Pro); using another model than the case's class is explicit
    # in strict mode (ABENCH_STRICT=1) only.
    from strictness import strict
    return [g['index'] for g in inventory if available_for_case(row, g, allow_shared) and
            (g['class'] == resources['gpu_class'] or allow_nonreference or not strict())]


def skip_reason(row: dict, inventory: list[dict], *, allow_nonreference: bool = False,
                allow_shared: bool = False, cpu_count: int | None = None) -> str | None:
    """Why this machine can never run the case. A compatible GPU that is busy right now is not a reason: the job
    waits for it (or leaves the entry pending for resume)."""
    inventory = [dict(gpu, idle=True) for gpu in inventory]
    resources = row['resources']
    if int(resources['cpus']) > (cpu_count or os.cpu_count() or 1):
        return f'needs {resources["cpus"]} CPU cores'
    n = int(resources['gpus'])
    if allow_shared and resources['budget_tier'] == 'pro':
        return 'Pro requires an exclusive node; shared GPU validation is unsupported'
    available = compatible_gpus(row, inventory, allow_nonreference, allow_shared)
    if n and len(available) < n:
        return f'needs {n} {resources["gpu_class"]} GPU(s); this machine has {len(available)}'
    if resources['budget_tier'] == 'pro' and len(inventory) != 4:
        return 'Pro requires an exclusive node with 4 GPUs'
    return None


def plan(rows: list[dict], agents: list[str], models: list[str | None], attempts: int = 1,
         inventory: list[dict] | None = None, allow_nonreference: bool = False, order: str = 'category',
         allow_shared: bool = False, pairs: list[tuple[str, str | None]] | None = None,
         cpu_count: int | None = None) -> dict:
    """pairs, when given, are the harness × model combinations to run (e.g. only protocol-compatible ones)."""
    if inventory is None:
        inventory = gpu_inventory() if any(int(row['resources']['gpus']) for row in rows) else []
    if attempts < 1:
        raise ValueError('attempts must be positive')
    if order == 'category':                 # the five categories in turn, each from low to high resources
        from catalog import category_names
        names = category_names()
        rows = sorted(rows, key=lambda r: (names.index(r['category']), TIERS.index(r['resource_tier']),
                                           int(r['resources']['gpus']), r['id']))
    elif order == 'resources':
        rows = sorted(rows, key=lambda r: (TIERS.index(r['resource_tier']), int(r['resources']['gpus']), r['id']))
    elif order == 'case':
        rows = sorted(rows, key=lambda r: r['id'])
    entries = []
    totals = dict.fromkeys(('reference_gpu_hours', 'h100_hours', 'cpu_core_hours'), 0.)
    for row in rows:
        reason = skip_reason(row, inventory, allow_nonreference=allow_nonreference, allow_shared=allow_shared,
                             cpu_count=cpu_count)
        estimated = estimate(row)
        for agent, model in (pairs if pairs is not None else [(a, m) for a in agents for m in models]):
            for attempt in range(1, attempts + 1):
                identity = json.dumps([row['id'], agent, model, attempt], separators=(',', ':'))
                entry = {'id': hashlib.sha256(identity.encode()).hexdigest()[:16], 'case': row['id'], 'agent': agent,
                         'model': model, 'attempt': attempt, 'catalog': snapshot(row), 'resources': row['resources'],
                         'estimate': dict(estimated), 'state': 'skipped' if reason else 'pending', 'skip_reason': reason,
                         'retries': 0}
                entries.append(entry)
                for k, v in entry['estimate'].items():
                    totals[k] += v
    runnable = {k: sum(e['estimate'][k] for e in entries if e['state'] != 'skipped') for k in totals}
    return {'entries': entries, 'estimate': totals, 'runnable_estimate': runnable, 'hardware': inventory,
            'allow_shared_gpu': allow_shared}


def model_label(document: dict, entry: dict) -> str | None:
    """An entry's model as the runner files it: the configuration, or <configuration>+custom when the job's runner
    options change its endpoint (--base-url, --claude-model; agents.models.label), then +provider-tools when the job
    was created with ABENCH_ALLOW_PROVIDER_TOOLS=1 and the harness has such tools."""
    from agents import get_agent
    from agents.models import label
    options = document.get('runner_options')
    agent = get_agent(entry['agent'])
    return label(entry.get('model') or agent.default_model,
                 option_value(options, '--base-url'), option_value(options, '--claude-model'),
                 provider_tools=provider_tools_env(document) == '1' and bool(agent.disabled_tools))


def provider_tools_env(document: dict) -> str:
    """ABENCH_ALLOW_PROVIDER_TOOLS for the job's runner children, from the job document (never the current shell, so a
    resume keeps the setting the job was created with; a document without the field predates it: off)."""
    return '1' if document.get('provider_tools') == 'allowed' else '0'


def run_path(root: Path, document: dict, entry: dict) -> Path:
    """Run directory of an entry's next attempt. Run records are immutable, so a retry after an infrastructure
    failure and a restart after an interrupted attempt each get a new directory; the old one is kept for audit."""
    suffix = ('-retry' + str(entry['retries']) if entry.get('retries') else '') + \
             ('-restart' + str(entry['restarts']) if entry.get('restarts') else '')
    category = (entry.get('catalog') or {}).get('category')
    if category:
        from agents import run_label
        name = 'job-' + document['id'] + '-' + entry['id'] + suffix
        return root / 'runs' / run_label(entry['agent'], model_label(document, entry)) / category / entry['case'] / name
    from agents import run_dir
    return run_dir(root / 'runs', entry['agent'], model_label(document, entry), entry['case'], 'job-' + document['id'] + '-' + entry['id'] + suffix)


def _alive(pid: int | None, marker: str) -> bool:
    """Whether a runner started by an earlier job process (e.g. one that was SIGKILLed) is still executing."""
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    r = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    return marker in r.stdout


def load(path: Path) -> dict:
    from job_store import load as replay
    return replay(path)


def save(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def infrastructure_failure(returncode: int, log: str, record: dict | None = None) -> bool:
    """A Docker or daemon failure of the runner itself (from its own log, not the agent's output)."""
    if not returncode:
        return False
    if record and record.get('error_type'):                 # the run classified its own failure
        return record['error_type'] == 'infrastructure'
    return any(message in log.lower() for message in INFRA_ERRORS)


def failure_kind(run: Path, record: dict | None) -> str | None:
    """error_type of a finished run (agent_error, timeout, provider_* ...), or of its failed model preflight."""
    if record:
        return record.get('error_type')
    preflight = run / 'preflight.json'
    try:
        if preflight.is_file():
            return json.loads(preflight.read_text()).get('error_type')
        attempt = run / 'attempt.json'
        return ((json.loads(attempt.read_text()).get('failure') or {}).get('kind') if attempt.is_file() else None)
    except ValueError:
        return None


def option_value(options: list[str] | None, name: str) -> str | None:
    """The value of a runner option given as `NAME VALUE` or `NAME=VALUE`; the last one wins, as in argparse."""
    options, value = options or [], None
    for index, option in enumerate(options):
        if option == name and index + 1 < len(options):
            value = options[index + 1]
        elif option.startswith(name + '='):
            value = option.split('=', 1)[1]
    return value


def hidden_key_file(runner_options: list[str] | None) -> str:
    return option_value(runner_options, '--hidden-key-file') or str(Path.home() / '.abench/hidden.key')


def after_judging(entry: dict, state: str | None, retries: int) -> str | None:
    """A judge_failed entry is judged again (state rejudge) while it has retries left."""
    return 'rejudge' if state == 'judge_failed' and entry.get('judge_retries', 0) < retries else state


def finished_state(run: Path, record: dict | None, evaluation: dict | None) -> tuple[str | None, str | None]:
    """Derive the same outcome after a runner exits and when recovering its durable records.

    An evaluation can exist after a provider failure; it does not turn that failure into an agent result.
    judge_failed: the submission was collected but the infrastructure failed judging it, so it can be judged again.
    None means there is no finished outcome yet, so an interrupted attempt keeps the restart path.
    """
    kind = failure_kind(run, record)
    if record is None and (run / 'collection_pending.json').is_file():
        return 'recollect', kind
    if record is None and kind == 'interrupted':
        # Stopped mid-session by SIGINT, SIGTERM or SIGHUP (its runner cleaned up): no outcome, so it restarts.
        return None, kind
    if kind in PROVIDER_ERRORS:
        return 'provider_error', kind
    if retryable_judge_failure(evaluation):
        return 'judge_failed', kind
    if evaluation is not None:
        return 'completed', kind
    if record and record.get('evaluation_deferred'):
        return 'awaiting_judge', kind
    if record is not None:
        # A finished session whose judging never completed (e.g. stopped between agent_run.json and its judge
        # phase, or during judging): judge it again, never restart the agent. Its agent outcome does not matter: a
        # session that hit its deadline or ended with an error is judged on its submission like any other.
        return 'judge_failed', kind
    if kind:
        return 'failed', kind
    return None, kind


def _run_records(run: Path) -> tuple[dict | None, dict | None]:
    """Read durable outcomes in the same order for recovery and normal process completion.

    An unreadable agent_run.json raises: it is a finished session and must never look like a missing one. A missing
    or half-written evaluation.json (older runners wrote it in place) is not finished yet."""
    record = json.loads((run / 'agent_run.json').read_text()) if (run / 'agent_run.json').is_file() else None
    try:
        evaluation = json.loads((run / 'evaluation.json').read_text())
    except (FileNotFoundError, ValueError):
        evaluation = None
    return record, evaluation


def _finish_entry(entry: dict, returncode: int, retries: int, blocked: Exception | None = None) -> None:
    """Classify a finished child and schedule only the retries allowed by its recorded outcome.
    blocked: why the child's agent may still be running (its containers could not be removed); an entry that would be
    retried or restarted becomes scheduler_error instead, and resume decides again once they are removed."""
    run = Path(entry['run'])
    record, evaluation = _run_records(run)
    attempt_path = run / 'attempt.json'
    attempt = json.loads(attempt_path.read_text()) if attempt_path.is_file() else None
    # Structured failures are authoritative for new runs; only legacy runners need traceback fallback.
    if attempt is not None:
        infrastructure = (attempt.get('failure') or {}).get('kind') == 'infrastructure'
    else:
        with Path(entry['log']).open('rb') as stream:
            stream.seek(0, 2); stream.seek(max(0, stream.tell() - 32768))
            details = stream.read().decode(errors='replace') + '\n' + str((evaluation or {}).get('error', ''))
        infrastructure = infrastructure_failure(returncode, details, record)
    state, kind = finished_state(run, record, evaluation)
    entry['error_type'] = kind
    if state == 'recollect':
        entry['state'] = 'collection_pending' if entry.get('action') == 'collect' else 'recollect'
    elif state == 'judge_failed':
        # Only judging failed, on the infrastructure: never rerun the agent for it.
        entry['state'] = after_judging(entry, state, retries)
    elif (restart := state is None and kind == 'interrupted' and entry.get('action') == 'run') or (
            entry.get('action') != 'judge' and (infrastructure and record is None or kind in RETRYABLE)
            and entry['retries'] < retries):
        if blocked is not None:
            _scheduler_error(entry, blocked)     # never started again beside an agent that may still run
        elif restart:
            # Its runner was stopped mid-session (SIGINT, SIGTERM or SIGHUP): restarted as on resume, using no retry.
            _restart(entry, run)
        else:
            # An infrastructure failure retries only a session that never finished: once agent_run.json exists its
            # recorded outcome stands (e.g. a judged run whose final cleanup raised). A session cut off by a
            # transient provider failure measured nothing and is retried after the cooldown.
            entry['retries'] += 1
            entry['state'] = 'pending'
    else:
        entry['state'] = state or 'failed'
    entry.update(returncode=returncode, finished_at=time.time())


def _restart(entry: dict, run: Path) -> None:
    """An attempt interrupted mid-session (no agent_run.json): its partial, immutable record is kept and the entry starts
    again under a new run id (run_path counts restarts), without using a retry."""
    if run.exists() and any(run.iterdir()):
        entry.setdefault('interrupted_runs', []).append(str(run))
        entry['restarts'] = entry.get('restarts', 0) + 1
    entry['state'] = 'pending'


def _session_limits(row: dict | None) -> dict:
    """A case's session limit and the judge's own time limits in seconds (lifecycle.stale_after), for an entry or
    attempt on another host that records none."""
    if not row:
        return {}
    limits = {'timeout_seconds': float(row['oj']['resources']['wall_clock_limit_h']) * 3600}
    try:
        limits['judge_seconds'] = evaluation_hours(row) * 3600
    except (ValueError, OSError, KeyError, SyntaxError):
        pass
    return limits


def _scheduler_error(entry: dict, error: Exception) -> None:
    """The scheduler could not start, poll or finish this entry. Terminal for this execution; resume derives its
    state from the run's records again (a finished session is judged or collected again, never restarted)."""
    entry.update(state='scheduler_error', scheduler_error=f'{type(error).__name__}: {error}'[:2000],
                 finished_at=time.time())


GPU_LEASE_ENV = 'ABENCH_GPU_LEASE'    # GPUs a parent process already leased for this one (host-side only)
_LEASED: set[str] = set()             # GPUs this process holds through gpu_lease


class GpuLeaseError(RuntimeError):
    """Another process holds the lease of a GPU this command was given."""


def gpu_lock_dir() -> Path:
    """The per-GPU lease files (gpu-N.lock, held with flock(2)) that jobs and direct commands share."""
    return Path.home() / '.abench/gpu-locks'


def gpu_ids(gpus) -> list[str]:
    """GPU indices from a comma-separated string or a list, in order and without repeats."""
    values = gpus.split(',') if isinstance(gpus, str) else [str(g) for g in gpus or []]
    ids = list(dict.fromkeys(v.strip() for v in values if v.strip()))
    for gpu in ids:
        if not re.fullmatch(r'[0-9]+', gpu):
            raise ValueError(f'invalid GPU index {gpu!r}')
    return ids


@contextmanager
def gpu_lease(gpus):
    """Lease every GPU in `gpus` for the duration of the block: a non-blocking exclusive flock(2) on its gpu-N.lock in
    gpu_lock_dir(), the lock ResourcePool takes for a job's runs, so a direct run, calibration, judge or recovery can
    never land on a card a job, another command or an operator's `flock` wrapper is using. A GPU listed in
    ABENCH_GPU_LEASE (the scheduler sets it for each child; set it under a `flock` wrapper) or already held by this
    process is covered by that lease and not locked again. A held lock raises GpuLeaseError before anything starts.
    No GPUs: nothing is locked."""
    try:
        covered = set(gpu_ids(os.environ.get(GPU_LEASE_ENV))) | _LEASED
    except ValueError as error:
        raise ValueError(f'{GPU_LEASE_ENV}: {error}') from None
    missing = [gpu for gpu in gpu_ids(gpus) if gpu not in covered]
    if not missing:
        yield
        return
    import fcntl
    directory = gpu_lock_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as handles:
        for gpu in missing:
            path = directory / f'gpu-{gpu}.lock'
            handle = handles.enter_context(path.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GpuLeaseError(
                    f'GPU {gpu} is leased by another process (lock {path}): an ABench job, another run or judge, or an '
                    f'operator wrapper uses it. Wait for it or choose another card with --gpus; under a wrapper that '
                    f'already holds this lock (flock {path} ./abench ...), set {GPU_LEASE_ENV}={gpu}') from None
        _LEASED.update(missing)
        try:
            yield
        finally:
            _LEASED.difference_update(missing)


class ResourcePool:
    """Reserve declared slots, or the daemon node when containers receive its full CPU/RAM allowance."""
    def __init__(self, inventory: list[dict], allow_nonreference: bool = False, lock_dir: Path | None = None,
                 *, allow_shared: bool = False, docker_info: dict | None = None, host_share: int | None = None):
        self.inventory = inventory
        self.allow_nonreference = allow_nonreference
        self.allow_shared = allow_shared
        raw = (docker_info or {}).get('raw') or {}
        self.cpu_total = int(raw.get('NCPU') or os.cpu_count() or 1)
        self.node = None
        self.host_share = None
        self.exclusive_node = False
        if docker_info is not None:
            from runtime.policy import policy
            if int(raw.get('NCPU') or 0) <= 0:
                raise ValueError('Docker daemon CPU capacity is required for resource leases')
            # Containers sized to the whole host take the node; with a host share of n, each takes 1/n of it.
            from runtime.policy import host_share as env_share
            self.host_share = (host_share or env_share()) if policy().get('host_scale') and raw.get('NCPU') and raw.get('MemTotal') else None
            self.exclusive_node = self.host_share == 1
            if not raw.get('ID'):
                raise ValueError('Docker daemon identity is required for resource leases')
            self.node = hashlib.sha256(str(raw['ID']).encode()).hexdigest()
        self.cpu_used = 0
        self.leases = {}
        self.lock_dir = lock_dir or gpu_lock_dir()

    def acquire(self, key: str, row: dict) -> list[str] | None:
        import fcntl
        resources = row['resources']
        cpus, n = int(resources['cpus']), int(resources['gpus'])
        if cpus > self.cpu_total:
            return None
        if self.host_share:
            cpus = max(1, self.cpu_total // self.host_share)
        if self.allow_shared and resources['budget_tier'] == 'pro':
            return None
        if self.cpu_used + cpus > self.cpu_total:
            return None
        allocated = {g for lease in self.leases.values() for g in lease['gpus']}
        available = [g for g in compatible_gpus(row, self.inventory, self.allow_nonreference, self.allow_shared) if g not in allocated]
        handles, chosen = [], []
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as rollback:
            if self.node is not None:
                handle = rollback.enter_context((self.lock_dir / ('node-' + self.node + '.lock')).open('a'))
                mode = fcntl.LOCK_EX if self.exclusive_node or resources['budget_tier'] == 'pro' else fcntl.LOCK_SH
                try:
                    fcntl.flock(handle, mode | fcntl.LOCK_NB)
                    handles.append(handle)
                except BlockingIOError:
                    return None
            for gpu in available:
                if len(chosen) == n:
                    break
                handle = rollback.enter_context((self.lock_dir / ('gpu-' + gpu + '.lock')).open('a'))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    handles.append(handle)
                    chosen.append(gpu)
                except BlockingIOError:
                    handle.close()
            if len(chosen) != n:
                return None
            self.cpu_used += cpus
            self.leases[key] = {'gpus': chosen, 'cpus': cpus, 'handles': handles}
            rollback.pop_all()                   # successful lease owns these handles until release()
            return chosen

    def release(self, key: str) -> None:
        lease = self.leases.pop(key)
        self.cpu_used -= lease['cpus']
        for handle in lease['handles']:
            handle.close()


def provider_key(endpoint):
    if not endpoint:
        return None
    from agents.credentials import credential
    secret = credential(endpoint)
    if endpoint.get('auth') == 'chatgpt':
        from agents.credentials import validate_chatgpt
        secret = validate_chatgpt(secret)['tokens'].get('account_id') or secret
    elif endpoint.get('auth') == 'antigravity':
        # One login per cache file; its content changes with every refresh written back, its path does not.
        from agents.credentials import auth_path
        secret = str(auth_path(endpoint).resolve())
    identity = [endpoint.get('base_url'), endpoint['key_env'], hashlib.sha256(secret.encode()).hexdigest()]
    return hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()


def _cooldown(document, entry):
    if entry.get('error_type') not in RETRYABLE:
        return
    delay = min(300.0, PROVIDER_BACKOFF_BASE * 2 ** min(10, max(0, entry.get('retries', 0) - 1)))
    eligible = time.time() + delay
    if entry.get('state') == 'pending':
        entry['next_eligible_at'] = eligible
    if entry.get('provider_key'):
        values = document.setdefault('provider_cooldowns', {})
        values[entry['provider_key']] = max(values.get(entry['provider_key'], 0), eligible)


def _provider_active(active, key):
    count = 0
    for _, _, entry in active.values():
        if entry.get('provider_key') != key or entry.get('action') in ('judge', 'collect'):
            continue
        attempt = Path(entry['run']) / 'attempt.json'
        if attempt.is_file():
            phase = json.loads(attempt.read_text()).get('phase')
            if phase in ('collection', 'collected', 'finalize', 'judge', 'awaiting_judge'):
                continue
        count += 1
    return count


def scheduler_docker_info(runner_options):
    """Discover the execution daemon once; a host smoke job never needs Docker."""
    options = runner_options or []
    backend = 'docker'
    for index, option in enumerate(options):
        if option == '--backend' and index + 1 < len(options):
            backend = options[index + 1]
        elif option.startswith('--backend='):
            backend = option.split('=', 1)[1]
    if backend == 'host':
        return None
    from containers import Docker
    return Docker().info()


def execute(document: dict, path: Path, *, concurrency: int = 1, max_gpu_hours: float | None = None,
            retries: int = 1, runner_options: list[str] | None = None, root: Path = ROOT,
            allow_nonreference: bool = False, allow_shared: bool = False, provider_concurrency: int = 1,
            retry_skipped: bool = True) -> dict:
    """retry_skipped: check every skipped entry again (the first execution after planning, whose skips come from the
    plan's unchecked GPU query). False (jobs resume without --retry-skipped) checks again only skips for the job's own
    conditions (TRANSIENT_SKIPS); the other skipped entries are left as they are."""
    if provider_concurrency < 1:
        raise ValueError('provider concurrency must be positive')
    if concurrency < 1:
        raise ValueError('concurrency must be positive')
    from catalog import load_catalog
    rows = {r['id']: r for r in load_catalog(root)}
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    job_lock = (path.parent / 'job.lock').open('a')
    try:
        fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        job_lock.close()
        raise RuntimeError(f'job {document["id"]} is already being executed by another process')
    from job_store import Journal
    journal = Journal(path, document)
    document['allow_shared_gpu'] = allow_shared
    document['allow_nonreference_gpu'] = allow_nonreference
    document['provider_concurrency'] = provider_concurrency
    document.pop('waiting_for_resources', None)
    document.pop('gpu_inventory_error', None)
    active = {}
    spent = float(document.get('committed_gpu_hours', 0))
    from agents.lifecycle import foreign_runner, host_name
    from agents.recovery import RunnerAlive, reap_orphan
    here = host_name()
    for entry in document['entries']:
        if entry['state'] == 'skipped':
            if not retry_skipped and not transient_skip(entry):
                continue                    # a skip that stands: its case may have moved to another job
            # Not started since it was skipped: check it again on this machine with this execution's options (a skip
            # reason is recomputed when it still applies). failed and provider_error record attempts and stay.
            entry.update(state='pending', skip_reason=None)
        if entry['state'] == 'running':
            run = Path(entry['run'])
            if 'host' in entry and entry['host'] != here:
                # Started by a job process on another host (entries before hosts were recorded: checked locally).
                message = foreign_runner({'status': 'running', 'host': entry['host'], 'pid': entry.get('pid'),
                                          'run_id': run.name, 'started_at': entry.get('started_at')},
                                         **_session_limits(rows.get(entry['case'])))
                if message:
                    job_lock.close()
                    raise RuntimeError(message)
            elif _alive(entry.get('pid'), run.name):
                job_lock.close()
                raise RuntimeError(f'{run.name} is still executing (pid {entry["pid"]}); wait for it or stop it first')
        elif entry['state'] == 'pending':
            run = run_path(root, document, entry)
        else:
            run = Path(entry.get('run') or run_path(root, document, entry))
        attempt = run / 'attempt.json'
        try:
            phase = json.loads(attempt.read_text()) if attempt.is_file() else None
            if phase is not None and not isinstance(phase, dict):
                raise ValueError('attempt.json does not hold an object')
            record, evaluation = _run_records(run)
            state, kind = finished_state(run, record, evaluation)
        except Exception as error:          # e.g. an unreadable agent_run.json: never treat it as a missing one
            _scheduler_error(entry, error)  # an unreadable record stops only this entry
            entry['run'] = str(run)
            continue
        if phase is not None:
            # An attempt recorded on another host is not judged by this host's PID table (before hosts: as here).
            foreign = phase.get('host', here) != here
            message = foreign_runner(phase, **_session_limits(rows.get(entry['case']))) if foreign else None
            if message:
                job_lock.close()
                raise RuntimeError(message)
            if phase.get('status') == 'running' and not foreign and _alive(phase.get('pid'), run.name):
                job_lock.close()
                raise RuntimeError('the original runner is still executing; wait before resuming its job')
        reaped = True
        try:
            # A runner that died without cleaning up (SIGKILL, OOM kill, reboot) can have left its agent running:
            # remove its containers before the attempt is judged or restarted. A held run lock stops the resume.
            reap_orphan(run, by='jobs resume')
            entry.pop('reap_error', None)
        except RunnerAlive:
            job_lock.close()
            raise
        except Exception as error:
            entry['reap_error'] = f'{type(error).__name__}: {error}'[:2000]
            if not state and entry['state'] in ('running', 'pending', 'scheduler_error'):
                _scheduler_error(entry, error)  # no outcome: resume tries again, never starting beside its agent
                entry['run'] = str(run)
                continue
            reaped = False                  # an outcome stands; the error is kept beside it
        if state:
            entry.update(state=after_judging(entry, state, retries), error_type=kind)
        elif reaped and (entry['state'] in ('running', 'pending', 'scheduler_error') or kind == 'interrupted'):
            # An interrupted attempt (including one an older resume marked failed) keeps its partial record and
            # restarts under a new run id.
            restarts = entry.get('restarts', 0)
            _restart(entry, run)
            if entry.get('restarts', 0) != restarts:
                run = run_path(root, document, entry)
        entry['run'] = str(run)
    journal.checkpoint(document)
    try:
        info = scheduler_docker_info(runner_options) if any(e['state'] in ('pending', 'rejudge', 'recollect') for e in document['entries']) else None
        # Runs started together share the host evenly (user, 2026-11-03): each container gets 1/concurrency of it.
        # ABENCH_HOST_SHARE raises the share when other jobs run on the same host: a one-run job beside a two-run job
        # takes a third, not the whole node (whose exclusive lease the other job would block).
        share = max(concurrency, int(os.environ.get('ABENCH_HOST_SHARE') or 0))
        document['host_share'] = share
        pool = ResourcePool([], allow_nonreference, allow_shared=allow_shared, docker_info=info, host_share=share)
    except BaseException:
        job_lock.close()
        raise
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    previous_term = signal.signal(signal.SIGTERM, terminate)
    # A hangup (a lost terminal) stops the job as SIGTERM does, unless nohup ignores it.
    hangup = signal.getsignal(signal.SIGHUP) != signal.SIG_IGN
    previous_hup = signal.signal(signal.SIGHUP, terminate) if hangup else None
    gpu_query_failures = 0
    try:
        while True:
            finished = []
            for key, (process, log, entry) in list(active.items()):
                rc = process.poll()
                if rc is None:
                    continue
                log.close()
                del active[key]
                reap_failure = None
                if rc < 0 and entry.get('action') == 'run':
                    # The runner died by a signal (SIGKILL, an OOM kill; a stopped runner exits by its signal after
                    # cleaning up): remove any agent it left running before its GPUs can go to other work.
                    try:
                        reap_orphan(Path(entry['run']), by='jobs')
                        entry.pop('reap_error', None)
                    except Exception as error:
                        reap_failure = error
                        entry['reap_error'] = f'{type(error).__name__}: {error}'[:2000]
                if reap_failure is None:
                    pool.release(key)
                # else: the lease stays with this entry until the job ends, so no other work lands on its cards
                try:
                    _finish_entry(entry, rc, retries, blocked=reap_failure)
                    _cooldown(document, entry)
                except Exception as error:      # confined to this entry: the other sessions keep running
                    _scheduler_error(entry, error)
                    entry['returncode'] = rc
                finished.append(entry)
            if finished:
                journal.update(document, finished)
            pending = [e for e in document['entries'] if e['state'] in ('pending', 'rejudge', 'recollect')]
            inventory_error = None
            if (len(active) < concurrency and pool.cpu_used < pool.cpu_total
                    and any(int(rows[e['case']]['resources']['gpus']) for e in pending)):
                try:
                    pool.inventory = gpu_inventory(check=True)
                    gpu_query_failures = 0
                except GpuQueryError as error:
                    # Unknown this tick, not absent: GPU entries are neither skipped nor started until a query works.
                    inventory_error = str(error)
                    gpu_query_failures += 1
            changed = []
            cooldowns = []
            for entry in pending:
                if len(active) >= concurrency or pool.cpu_used >= pool.cpu_total:
                    break
                log = None
                try:
                    row = rows[entry['case']]
                    # rejudge: judge the collected submission again in the same run directory, without the agent
                    judge_again = entry['state'] == 'rejudge'
                    collecting = entry['state'] == 'recollect'
                    from agents import get_agent
                    from agents.models import resolve
                    endpoint = resolve(get_agent(entry['agent']), entry.get('model'), oj=row['oj'])
                    from agents.credentials import credential
                    try:
                        entry['provider_key'] = provider_key(endpoint)
                        available_credential = credential(endpoint)
                    except ValueError:
                        available_credential = ''
                        entry['provider_key'] = None
                    eligible = max(entry.get('next_eligible_at', 0), (document.get('provider_cooldowns') or {}).get(entry['provider_key'], 0))
                    if not judge_again and not collecting and eligible > time.time():
                        cooldowns.append(eligible)
                        continue
                    if entry['provider_key'] and not judge_again and not collecting and _provider_active(active, entry['provider_key']) >= provider_concurrency:
                        continue
                    if endpoint and not judge_again and not collecting and not available_credential:
                        entry.update(state='skipped', skip_reason=MISSING_CREDENTIAL + endpoint['key_env'])
                        changed.append(entry)
                        continue
                    if inventory_error and int(row['resources']['gpus']):
                        continue        # the GPU query failed this tick: neither skip nor start it; ask again later
                    reason = skip_reason(row, pool.inventory, allow_nonreference=allow_nonreference, allow_shared=allow_shared,
                                         cpu_count=pool.cpu_total)
                    if reason:
                        entry.update(state='judge_failed' if judge_again else 'collection_pending' if collecting else 'skipped', skip_reason=reason)
                        changed.append(entry)
                        continue
                    cost = 0 if judge_again or collecting else entry['estimate']['reference_gpu_hours'] + entry['estimate']['h100_hours']
                    if max_gpu_hours is not None and spent + cost > max_gpu_hours:
                        entry.update(state='skipped', skip_reason=GPU_HOURS_CAP)
                        changed.append(entry)
                        continue
                    assigned = pool.acquire(entry['id'], row)
                    if assigned is None:
                        continue
                    if collecting:
                        run = Path(entry['run'])
                        entry['collection_retries'] = entry.get('collection_retries', 0) + 1
                        name = entry['id'] + '-collect-' + str(entry['collection_retries'])
                    elif judge_again:
                        run = Path(entry['run'])
                        entry['judge_retries'] = entry.get('judge_retries', 0) + 1
                        name = entry['id'] + '-' + str(entry['retries']) + '-judge' + str(entry['judge_retries'])
                    else:
                        run = run_path(root, document, entry)
                        entry['run'] = str(run)
                        name = entry['id'] + '-' + str(entry['retries'])
                    log_path = path.parent / 'logs' / (name + '.log')
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    entry['log'] = str(log_path)
                    log = log_path.open('ab')
                    if collecting:
                        command = [sys.executable, str(root / 'tools/abench.py'), 'recover', '--run', str(run),
                                   '--hidden-key-file', hidden_key_file(runner_options)]
                        command += ['--gpus', ','.join(assigned)] if assigned else []
                    elif judge_again:
                        command = [sys.executable, str(root / 'tools/abench.py'), 'judge', '--run', str(run),
                                   '--hidden-key-file', hidden_key_file(runner_options)]
                        command += ['--gpus', ','.join(assigned)] if assigned else []
                    else:
                        command = [sys.executable, str(root / 'tools/sandbox_runner.py'), '--case', entry['case'], '--agent', entry['agent'],
                                   '--run-id', run.name, '--result-root', str(root / 'runs'), '--attempt', str(entry['attempt']),
                                   '--suite', document['suite']]
                        if entry.get('model'):
                            command += ['--model', entry['model']]
                        if assigned:
                            command += ['--gpus', ','.join(assigned)]
                        if allow_nonreference:
                            command += ['--allow-nonreference-gpu']
                        if allow_shared:
                            command += ['--allow-shared-gpu']
                        command += runner_options or []
                        if option_value(command, '--hidden-key-file') is None and (Path.home() / '.abench/hidden.key').is_file():
                            command += ['--hidden-key-file', str(Path.home() / '.abench/hidden.key')]
                    entry.update(state='running', action='collect' if collecting else 'judge' if judge_again else 'run',
                                 gpus=assigned, started_at=time.time(), command=command, pid=None, host=here)
                    spent += cost
                    document['committed_gpu_hours'] = spent
                    journal.update(document, [entry])     # durable launch intent before a child can create records
                    # The child runs under this job's lease of its GPUs (none: empty, so an inherited value never counts)
                    # and with the job's provider-tools setting, whatever the current shell exports.
                    from agents.base import PROVIDER_TOOLS_ENV
                    process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                               env={**os.environ, 'ABENCH_HOST_SHARE': str(share),
                                                    GPU_LEASE_ENV: ','.join(assigned or []),
                                                    PROVIDER_TOOLS_ENV: provider_tools_env(document)})
                except Exception as error:
                    # Starting this entry failed (its endpoint, records, log or process): confine it to this entry.
                    if log is not None:
                        log.close()
                    if entry['id'] in pool.leases:
                        pool.release(entry['id'])
                    if entry['state'] == 'running':      # launch intent was recorded: undo its committed GPU hours
                        spent -= cost
                        document['committed_gpu_hours'] = spent
                    _scheduler_error(entry, error)
                    changed.append(entry)
                    continue
                entry.update(state='running', action='collect' if collecting else 'judge' if judge_again else 'run', gpus=assigned,
                             started_at=time.time(), command=command, pid=process.pid)
                active[entry['id']] = (process, log, entry)
                journal.update(document, [entry])
            if changed:
                journal.update(document, changed)
            if not active:
                if cooldowns:
                    document['waiting_for_provider_until'] = min(cooldowns)
                    journal.update(document)
                    time.sleep(min(.2, max(0, min(cooldowns) - time.time())))
                    continue
                if inventory_error and gpu_query_failures < GPU_QUERY_ATTEMPTS:
                    time.sleep(GPU_QUERY_RETRY_SECONDS)     # nothing runs: query the GPUs again before stopping
                    continue
                if any(e['state'] in ('pending', 'rejudge', 'recollect') for e in document['entries']):
                    # Nothing could start: GPUs are busy or leased by another ABench job. Leave durable
                    # pending work for resume.
                    document['waiting_for_resources'] = True
                    if inventory_error:
                        document['gpu_inventory_error'] = inventory_error
                break
            time.sleep(.2)
    except BaseException:
        for process, log, entry in active.values():
            process.terminate()
        for key, (process, log, entry) in active.items():
            try:
                process.wait(timeout=180)      # time for the child's shielded Docker cleanup
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
            pool.release(key)
            entry['state'] = 'recollect' if entry.get('action') == 'collect' else 'rejudge' if entry.get('action') == 'judge' else 'pending'
            if entry['state'] == 'pending':
                # A session that already wrote agent_run.json keeps its outcome (judged again, never restarted),
                # except a transient provider failure, which is retried as in _finish_entry.
                try:
                    record, evaluation = _run_records(Path(entry['run']))
                    if record is not None:
                        state, kind = finished_state(Path(entry['run']), record, evaluation)
                        entry['error_type'] = kind
                        if kind in RETRYABLE and entry['retries'] < retries:
                            entry.update(retries=entry['retries'] + 1, state='pending')
                            _cooldown(document, entry)
                        else:
                            entry['state'] = after_judging(entry, state, retries)
                except Exception as error:          # never let one unreadable record stop the others' cleanup
                    _scheduler_error(entry, error)
        raise
    finally:
        # A failure preparing a log or command can occur after acquire(), before active owns the lease.
        for key in list(pool.leases):
            pool.release(key)
        signal.signal(signal.SIGTERM, previous_term)
        if hangup:
            signal.signal(signal.SIGHUP, signal.SIG_DFL if previous_hup is None else previous_hup)
        document['updated_at'] = time.time()
        journal.checkpoint(document)
        job_lock.close()
    return document


def report(document: dict) -> dict:
    from agents import get_agent
    groups = {k: defaultdict(lambda: {'verdicts': Counter(), 'results': []})
              for k in ('category', 'difficulty_resources', 'area', 'harness_model')}
    for entry in document['entries']:
        evaluation = Path(entry.get('run', '')) / 'evaluation.json'
        result = json.loads(evaluation.read_text()) if evaluation.is_file() else {}
        verdict = result.get('verdict', entry['state'])
        cat = entry['catalog']
        # What model_label adds after the configuration's name (+custom, +provider-tools) keeps such runs apart
        name = entry.get('model') or get_agent(entry['agent']).default_model or ''
        filed = model_label(document, entry) or ''
        suffix = filed[len(name):] if filed.startswith(name) else ''
        keys = {'category': cat.get('category') or 'unknown',
                'difficulty_resources': cat['difficulty'] + '/' + cat['resource_tier'], 'area': cat['area'],
                'harness_model': entry['agent'] + '/' + (entry.get('model') or 'default') + suffix}
        for axis, key in keys.items():
            group = groups[axis][key]
            group['verdicts'][verdict] += 1
            primary = result.get('primary') or {}
            metric = primary.get('metric')
            metrics = result.get('metrics') or {}
            baseline_metrics = (result.get('baseline') or {}).get('metrics') or {}
            score, base = metrics.get(metric), baseline_metrics.get(metric)
            relative = (score / base if primary.get('goal') == 'max' else base / score) if score and base else None
            group['results'].append({'case': entry['case'], 'run': entry.get('run'), 'primary': primary,
                                     'data_identity': result.get('data_identity'),
                                     'primary_ci95': result.get('primary_ci95'), 'relative_to_baseline': relative,
                                     'metrics': result.get('metrics'), 'aggregate': result.get('aggregate'),
                                     'baseline': result.get('baseline'), 'scorable': result.get('scorable', False),
                                     'gpus': {'agent': [g.get('name') for g in (result.get('agent_hardware') or {}).get('gpus') or []],
                                              'judge': [g.get('name') for g in result.get('judge_gpu_inventory') or [] if g]}})
    return {'suite': document['suite'], 'status': dict(Counter(e['state'] for e in document['entries'])),
            'groups': groups, 'estimate': document.get('estimate'),
            'skipped': [{'case': e['case'], 'reason': e['skip_reason']} for e in document['entries'] if e['state'] == 'skipped']}
