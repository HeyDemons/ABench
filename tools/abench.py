#!/usr/bin/env python3
"""ABench command line: Docker runs, calibration and durable jobs."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import secrets
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from catalog import ROOT, catalog_errors, distribution, freeze_suite, load_catalog, select_cases, suite_cases, suite_definition
import jobs


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def call(tool: str, arguments: list[str], root: Path = ROOT, env: dict | None = None) -> int:
    return subprocess.call([sys.executable, str(root / 'tools' / tool), *arguments], cwd=root, env=env)


def load_env(path: Path = ROOT / '.env') -> list[str]:
    """Set the operator's NAME=value lines from `.env` (template: .env.example) that the shell has not already set,
    so that subcommands and their child processes inherit them. Values are literal (no variable expansion or inline
    comments); empty values are skipped. Errors name the line, never its value."""
    if not path.exists():
        return []
    loaded = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        name, sep, value = line.removeprefix('export ').partition('=')
        name, value = name.strip(), value.strip()
        if not sep or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
            raise ValueError(f'{path}:{number}: expected NAME=value')
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        if value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def add_filters(parser):
    parser.add_argument('--suite', default='all')
    for name in ('category', 'difficulty', 'resources', 'area', 'type', 'subset', 'cases'):
        parser.add_argument('--' + name, help='comma-separated values')


def selected(args):
    """Filter the suite's members, then check only the chosen cases against their frozen identity."""
    members = {f['id'] for f in suite_definition(args.suite)[0]}
    rows = [r for r in load_catalog() if r['id'] in members]
    chosen = select_cases(rows, **vars(args))
    return suite_cases(args.suite, rows=rows, only={r['id'] for r in chosen})


PAPER_INDEX_MIN_PAPERS = 100_000      # an arXiv snapshot has millions; a handful of papers is a test index


def paper_index_check(path: str | None = None) -> dict:
    """Whether the offline paper search that task statements offer will work: the index the runner would mount
    (--papers-index, else ABENCH_PAPERS_INDEX, else ~/.abench/papers/current.sqlite) exists, opens read-only,
    answers a full-text query and covers an arXiv snapshot rather than a test sample."""
    import sqlite3
    from agents.workspace import DEFAULT_PAPER_INDEX, paper_index_info
    source = 'argument' if path else 'environment' if os.environ.get('ABENCH_PAPERS_INDEX') else 'default'
    p = Path(path or os.environ.get('ABENCH_PAPERS_INDEX') or DEFAULT_PAPER_INDEX).expanduser()
    check = {'path': str(p), 'source': source}
    if not p.is_file():
        return {**check, 'passed': False, 'detail': "no paper index: agents' offline paper search fails; build one "
                '(tools/paper_search/README.md) or set ABENCH_PAPERS_INDEX'}
    try:
        info = paper_index_info(str(p))
        con = sqlite3.connect(f'file:{p.resolve()}?mode=ro', uri=True)
        try:
            con.execute("SELECT rowid FROM papers_fts WHERE papers_fts MATCH 'learning' LIMIT 1").fetchall()
        finally:
            con.close()
    except sqlite3.Error as error:
        return {**check, 'passed': False, 'detail': f'unreadable paper index: {error}'}
    papers = int(info.get('papers') or 0)
    check.update(passed=papers >= PAPER_INDEX_MIN_PAPERS, papers=papers, cutoff=info.get('cutoff'),
                 snapshot_sha256=info.get('snapshot_sha256'))
    if not check['passed']:
        check['detail'] = f'only {papers} papers: a test index, not an arXiv metadata snapshot'
    return check


def doctor() -> int:
    checks = {'python': sys.version.split()[0], 'dependencies': {n: importlib.util.find_spec(n) is not None for n in ('numpy', 'yaml')},
              'key_file': str(Path.home() / '.abench/hidden.key'),
              'key_present': (Path.home() / '.abench/hidden.key').is_file(),
              'paper_index': paper_index_check()}
    try:
        r = subprocess.run(['docker', 'info', '--format', '{{json .}}'], check=True, capture_output=True, text=True, timeout=20)
        info = json.loads(r.stdout)
        checks['docker'] = {'available': True, 'version': info.get('ServerVersion'), 'platform': info.get('OSType', 'linux') + '/' +
                            {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(info.get('Architecture'), info.get('Architecture', 'unknown')),
                            'rootless': any('rootless' in s for s in info.get('SecurityOptions', [])),
                            'desktop': 'docker desktop' in str(info.get('OperatingSystem', '')).lower(),
                            'runtimes': list((info.get('Runtimes') or {}).keys()),
                            'resources_enforced': all(info.get(key) for key in ('MemoryLimit','CpuCfsQuota','PidsLimit')) and
                                (not any('rootless' in value for value in info.get('SecurityOptions',[])) or
                                 info.get('CgroupDriver') == 'systemd' and str(info.get('CgroupVersion')) == '2')}
        from container_policy import gpu_mode, gpu_options
        mode = gpu_mode(info)
        checks['gpu_access'] = {'mode': mode,
                                'source': 'environment' if os.environ.get('ABENCH_GPU_MODE') not in (None, '', 'auto') else 'docker_discovery',
                                'suggested_command': 'docker run --rm --network none ' +
                                    ('--device nvidia.com/gpu=<idle-id>' if mode == 'cdi' else '--gpus device=<idle-id>') +
                                    ' <profile-image> nvidia-smi',
                                'probe_policy': 'only probe a GPU with no active compute users'}
        from images import resolve_image
        try:
            image = resolve_image('abench', allow_unlocked=True)
            probe = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--user', '1000:1000', '--cap-drop', 'ALL',
                                    '--security-opt', 'no-new-privileges', image, 'python3', '-c',
                                    'import socket; print(socket.if_nameindex())'], capture_output=True, text=True, timeout=60)
            checks['network_none'] = {'passed': probe.returncode == 0, 'output': probe.stdout.strip(), 'detail': probe.stderr[-600:]}
        except (ValueError, RuntimeError, subprocess.SubprocessError) as e:
            checks['network_none'] = {'passed': False, 'detail': str(e)}
        # Run real transport/cgroup/GPU probes when a locally built or locked image exists.
        try:
            from runtime.probe import probe
            checks['runtime_probe'] = probe(resolve_image('abench', allow_unlocked=True))
        except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
            checks['runtime_probe'] = {'passed': False, 'detail': str(error)}
        lock_check = subprocess.run([sys.executable, str(ROOT / 'tools/images.py'), 'verify'], capture_output=True, text=True, timeout=30)
        checks['image_lock'] = {'passed': lock_check.returncode == 0, 'detail': (lock_check.stdout + lock_check.stderr)[-2000:]}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        checks['docker'] = {'available': False, 'detail': str(e)}
    inventory = jobs.gpu_inventory()
    checks['gpus'] = inventory
    idle = next((gpu for gpu in inventory if gpu['idle']), None)
    if checks['docker']['available'] and idle:
        try:
            from images import resolve_image
            image = resolve_image('abench', allow_unlocked=True)
            gpu_args = gpu_options([idle['index']], info)
            r = subprocess.run(['docker', 'run', '--rm', '--network', 'none', *gpu_args, image,
                                'nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
            checks['gpu_runtime'] = {'mode': checks['gpu_access']['mode'], 'passed': r.returncode == 0 and idle['uuid'] in r.stdout,
                                     'selected': idle['index'], 'output': r.stdout.strip(), 'detail': r.stderr[-1000:]}
        except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
            checks['gpu_runtime'] = {'passed': False, 'detail': str(error)}
    else:
        checks['gpu_runtime'] = {'mode': checks.get('gpu_access', {}).get('mode'), 'skipped': 'no idle GPU or Docker unavailable'}
    supported = []
    skipped = []
    for row in load_catalog():
        reason = jobs.skip_reason(row, inventory)
        (skipped if reason else supported).append({'case': row['id'], 'reason': reason} if reason else row['id'])
    checks['supported_cases'] = supported
    checks['skipped_cases'] = skipped
    checks['resource_tiers'] = sorted({r['resource_tier'] for r in load_catalog() if r['id'] in supported})
    from strictness import policy_name, strict
    checks['lock_policy'] = policy_name()        # development: the image lock is reported, not required
    checks['ready_for_scoring'] = bool(checks['docker']['available'] and (checks.get('image_lock', {}).get('passed') or not strict())
                                      and checks.get('network_none', {}).get('passed') and checks['paper_index']['passed'])
    emit(checks)
    return 0 if checks['docker']['available'] and all(checks['dependencies'].values()) else 1


def rejudge_archive_root() -> Path:
    """Host-side archive of evaluations replaced by `abench judge --rejudge` (never inside a run directory, where a
    re-judged record must look like a normal run's): $ABENCH_REJUDGE_ARCHIVE, default ~/.abench/rejudge-archive."""
    return Path(os.environ.get('ABENCH_REJUDGE_ARCHIVE') or Path.home() / '.abench/rejudge-archive').expanduser()


def archive_rejudged(run: Path, record: dict, previous: dict, evaluation: dict, reason: str) -> dict:
    """Replace a run's final evaluation.json by its re-judged record, keeping the previous one in the host-side
    archive: <root>/<case>/<run id>/evaluation-<n>.json (private, 0600) and a line of index.jsonl with the reason, the
    time and both verdicts. The previous record is copied (the archive may be on another filesystem) before the new
    one replaces it atomically, so evaluation.json never goes missing and a failed copy changes nothing in the run."""
    import hashlib
    from agents.lifecycle import atomic_json, host_name
    out = run / 'evaluation.json'
    current = out.read_bytes()
    if json.loads(current) != previous:
        raise ValueError('evaluation record changed during judging')
    case, run_id = record.get('case_id') or record.get('case'), record.get('run_id') or run.name
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', str(part or '')) for part in (case, run_id)):
        raise ValueError(f'cannot archive the evaluation of case {case!r}, run {run_id!r}')
    directory = rejudge_archive_root() / case / run_id
    for level in (directory.parent.parent, directory.parent, directory):
        level.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = f'evaluation-{len(list(directory.glob("evaluation-*.json"))) + 1}.json'
    archived = directory / name
    descriptor = os.open(archived, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(current)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(out, evaluation)
    except BaseException:
        try:
            kept = out.read_bytes() == current
        except OSError:
            kept = False
        if kept:                                  # the run keeps its previous evaluation: nothing is archived
            archived.unlink(missing_ok=True)      # (once replaced, e.g. Ctrl-C just after, the copy is its only one)
        raise
    line = {'archived_at': time.time(), 'record': name, 'reason': reason, 'run': str(run), 'case_id': case,
            'run_id': run_id, 'previous_verdict': previous.get('verdict'), 'previous_scorable': previous.get('scorable'),
            'previous_sha256': hashlib.sha256(current).hexdigest(), 'verdict': evaluation.get('verdict'),
            'host': host_name()}
    descriptor = os.open(directory / 'index.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(line, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return line


def judge_run(argv: list[str], *, locked: bool = False, by: str = 'abench judge') -> int:
    """Complete deferred judging, or judge again after the infrastructure failed judging, while preserving
    immutable final records and original agent restrictions. Judging holds the run lock, as the runner does, so that
    a live judge is never reaped (agents.recovery.reap_orphan); locked=True: the caller (abench recover) holds it.
    Every attempt on a run directory (one with agent_run.json), refused or failed ones included, is recorded in its
    judge_log.jsonl (by: who judges), and the evaluation.json it writes names its entry."""
    ap = argparse.ArgumentParser(prog='abench judge')
    ap.add_argument('--run', required=True)
    ap.add_argument('--hidden-key-file', default=str(Path.home() / '.abench/hidden.key'))
    ap.add_argument('--backend', choices=('docker', 'host'))
    ap.add_argument('--gpus')
    ap.add_argument('--image')
    ap.add_argument('--rejudge', metavar='REASON',
                    help='judge a final evaluation again (e.g. after a judge rule changed): the new evaluation.json is '
                         'a normal record, and the previous one moves to the host-side archive (ABENCH_REJUDGE_ARCHIVE, '
                         'default ~/.abench/rejudge-archive/CASE/RUN_ID/) with the reason. A failed re-judge keeps the '
                         'previous evaluation in place and exits with status 2')
    args = ap.parse_args(argv)
    run = Path(args.run).expanduser().resolve()
    if not locked:
        if not run.is_dir():
            raise ValueError(f'run directory not found: {run}')
        from contextlib import ExitStack
        from agents.recovery import run_lock
        with ExitStack() as held:
            try:
                held.enter_context(run_lock(run))
            except BlockingIOError:
                raise ValueError(f'{run} is in use: its run lock is held by its runner, a recovery or another judge; '
                                 'wait for it or stop it first') from None
            return judge_run(argv, locked=True, by=by)
    from judge_log import NoAttempt, start_attempt
    # The start line is written before anything can fail; a directory that is not a run gets no log, and a log that
    # cannot be written never stops judging (start_attempt warns).
    log = (start_attempt(run, by=by, backend=args.backend, gpus=args.gpus, rejudge=args.rejudge)
           if (run / 'agent_run.json').is_file() and not (run / 'agent_run.json').is_symlink() else NoAttempt())
    with log:
        return _judge_locked(args, run, log)


def _judge_locked(args, run: Path, log) -> int:
    """judge_run once the run lock is held; log: its judge_log.JudgeAttempt (or NoAttempt)."""
    out = run / 'evaluation.json'
    previous = archive = None
    rejudging = False
    if out.is_symlink():
        raise ValueError('evaluation record must not be a symlink')
    if out.exists():
        from agents.errors import retryable_judge_failure
        import hashlib
        raw = out.read_bytes()
        previous = json.loads(raw)
        log.note(previous_evaluation={'sha256': hashlib.sha256(raw).hexdigest(), 'verdict': previous.get('verdict'),
                                      'judge_attempt': (previous.get('judge_attempt') or {}).get('id')})
        if previous.get('verdict') == 'not_evaluated':
            archive = run / 'evaluation.deferred.json'
        elif retryable_judge_failure(previous):
            # Judging failed on the infrastructure: judge the collected submission again, keeping the failure.
            archive = run / f'evaluation.judge-error-{len(list(run.glob("evaluation.judge-error-*.json"))) + 1}.json'
        elif args.rejudge:
            rejudging = True        # the final record moves to the host-side archive (archive_rejudged)
        else:
            raise ValueError(f'evaluation record already exists and is immutable: {out}')
        if archive is not None and (archive.exists() or archive.is_symlink()):
            raise ValueError(f'evaluation archive already exists: {archive}')
        if archive is not None:
            log.note(archives_previous_as=archive.name)
    agent_path = run / 'agent_run.json'
    if agent_path.is_symlink() or not agent_path.is_file():
        raise ValueError('agent_run.json must be a regular file')
    record = json.loads(agent_path.read_text())
    log.case = record.get('case_id') or record.get('case')
    log.note(case_id=log.case, run_id=record.get('run_id') or run.name)
    mode = record.get('run_mode')
    if mode not in ('benchmark', 'smoke'):
        raise ValueError('agent record has no supported run_mode')
    import oj_eval
    from agents.scoring import apply_agent_attestation
    from sandbox_runner import sha256_file, validate_hidden_key
    submission = run / 'submission'
    expected = (record.get('submission') or {}).get('tree_sha256')
    if not expected or expected != oj_eval.tree_hash(submission):
        raise ValueError('collected submission differs from agent_run.json tree hash')
    from catalog import check_run_lock
    drift = []
    contract = check_run_lock(record, drift=drift)
    sandbox = record.get('sandbox') or {}
    backend = args.backend or sandbox.get('backend') or ('docker' if record.get('isolation') == 'container' else 'host')
    if backend == 'host' and mode != 'smoke':
        raise ValueError('host judging requires the original run to be smoke')
    gpus = args.gpus if args.gpus is not None else sandbox.get('allocated_gpus')
    from judge_log import gpu_list
    log.note(backend=backend, gpus=gpu_list(gpus), run_mode=mode)        # as resolved from the run's record
    from jobs import gpu_lease
    from runtime.cleanup import sigterm_interrupts
    from agents.recovery import judging_started, note_judging
    # The judge containers carry the run's owner label; attempt.json records this judging (and its judge log entry)
    # until it ends.
    owner = sandbox.get('run_label') if backend == 'docker' else None
    judging = dict(judging_started(owner), **({'judge_attempt': log.id} if log.id else {})) if owner else None
    try:
        if judging:
            note_judging(run, judging)
        key = validate_hidden_key(args.hidden_key_file) if mode == 'benchmark' else None   # SystemExit when unusable
        # The GPUs the judge containers get are leased like a job's (jobs.gpu_lease) until they are removed.
        with gpu_lease(gpus), sigterm_interrupts():   # jobs stop a re-judge with SIGTERM; its containers are still removed
            evaluation = oj_eval.evaluate(record.get('case_id') or record.get('case'), submission, key, mode,
                                          backend=backend, gpus=gpus, image=args.image,
                                          run_id=record.get('run_id') or run.name, oj=contract, owner=owner,
                                          outputs=log.outputs)
    except (Exception, SystemExit) as error:
        if not args.rejudge:
            raise
        # Status 2, unlike 1 (judged, with a verdict other than evaluated); evaluation.json and the run's other files
        # stay byte for byte, and only its judge log gains the attempt (and judge_outputs-<attempt>.json if a stage ran).
        raise RuntimeError(f're-judge failed; the run keeps its evaluation: {type(error).__name__}: {error}') from error
    finally:
        if judging:
            note_judging(run, dict(judging, finished_at=time.time()))
    if drift:
        evaluation['contract_drift'] = drift
    from agents.runner import name_collection_rejection
    name_collection_rejection(evaluation, record)
    apply_agent_attestation(evaluation, record, run=run)
    evaluation['agent_run_sha256'] = sha256_file(agent_path)
    log.link(evaluation)                    # judge_attempt, and judge_outputs if a stage ran
    text = json.dumps(evaluation, ensure_ascii=False, indent=2) + '\n'
    if rejudging:
        # A normal-looking record in the run (hard rule 4); the replaced one is kept outside it.
        line = archive_rejudged(run, record, previous, evaluation, args.rejudge)
        log.recorded(out, evaluation)
        log.note(archived_previous={'record': line['record'], 'host': line['host'],
                                    'directory': str(rejudge_archive_root() / line['case_id'] / line['run_id'])})
        emit(evaluation)
        return 0 if evaluation.get('verdict') in ('evaluated', 'judge_pending', 'smoke_unscored') else 1
    if previous is not None:
        # Preserve the placeholder or failed judging, and never overwrite an existing archive or final evaluation.
        if json.loads(out.read_text()) != previous:
            raise ValueError('evaluation record changed during judging')
        os.link(out, archive)
        out.unlink()
    with out.open('x', encoding='utf-8') as target:
        target.write(text)
    log.recorded(out, evaluation)
    emit(evaluation)
    return 0 if evaluation.get('verdict') in ('evaluated', 'judge_pending', 'smoke_unscored') else 1


def calibrate(argv: list[str]) -> int:
    """Optional shortcut: the oracle runs the case's reference submission with this checkout's code and the data
    already frozen in it, and the judge evaluates it. Nothing is copied or prepared; the key is passed by path."""
    ap = argparse.ArgumentParser(prog='abench calibrate')
    ap.add_argument('case')
    ap.add_argument('--hidden-key-file', default=str(Path.home() / '.abench/hidden.key'))
    ap.add_argument('--run-id')
    ap.add_argument('--gpus')
    ap.add_argument('--device')
    ap.add_argument('--backend', choices=('docker', 'host'), default='docker')
    ap.add_argument('--allow-nonreference-gpu', action='store_true')
    ap.add_argument('--allow-shared-gpu', action='store_true', help='unscored Budget validation on a sufficiently free low-load GPU')
    ap.add_argument('--image')
    if any(a.split('=')[0] in ('--data', '--rows', '--allow-unverified') for a in argv):
        ap.error('calibrate no longer prepares data; freeze it in this checkout with tools/prepare/run.py first')
    args = ap.parse_args(argv)
    row = next((r for r in load_catalog() if r['id'] == args.case), None)
    if row is None:
        ap.error('unknown case')
    if row['resources']['budget_tier'] == 'pro':
        ap.error('Pro calibration needs the audit workflow on an exclusive 4 x H100 node')
    data = row['oj'].get('data') or {}
    if not re.fullmatch(r'[0-9a-f]{64}', str((data.get('hidden') or {}).get('sha256_plain', ''))):
        ap.error(f'{args.case} has no frozen data in this checkout; prepare it first: python3 tools/prepare/run.py '
                 f'--case {args.case} --raw-dir RAW '
                 '--key-file KEY (or ABENCH_ALLOW_SYNTHETIC=1 ... --synthetic N for an unscored plumbing check)')
    key = Path(args.hidden_key_file).expanduser().resolve()
    if not key.is_file():
        ap.error(f'hidden key not found: {key}; pass the key the data was frozen with')
    run_id = args.run_id or 'ojcal-' + time.strftime('%Y%m%d-%H%M%S-') + secrets.token_hex(3)
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env[name] = str(row['resources']['cpus'])
    if args.image:
        env['ABENCH_JUDGE_IMAGE'] = args.image
    if data.get('synthetic'):
        # Data frozen with --synthetic is an explicit plumbing check; the judge records it as never scorable.
        env['ABENCH_ALLOW_SYNTHETIC'] = '1'
    config_path = ROOT / 'sandbox/calibration/cases.yaml'
    import yaml
    config = (yaml.safe_load(config_path.read_text()) or {}).get(args.case) or {}
    validation_device = args.device or config.get('device') or row['oj'].get('judge',{}).get('device','cpu')
    if validation_device == 'cpu' and int(row['resources']['gpus']):
        env['ABENCH_CALIBRATION_CPU'] = '1'
        env['ABENCH_JUDGE_DEVICE'] = 'cpu'
    command = ['--case', args.case, '--agent', 'oracle', '--backend', args.backend, '--hidden-key-file', str(key),
               '--result-root', str(ROOT / 'runs'), '--run-id', run_id, '--network', 'none', '--device',
               validation_device]
    if args.gpus:
        command += ['--gpus', args.gpus]
    if args.allow_nonreference_gpu:
        command += ['--allow-nonreference-gpu']
    if args.allow_shared_gpu:
        command += ['--allow-shared-gpu']
    if args.image:
        command += ['--image', args.image]
    if args.backend == 'host':
        command += ['--smoke']
    from agents import run_dir
    print(json.dumps({'run': str(run_dir(ROOT / 'runs', 'oracle', None, args.case, run_id)), 'synthetic_data': bool(data.get('synthetic'))}), flush=True)
    return call('sandbox_runner.py', command, env=env)


def prepare_command(argv: list[str]) -> int:
    """Download, freeze, calibrate and activate the selected cases (tools/prepare/batch.py)."""
    sys.path.insert(0, str(ROOT / 'tools' / 'prepare'))
    import batch
    ap = argparse.ArgumentParser(prog='abench prepare', description=batch.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_filters(ap)
    ap.add_argument('--raw-root', required=True, help='raw files go to RAW_ROOT/<case>/')
    ap.add_argument('--hidden-key-file', default=str(Path.home() / '.abench/hidden.key'))
    ap.add_argument('--steps', default=','.join(batch.STEPS), help='comma-separated subset of ' + ','.join(batch.STEPS))
    ap.add_argument('--gpus', help='comma-separated GPUs for calibrating GPU cases, one case per GPU at a time')
    ap.add_argument('--jobs', type=int, default=4, help='cases downloaded and frozen at a time (default 4)')
    ap.add_argument('--allow-nonreference-gpu', action='store_true')
    ap.add_argument('--allow-unverified', action='store_true', help='passed to tools/prepare/run.py')
    ap.add_argument('--run-id', default='ojcal-prepare', help='calibration run id')
    args = ap.parse_args(argv)
    steps = [s for s in args.steps.split(',') if s]
    if unknown := set(steps) - set(batch.STEPS):
        ap.error('unknown steps: ' + ', '.join(sorted(unknown)))
    key = Path(args.hidden_key_file).expanduser()
    if {'freeze', 'calibrate'} & set(steps) and not key.is_file():
        ap.error(f'no key at {key}; create one with: python3 tools/hidden_store.py keygen {key}')
    rows, suite = selected(args)
    results = batch.prepare(rows, Path(args.raw_root).expanduser().resolve(), key, steps, gpus=args.gpus,
                            nonreference=args.allow_nonreference_gpu, allow_unverified=args.allow_unverified,
                            run_id=args.run_id, log=lambda line: print(line, file=sys.stderr, flush=True), jobs=args.jobs)
    emit({'suite': suite, 'status': dict(Counter(r['status'] for r in results)),
          'needs_operator': {r['case']: r['reason'] for r in results if r['status'] != 'done'}, 'cases': results})
    return int(any(r['status'] != 'done' for r in results))


JOB_FAILURE_STATES = ('failed', 'scheduler_error')      # entry states that make `abench jobs` exit with 1


def jobs_command(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog='abench jobs', epilog='Exit status 1 when an entry ends as ' +
                                 ' or '.join(JOB_FAILURE_STATES) + '; otherwise 0, e.g. with completed, skipped, '
                                 'awaiting_judge, provider_error, judge_failed or pending entries.')
    sub = ap.add_subparsers(dest='action', required=True)
    run = sub.add_parser('run')
    add_filters(run)
    run.add_argument('--agent', action='append', default=[])
    run.add_argument('--model', action='append', default=[])
    run.add_argument('--attempts', type=int, default=1)
    run.add_argument('-n', '--n-concurrent', type=int, default=1)
    run.add_argument('--max-gpu-hours', type=float)
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--allow-nonreference-gpu', action='store_true')
    run.add_argument('--allow-shared-gpu', action='store_true', help='unscored Budget validation; Pro remains exclusive')
    run.add_argument('--order', choices=('category', 'resources', 'case', 'input'), default='category')
    run.add_argument('--job-id')
    run.add_argument('--retries', type=int, default=1)
    run.add_argument('--provider-concurrency', type=int, default=1)
    for action in ('resume', 'status', 'report'):
        p = sub.add_parser(action)
        p.add_argument('job')
        if action == 'resume':
            p.add_argument('-n', '--n-concurrent', type=int)
            p.add_argument('--provider-concurrency', type=int)
            p.add_argument('--allow-shared-gpu', action='store_true', default=None)
            p.add_argument('--allow-nonreference-gpu', action='store_true', default=None)
            p.add_argument('--retry-skipped', action='store_true',
                           help="check entries skipped for this machine's hardware or GPU options again (by default "
                                'they stay skipped, since their case may have run in another job meanwhile); entries '
                                'skipped for a missing credential or the GPU-hour cap are always checked again')
    args, extra = ap.parse_known_args(argv)
    if args.action == 'run':
        rows, suite = selected(args)
        agents = [s for v in (args.agent or ['claude']) for s in v.split(',')]
        models = [s for v in args.model for s in v.split(',')] or [None]
        from agents import get_agent
        from agents.models import resolve
        pairs, incompatible = [], []
        for agent_name in agents:
            adapter = get_agent(agent_name)
            for model in models:
                try:
                    for row in rows:
                        adapter.options(resolve(adapter, model, oj=row['oj']))   # protocol, parameters, effort
                    pairs.append((agent_name, model))
                except ValueError as error:
                    # A harness × model matrix keeps the combinations whose protocol the harness speaks.
                    incompatible.append({'agent': agent_name, 'model': model, 'reason': str(error)})
        if not pairs:
            ap.error('no runnable harness/model combination: ' + '; '.join(x['reason'] for x in incompatible))
        scheduler_info = jobs.scheduler_docker_info(extra) if not args.dry_run else None
        daemon_cpus = ((scheduler_info or {}).get('raw') or {}).get('NCPU')
        doc = jobs.plan(rows, agents, models, args.attempts, allow_nonreference=args.allow_nonreference_gpu,
                        order=args.order, allow_shared=args.allow_shared_gpu, pairs=pairs, cpu_count=daemon_cpus)
        doc['skipped_combinations'] = incompatible
        from agents.base import provider_tools_allowed
        # ABENCH_ALLOW_PROVIDER_TOOLS is read once, here: the job's runs, its resumes and its run paths follow the document
        if provider_tools_allowed():
            doc['provider_tools'] = 'allowed'
        doc.update(id=args.job_id or time.strftime('%Y%m%d-%H%M%S-') + secrets.token_hex(3), suite=suite,
                   created_at=time.time(), runner_options=extra, allow_nonreference_gpu=args.allow_nonreference_gpu,
                   allow_shared_gpu=args.allow_shared_gpu, max_gpu_hours=args.max_gpu_hours, retries=args.retries, n_concurrent=args.n_concurrent, provider_concurrency=args.provider_concurrency)
        if args.dry_run:
            emit(doc)
            return 0
        path = ROOT / 'jobs' / doc['id'] / 'job.json'
        if path.exists():
            ap.error('job already exists; use jobs resume')
        jobs.save(path, doc)
        doc = jobs.execute(doc, path, concurrency=args.n_concurrent, max_gpu_hours=args.max_gpu_hours,
                           retries=args.retries, runner_options=extra, allow_nonreference=args.allow_nonreference_gpu,
                           allow_shared=args.allow_shared_gpu, provider_concurrency=args.provider_concurrency)
    else:
        if extra:          # runner options belong to `jobs run`; resume reuses the ones the job recorded
            ap.error(f'unexpected options for jobs {args.action}: ' + ' '.join(extra))
        path = Path(args.job)
        if not path.is_file():
            path = ROOT / 'jobs' / args.job / 'job.json'
        doc = jobs.load(path)
        if args.action == 'resume':
            suite_cases(doc['suite'], only={e['case'] for e in doc['entries']})
            from agents.base import PROVIDER_TOOLS_ENV, provider_tools_allowed
            if provider_tools_allowed() != (doc.get('provider_tools') == 'allowed'):
                print(f"note: {PROVIDER_TOOLS_ENV} is ignored on resume; job {doc['id']} runs with provider-side tools "
                      f"{'on' if doc.get('provider_tools') == 'allowed' else 'off'}, as it was created", file=sys.stderr)
            if args.allow_shared_gpu is not None:
                doc['allow_shared_gpu'] = args.allow_shared_gpu
            if args.allow_nonreference_gpu is not None:
                doc['allow_nonreference_gpu'] = args.allow_nonreference_gpu
            kept = [e for e in doc['entries'] if e['state'] == 'skipped' and not jobs.transient_skip(e)]
            if kept and not args.retry_skipped:
                by_reason = defaultdict(list)
                for e in kept:
                    by_reason[e.get('skip_reason') or 'no reason recorded'].append(e['case'])
                print(f"note: {len(kept)} skipped entr{'y stays' if len(kept) == 1 else 'ies stay'} skipped, since "
                      f"{'its case' if len(kept) == 1 else 'their cases'} may have run in another job meanwhile ("
                      + '; '.join(f"{reason}: {', '.join(sorted(set(cases)))}" for reason, cases in by_reason.items())
                      + f"); `abench jobs resume {args.job} --retry-skipped` checks {'it' if len(kept) == 1 else 'them'} "
                      'again', file=sys.stderr)
            doc = jobs.execute(doc, path, concurrency=args.n_concurrent or doc.get('n_concurrent', 1), max_gpu_hours=doc.get('max_gpu_hours'),
                               retries=doc.get('retries', 1), runner_options=doc.get('runner_options'),
                               allow_nonreference=doc.get('allow_nonreference_gpu', False), allow_shared=doc.get('allow_shared_gpu', False),
                               provider_concurrency=args.provider_concurrency if args.provider_concurrency is not None else doc.get('provider_concurrency', 1),
                               retry_skipped=args.retry_skipped)
    emit(jobs.report(doc) if args.action == 'report' else {'job': str(path), 'suite': doc['suite'],
         'status': dict(Counter(e['state'] for e in doc['entries'])), 'entries': doc['entries']})
    return int(any(e['state'] in JOB_FAILURE_STATES for e in doc['entries']))


def cases_command(argv: list[str]) -> int:
    """List selected cases using the shared catalog and frozen suite."""
    ap = argparse.ArgumentParser(prog='abench cases')
    ap.add_argument('action', choices=('list',))
    add_filters(ap)
    rows, suite = selected(ap.parse_args(argv))
    for row in rows:
        print('\t'.join(str(row[k]) for k in ('id', 'category', 'difficulty', 'resource_tier', 'area', 'type', 'subset')))
    emit({'suite': suite, 'count': len(rows), 'categories': dict(Counter(r['category'] for r in rows)),
          'distribution': distribution(rows)})
    return 0


def case_command(argv: list[str]) -> int:
    """Check a case and optionally calibrate its frozen data."""
    ap = argparse.ArgumentParser(prog='abench case')
    ap.add_argument('action', choices=('check',))
    ap.add_argument('case')
    ap.add_argument('--no-calibrate', '--skip-calibration', action='store_true', help='only static checks; omit the oracle calibration')
    a = ap.parse_args(argv)
    rows = select_cases(load_catalog(), cases=a.case)
    errors = catalog_errors(rows, check_site=False)
    for tool, options in [('build_standard_cases.py', ['--case', a.case, '--check']),
                          ('validate_task_statement.py', ['--case', a.case, '--strict'])]:
        if call(tool, options):
            errors.append(tool + ' failed')
    prepare = ROOT / 'tools/prepare' / (a.case.lower().replace('-', '_') + '.py')
    if not prepare.is_file():
        errors.append('data preparation module missing')
    from egress_proxy import policy_for_case
    try:
        policy_for_case(rows[0]['oj'], 'claude')
        from container_policy import resources_for
        resources_for(rows[0]['oj'])
    except (ValueError, KeyError, RuntimeError) as e:
        errors.append(str(e))
    emit({'case': a.case, 'errors': errors})
    if errors:
        return 1
    return 0 if a.no_calibrate else calibrate([a.case])


def suites_command(argv: list[str]) -> int:
    """List frozen suites or add one immutable suite version."""
    ap = argparse.ArgumentParser(prog='abench suites', description='Frozen, versioned case suites.')
    ap.add_argument('action', choices=('list', 'freeze'))
    ap.add_argument('name', nargs='?', help='freeze: the new SUITE@MAJOR.MINOR.PATCH, e.g. all@2.0.1')
    ap.add_argument('--cases', help='freeze: comma-separated members (default: all cases for `all`, '
                                    'otherwise the members of the current default version)')
    ap.add_argument('--default', action='store_true', help='freeze: make the new version the default')
    a = ap.parse_args(argv)
    if a.action == 'freeze':
        if not a.name:
            ap.error('freeze needs SUITE@VERSION')
        emit(freeze_suite(a.name, cases=[c for c in (a.cases or '').split(',') if c] or None, default=a.default))
        return 0
    import yaml
    doc = yaml.safe_load((ROOT / 'spec/suites.yaml').read_text())
    emit({'default_versions': doc['default_versions'],
          'suites': {k: len(v['cases']) for k, v in doc['suites'].items()}})
    return 0


def gc_command(argv: list[str]) -> int:
    """Collect Docker objects using the explicit run or stale-object policy."""
    from containers import Docker
    ap = argparse.ArgumentParser(prog='abench gc', description='Remove Docker objects left by ABench runs.')
    ap.add_argument('--run-id', help='every object of this run (agent, sidecar, judge), whatever its state')
    ap.add_argument('--caches', action='store_true', help='also remove unused shared data caches (abench-data-*)')
    ap.add_argument('--min-age-minutes', type=float, default=10,
                    help='without --run-id: only touch stopped objects at least this old (default 10)')
    ap.add_argument('--discard-recovery', action='store_true', help='with --run-id: discard retained stopped collection and private staging')
    a = ap.parse_args(argv)
    if a.discard_recovery and not a.run_id:
        ap.error('--discard-recovery requires --run-id')
    if a.run_id:
        import glob
        from agents.recovery import reap_orphan
        # Each run directory of this run id (runs/<harness>-<model>/<category>/<case>/<run id>; other cases may use
        # the same id) whose attempt records its containers: a live runner refuses (RunnerAlive), the containers of a
        # runner that died are removed and recorded in its attempt.json first. Older records: as before.
        for run in sorted((ROOT / 'runs').glob('*/*/*/' + glob.escape(a.run_id))):
            reap_orphan(run, by='gc')
    from agents.lifecycle import registry_root, read_json
    retained = [read_json(path) for path in registry_root().glob('*.json')]
    matches = [record for record in retained if record.get('run_id') == a.run_id]
    if matches:
        if not a.discard_recovery:
            ap.error('run has retained collection; use recover, or explicitly --discard-recovery')
        from agents.recovery import discard, discard_registered, pending_path, run_lock
        for record in matches:
            with run_lock(record['run']):
                if pending_path(record['run']).is_file():
                    discard(record['run'])
                else:
                    discard_registered(record)
    emit(Docker().gc(a.run_id, caches=a.caches, min_age=a.min_age_minutes * 60))
    return 0


def run_command(rest: list[str]) -> int:
    default_key = Path.home() / '.abench/hidden.key'
    if jobs.option_value(rest, '--hidden-key-file') is None and default_key.is_file():
        rest += ['--hidden-key-file', str(default_key)]
    return call('sandbox_runner.py', rest)


def harnesses_command(rest: list[str]) -> int:
    from agents import HARNESSES, get_agent
    emit([get_agent(name).capabilities() for name in HARNESSES])
    return 0


def recover_command(rest: list[str]) -> int:
    ap = argparse.ArgumentParser(prog='abench recover', description='Resume stopped-container collection without running the agent again.')
    ap.add_argument('--run', required=True)
    ap.add_argument('--hidden-key-file')
    ap.add_argument('--gpus')
    ap.add_argument('--collect-only', action='store_true', help='finalize the original agent record, then judge separately')
    options = ap.parse_args(rest)
    from agents.runner import recover
    return recover(options.run, hidden_key_file=options.hidden_key_file, gpus=options.gpus, collect_only=options.collect_only)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # name -> (handler receiving the remaining arguments, one-line help). Built per call so that handlers resolve at
    # call time, as the former if-chain did.
    commands = {
        'doctor': (lambda rest: doctor(), 'check the host: Docker isolation, GPU access, image locks and the paper index'),
        'images': (lambda rest: call('images.py', rest), 'generate, build, lock, verify or pull task images and harness bundles'),
        'cases': (cases_command, 'list the selected cases of a suite'),
        'case': (case_command, 'check one case and optionally calibrate its frozen data'),
        'suites': (suites_command, 'list frozen suites or freeze a new suite version'),
        'harnesses': (harnesses_command, 'list the pinned harnesses and their capabilities'),
        'prepare': (prepare_command, 'download, freeze, calibrate and activate cases'),
        'data': (lambda rest: call('data_bundle.py', rest), 'export, import or verify a frozen data release'),
        'run': (run_command, 'run one agent on one case and judge its submission'),
        'calibrate': (calibrate, "run a case's reference submission (oracle) and judge it"),
        'judge': (judge_run, 'judge a collected run (deferred, or again after a judge failure)'),
        'recover': (recover_command, 'collect a stopped run again without restarting the agent'),
        'jobs': (jobs_command, 'run, resume and report batches of runs'),
        'gc': (gc_command, 'remove Docker objects left by ABench runs'),
        'summarize': (lambda rest: subprocess.call([sys.executable, str(ROOT / 'sandbox/calibration/summarize.py'), *rest]),
                      'print the essentials of an evaluation record or run directory'),
    }
    width = max(map(len, commands))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='commands:\n' + '\n'.join(f'  {name:<{width}}  {text}' for name, (_, text)
                                                                       in commands.items()))
    parser.add_argument('command', choices=tuple(commands), metavar='command', help='one of the commands listed below')
    args = parser.parse_args(argv[:1])      # the command only: its own parser reads the rest, -h/--help included
    rest = argv[1:]
    handler, text = commands[args.command]
    if args.command in ('doctor', 'harnesses', 'summarize'):
        # No parser of their own: -h/--help describes the command instead of running it.
        own = argparse.ArgumentParser(prog='abench ' + args.command, description=text)
        if args.command == 'summarize':
            own.add_argument('record', help='evaluation.json or a run directory')
        own.parse_args(rest)
    return handler(rest)


if __name__ == '__main__':
    try:
        load_env()
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(f'abench: {error}', file=sys.stderr)
        raise SystemExit(2)
