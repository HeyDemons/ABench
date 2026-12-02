"""Resume only stopped-container collection; never launch or meter an agent again."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import stat
import time

from agents.lifecycle import (atomic_json, foreign_runner, host_name, read_json, register_recovery, registry_path,
                              unregister_recovery)
from file_hashes import sha256_file


class RunnerAlive(RuntimeError):
    """The attempt's runner (or a recovery of it) may still be executing, so its containers are not orphans."""


def _missing_object(error):
    return bool(re.search(r'\bno such\s+(?:container|object|volume)\b', str(error), re.I))


@contextmanager
def run_lock(result):
    result = Path(result)
    result.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (result / '.operator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pending_path(result):
    return Path(result) / 'collection_pending.json'


def _clean_values(document, secrets):
    if isinstance(document, dict):
        return {key: _clean_values(value, secrets) for key, value in document.items()}
    if isinstance(document, list):
        return [_clean_values(value, secrets) for value in document]
    if isinstance(document, str):
        for value in secrets:
            if value:
                document = document.replace(value, '<credential withheld>')
    return document


def save_execution(result, context, environment, *, secrets=()):
    """Commit execution state only after shutdown; context contains names, not environment values."""
    environment.prepare_collection()
    daemon = environment.docker.info()['raw'].get('ID')
    if not daemon:
        raise ValueError('collection recovery requires a verified Docker daemon identity')
    snapshot = {'daemon': daemon, 'case': context['args']['case'], 'run_id': context['args']['run_id'],
                'label': environment.label, 'cid': environment.cid, 'sidecar': environment.sidecar,
                'ids': list(environment.ids), 'volumes': list(environment.volumes),
                'image': environment.image, 'root': str(environment.host_paths['root']),
                'record': environment.record}
    # Never persist launch.env, authentication stdin, pass-env values, hidden keys or their filenames.
    context = _clean_values(context, secrets)
    context['stdout_sha256'] = sha256_file(Path(result) / 'logs/agent_stdout.log')
    context['stderr_sha256'] = sha256_file(Path(result) / 'logs/agent_stderr.log')
    register_recovery(result, snapshot)        # write-ahead GC protection, including the pending-file commit gap
    try:
        atomic_json(pending_path(result), {'schema': 'abench.collection_pending/v1', 'execution_complete': True,
                                          'context': context, 'environment': _clean_values(snapshot, secrets)})
    except BaseException:
        unregister_recovery(snapshot)
        raise
    return snapshot


def redacted(result, counts):
    """Credentials were redacted from the logs after save_execution hashed them (a run saved by an older runner):
    store the new hashes, so that a later recovery still accepts these logs as the execution evidence."""
    pending = read_json(pending_path(result))
    for stream in ('stdout', 'stderr'):
        pending['context'][stream + '_sha256'] = sha256_file(Path(result) / ('logs/agent_' + stream + '.log'))
    pending['context']['log_redactions'] = counts
    atomic_json(pending_path(result), pending)


def collected(result, environment, artifacts):
    pending = read_json(pending_path(result))
    root = Path(pending['environment']['root'])
    pending['collected'] = {name: str(path.relative_to(root)) for name, path in artifacts.items() if path is not None}
    pending['collection_complete'] = True
    receipt = root / '.collection-receipts.json'
    pending['receipts_sha256'] = sha256_file(receipt)
    pending['environment']['record'] = environment.record
    atomic_json(pending_path(result), pending)


def cleanup_state(result, environment):
    pending = read_json(pending_path(result))
    pending['environment'].update(ids=list(environment.ids), volumes=list(environment.volumes), record=environment.record)
    atomic_json(pending_path(result), pending)


def collected_paths(result):
    pending = read_json(pending_path(result))
    if not pending.get('collection_complete'):
        return None
    root = Path(pending['environment']['root'])
    receipt = root / '.collection-receipts.json'
    if receipt.is_symlink() or sha256_file(receipt) != pending['receipts_sha256']:
        raise ValueError('collection receipts changed before recovery')
    for row in read_json(receipt).values():
        target = Path(row['destination'])
        if not target.is_relative_to(root) or target.is_symlink() or not target.is_dir():
            raise ValueError('invalid collection receipt path')
        members = []
        for path in sorted(target.rglob('*')):
            if path.is_symlink():
                raise ValueError('collected artifact contains a symlink')
            metadata = path.stat()
            members.append([path.relative_to(target).as_posix(), metadata.st_mode, metadata.st_size,
                            metadata.st_mtime_ns, sha256_file(path) if path.is_file() else None])
        if members != row['members']:
            raise ValueError('collected artifact changed before recovery')
    paths = {}
    for name, relative in pending['collected'].items():
        path = root / relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('invalid recovered artifact path')
        paths[name] = path
    return paths


def restore(result, *, docker=None, discarding=False):
    from containers import Docker
    from runtime.agent import DockerAgentEnvironment, CONTAINER_PATHS
    from runtime.cleanup import stop_container
    result = Path(result)
    pending = read_json(pending_path(result))
    if pending.get('schema') != 'abench.collection_pending/v1' or pending.get('execution_complete') is not True:
        raise ValueError('incomplete collection recovery state')
    snapshot, context = pending['environment'], pending['context']
    root = Path(snapshot['root'])
    if root.is_symlink() or not root.is_absolute() or not root.name.startswith('abench-agent-'):
        raise ValueError('invalid private collection directory')
    if root.exists():
        metadata = root.stat()
        if metadata.st_uid != os.getuid() or metadata.st_mode & 0o077 or not stat.S_ISDIR(metadata.st_mode):
            raise ValueError('private collection directory ownership or permissions changed')
    elif not discarding:
        raise ValueError('private collection directory is missing')
    for stream in ('stdout', 'stderr'):
        path = result / ('logs/agent_' + stream + '.log')
        if not discarding and (path.is_symlink() or sha256_file(path) != context[stream + '_sha256']):
            raise ValueError('execution evidence changed before collection recovery')
    docker = docker or Docker()
    if docker.info()['raw'].get('ID') != snapshot['daemon']:
        raise ValueError('collection recovery must use the original Docker daemon')
    existing = []
    for identifier in snapshot['ids']:
        try:
            inspected = docker.inspect(identifier)
        except Exception as error:
            from containers import DockerError
            if (discarding or pending.get('collection_complete')) and isinstance(error, DockerError) and _missing_object(error):
                continue                         # cleanup completed before its process stopped writing the result
            raise
        labels = (inspected.get('Config') or {}).get('Labels') or {}
        if (labels.get('abench.run') != snapshot['label'] or labels.get('abench.run_id') != snapshot['run_id']
                or labels.get('abench.case') != snapshot['case']):
            raise ValueError('collection container ownership changed')
        if inspected.get('State', {}).get('Running') is not False:
            raise ValueError('collection recovery refuses a running container')
        stop_container(docker, identifier)
        existing.append(identifier)
    snapshot['ids'] = existing
    volumes = []
    for identifier in snapshot['volumes']:
        try:
            inspected = docker.inspect(identifier)
        except Exception as error:
            from containers import DockerError
            if (discarding or pending.get('collection_complete')) and isinstance(error, DockerError) and _missing_object(error):
                continue
            raise
        labels = inspected.get('Labels') or {}
        if (labels.get('abench.run') != snapshot['label'] or labels.get('abench.run_id') != snapshot['run_id']
                or labels.get('abench.case') != snapshot['case']):
            raise ValueError('collection volume ownership changed')
        volumes.append(identifier)
    snapshot['volumes'] = volumes
    environment = DockerAgentEnvironment.__new__(DockerAgentEnvironment)
    environment.docker, environment.host_paths, environment.paths = docker, {'root': root}, dict(CONTAINER_PATHS)
    for name in ('image', 'label', 'cid', 'sidecar', 'ids', 'volumes', 'record'):
        setattr(environment, name, snapshot[name])
    return context, environment, snapshot


def finish(result, snapshot):
    """Forget retained state only after cleanup was verified; raw authoritative records remain immutable."""
    cleanup = snapshot['record'].get('cleanup') or {}
    if any((cleanup.get('remaining') or {}).values()):
        raise RuntimeError('collection cleanup is incomplete; retained recovery registration kept')
    root = Path(snapshot['root'])
    if root.exists():
        from agents.workspace import make_writable
        make_writable(root)
        shutil.rmtree(root)
    unregister_recovery(snapshot)
    pending_path(result).unlink(missing_ok=True)


def discard(result):
    """Explicit operator discard, with the same daemon/ownership/stopped guards as recovery."""
    _, environment, snapshot = restore(result, discarding=True)
    environment.close()
    atomic_json(Path(result) / 'cleanup.json', environment.record.get('cleanup') or {})
    finish(result, snapshot)


def reap_orphan(result, *, by, docker=None, locked=False):
    """Stop and remove the containers, sidecar and volumes of an attempt whose runner died without cleaning up
    (SIGKILL, an OOM kill, a host reboot) while its agent kept running, and record it in attempt.json ('reaped').

    Only an attempt still marked running that wrote neither agent_run.json nor a pending collection qualifies, and
    only when one of its containers is running: a stopped container retained for collection holds a finished session's
    work and is never touched. Its runner must be gone: the run lock is free (the caller holds it when locked=True)
    and, if it ran on another host, lifecycle.foreign_runner lets it count as dead (RunnerAlive otherwise). Objects are
    found on the recorded daemon by the exact owner label recorded in attempt.json, never by the run id, which runs of
    other cases may share. A record from before container identities were kept returns None without asking Docker.
    A finished session whose judging was interrupted is handled by _reap_judging (its judge stage containers).
    by: who reaped (e.g. 'jobs resume'). Returns the 'reaped' entry, or None when there is nothing to reap."""
    result = Path(result)
    path = result / 'attempt.json'
    if path.is_file() and (result / 'agent_run.json').exists() and not pending_path(result).exists():
        return _reap_judging(result, by=by, docker=docker, locked=locked)
    if not path.is_file() or (result / 'agent_run.json').exists() or pending_path(result).exists():
        return None
    document = read_json(path)
    identity = document.get('containers') or {}
    if document.get('status') != 'running' or not identity.get('daemon') or not identity.get('run_label'):
        return None
    if not locked:
        try:
            with run_lock(result):
                return reap_orphan(result, by=by, docker=docker, locked=True)
        except BlockingIOError:
            raise RunnerAlive(f'{result.name} is still executing: its run lock is held by its runner or a recovery; '
                              'wait for it or stop it first') from None
    message = foreign_runner(document)
    if message:
        raise RunnerAlive(message)
    from containers import Docker, DockerError
    from runtime.cleanup import cleanup_objects
    docker = docker or Docker()
    label = identity['run_label']
    if docker.info()['raw'].get('ID') != identity['daemon']:
        return None                                  # created by another daemon: nothing of it runs on this one
    if registry_path({'daemon': identity['daemon'], 'label': label}).is_file():
        return None                                  # retained for collection: abench recover owns it
    owner = {'abench.run': label, 'abench.run_id': document.get('run_id'), 'abench.case': document.get('case_id')}
    found = {}
    for kind, command in (('containers', ['ps', '-aq', '--no-trunc']), ('volumes', ['volume', 'ls', '-q'])):
        listed = docker.run([*command, '--filter', 'label=abench.run=' + label]).stdout.split()
        recorded = [identity.get(name) for name in ('agent', 'sidecar')] if kind == 'containers' else []
        found[kind] = []
        for identifier in dict.fromkeys(i for i in (*listed, *recorded) if i):
            try:
                inspected = docker.inspect(identifier)
            except DockerError as error:
                if _missing_object(error):
                    continue
                raise
            labels = ((inspected.get('Config') or {}).get('Labels') if kind == 'containers' else inspected.get('Labels')) or {}
            if any(labels.get(key) != value for key, value in owner.items()):
                raise ValueError(f'{identifier} does not carry the labels of run {document.get("run_id")}; not removed')
            found[kind].append((identifier, bool(kind == 'containers' and (inspected.get('State') or {}).get('Running'))))
    running = [identifier for identifier, alive in found['containers'] if alive]
    if not running:
        return None
    state = {}
    report = cleanup_objects(docker, [i for i, _ in found['containers']], [i for i, _ in found['volumes']], state)
    entry = {'at': time.time(), 'by': by, 'host': host_name(), 'pid': os.getpid(), 'running': running,
             'removed': {kind: list(ids) for kind, ids in report['removed'].items()},
             'remaining': {kind: list(ids) for kind, ids in report['remaining'].items()}}
    document.setdefault('reaped', []).append(entry)
    atomic_json(path, document)
    if any(report['remaining'].values()):
        raise RuntimeError(f"containers of {result.name} whose runner died could not all be removed: {entry['remaining']}")
    return entry


def judging_started(owner):
    """attempt.json 'judging' when a run's judging starts in containers labelled abench.judge_owner=<owner> (the run's
    owner label): who judges, where and since when. 'finished_at' is added when that judging ends, whatever its
    outcome; a judging that never ended is what _reap_judging looks for."""
    return {'owner': owner, 'host': host_name(), 'pid': os.getpid(), 'started_at': time.time()}


def note_judging(result, judging):
    """Record 'judging' in the run's attempt.json, for `abench judge`, which has no Attempt of its own; the caller
    holds the run lock. A run without attempt.json (older records) records nothing."""
    path = Path(result) / 'attempt.json'
    if path.is_file():
        document = read_json(path)
        document['judging'] = judging
        atomic_json(path, document)


def _reap_judging(result, *, by, docker=None, locked=False):
    """Stop and remove the judge stage containers and input volumes of a finished session whose judge died while
    judging (the runner in its judge phase, `abench recover` or `abench judge`), and record it in attempt.json
    ('reaped', with stage 'judge').

    Only a judging that attempt.json records as started on this host and never ended qualifies, its run lock must be
    free (RunnerAlive otherwise; the caller holds it when locked=True), and one of its judge containers must be running.
    Objects are found by the exact label abench.judge_owner=<the run's owner label> and must carry the run's id and
    case. Returns the 'reaped' entry, or None."""
    path = result / 'attempt.json'
    document = read_json(path)
    judging = document.get('judging') or {}
    if (not judging.get('owner') or 'finished_at' in judging or 'reaped_at' in judging
            or judging.get('host') != host_name()):
        return None                                  # never judged in containers here, or that judging ended
    if not locked:
        try:
            with run_lock(result):
                return _reap_judging(result, by=by, docker=docker, locked=True)
        except BlockingIOError:
            raise RunnerAlive(f'{result.name} is still being judged: its run lock is held by its runner, a recovery or '
                              '`abench judge`; wait for it or stop it first') from None
    from containers import Docker, DockerError
    from runtime.cleanup import cleanup_objects
    record = read_json(result / 'agent_run.json')
    docker = docker or Docker()
    label = judging['owner']
    owner = {'abench.judge_owner': label, 'abench.run_id': record.get('run_id'), 'abench.case': record.get('case_id')}
    found = {}
    for kind, command in (('containers', ['ps', '-aq', '--no-trunc']), ('volumes', ['volume', 'ls', '-q'])):
        found[kind] = []
        for identifier in dict.fromkeys(docker.run([*command, '--filter', 'label=abench.judge_owner=' + label]).stdout.split()):
            try:
                inspected = docker.inspect(identifier)
            except DockerError as error:
                if _missing_object(error):
                    continue
                raise
            labels = ((inspected.get('Config') or {}).get('Labels') if kind == 'containers' else inspected.get('Labels')) or {}
            if any(labels.get(key) != value for key, value in owner.items()):
                raise ValueError(f'{identifier} does not carry the labels of run {record.get("run_id")}; not removed')
            found[kind].append((identifier, bool(kind == 'containers' and (inspected.get('State') or {}).get('Running'))))
    running = [identifier for identifier, alive in found['containers'] if alive]
    if not running:
        return None
    report = cleanup_objects(docker, [i for i, _ in found['containers']], [i for i, _ in found['volumes']], {})
    entry = {'at': time.time(), 'by': by, 'host': host_name(), 'pid': os.getpid(), 'stage': 'judge', 'running': running,
             'removed': {kind: list(ids) for kind, ids in report['removed'].items()},
             'remaining': {kind: list(ids) for kind, ids in report['remaining'].items()}}
    document.setdefault('reaped', []).append(entry)
    if not any(report['remaining'].values()):
        document['judging'] = dict(judging, reaped_at=entry['at'])     # what remains is tried again next time
    atomic_json(path, document)
    if any(report['remaining'].values()):
        raise RuntimeError(f"judge containers of {result.name} whose judge died could not all be removed: {entry['remaining']}")
    return entry


def discard_registered(record, *, docker=None):
    """Discard a write-ahead registration whose process died before committing its pending context."""
    from containers import Docker, DockerError
    from runtime.cleanup import cleanup_objects
    from agents.workspace import make_writable
    docker = docker or Docker()
    if docker.info()['raw'].get('ID') != record['daemon']:
        raise ValueError('retained collection belongs to another Docker daemon')
    containers, volumes = [], []
    for kind, output in (('containers', containers), ('volumes', volumes)):
        for identifier in record[kind]:
            try:
                inspected = docker.inspect(identifier)
            except DockerError as error:
                if _missing_object(error):
                    continue
                raise
            labels = ((inspected.get('Config') or {}).get('Labels') if kind == 'containers' else inspected.get('Labels')) or {}
            if any(labels.get('abench.' + key) != record[key] for key in ('case', 'run_id')) or labels.get('abench.run') != record['label']:
                raise ValueError('retained collection object ownership changed')
            if kind == 'containers' and inspected.get('State', {}).get('Running') is not False:
                raise ValueError('discard refuses running retained objects')
            output.append(identifier)
    root = Path(record['root'])
    if root.exists():
        metadata = root.lstat()
        if (not root.is_absolute() or root.is_symlink() or not root.name.startswith('abench-agent-') or
                not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077):
            raise ValueError('private collection directory ownership or permissions changed')
    state = {}
    cleanup_objects(docker, containers, volumes, state)
    atomic_json(Path(record['run']) / 'cleanup.json', state['cleanup'])
    if any(state['cleanup']['remaining'].values()):
        raise RuntimeError('retained collection cleanup incomplete')
    if root.exists():
        make_writable(root)
        shutil.rmtree(root)
    unregister_recovery(record)
