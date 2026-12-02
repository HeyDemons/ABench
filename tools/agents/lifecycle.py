"""Private operator phase records and atomic writes; never mounted into an agent."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import time

# An attempt still marked running on another host counts as dead this long after it can last at most (stale_after).
REMOTE_GRACE_SECONDS = 3600.0


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_symlink():
            raise ValueError('operator state must not be a symlink')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('operator state must not be a symlink')
    return json.loads(path.read_text())


def attempt_failure(error, phase):
    # Exception classes, rather than traceback text, decide new-run infrastructure retries.
    from agents.errors import judge_failure
    classified = judge_failure(error)
    retryable = classified['retryable']
    return {'phase': phase, 'exception_type': type(error).__name__,
            'kind': 'infrastructure' if retryable else ('interrupted' if isinstance(error, KeyboardInterrupt) else 'runner_error'),
            'retryable': retryable}


def host_name():
    """This host's name, recorded with every attempt and job entry: several hosts share the NFS checkout, and a PID
    means something only on the host that recorded it."""
    return socket.gethostname()


def stale_after(document, *, timeout_seconds=None, judge_seconds=None):
    """When an attempt still marked running on another host may be treated as dead: REMOTE_GRACE_SECONDS after the
    later of its session deadline (before its agent phase: its start plus the session limit) and its last phase
    change, plus the judge's own time limits, since the runner judges after the session. The keyword arguments stand
    in for an attempt that does not record its limits. None when no limit is known."""
    deadline = document.get('session_deadline')
    limit = document.get('timeout_seconds', timeout_seconds)
    if deadline is None:
        if limit is None or document.get('started_at') is None:
            return None
        deadline = float(document['started_at']) + float(limit)
    judging = document.get('judge_seconds', judge_seconds) or 0
    return max(float(deadline), float(document.get('updated_at') or 0)) + float(judging) + REMOTE_GRACE_SECONDS


def foreign_runner(document, **limits):
    """Why an attempt still marked running on another host must not be treated as dead from here (a message for the
    operator), or None: it is not running, ran on this host, records no host at all (a record from before hosts were
    kept: the local PID check applies as before) or is past stale_after (limits: its keyword arguments)."""
    if document.get('status') != 'running' or 'host' not in document or document['host'] == host_name():
        return None
    stale = stale_after(document, **limits)
    if stale is not None and time.time() >= stale:
        return None
    host = document['host'] or None
    after = (', or from here after ' + time.strftime('%Y-%m-%d %H:%M', time.localtime(stale)) +
             ' (past its session deadline and judging time)') if stale is not None else ''
    return (f"run {document.get('run_id')} is recorded as running on host {host or '(unknown)'} (pid "
            f"{document.get('pid')}), whose PID cannot be checked from {host_name()}: resume or recover it on "
            f"{host or 'the host that started it'}{after}")


class Attempt:
    def __init__(self, result, case, run_id, *, resume=False, **fields):
        """fields: recorded with a new attempt, e.g. timeout_seconds and judge_seconds (stale_after)."""
        self.path = Path(result) / 'attempt.json'
        self.document = read_json(self.path) if resume and self.path.is_file() else {
            'schema': 'abench.attempt/v1', 'case_id': case, 'run_id': run_id,
            'started_at': time.time(), 'phases': [], **fields}
        # The host (with the PID) of the process now working on the attempt, from its first write.
        self.document.update(pid=os.getpid(), status='running', host=host_name())
        self.phase(self.document.get('phase', 'prepare'))

    def note(self, **fields):
        """Record operator facts as soon as they exist, e.g. the Docker identity of the run's containers (containers)
        and the session deadline, so that a later process can find the containers of a runner that died."""
        self.document.update(fields)
        atomic_json(self.path, self.document)

    def note_phase(self, **fields):
        """Record facts on the current phase, e.g. the judge_log.jsonl attempt its judge phase started."""
        self.document['phases'][-1].update(fields)
        atomic_json(self.path, self.document)

    def phase(self, phase):
        now = time.time()
        phases = self.document['phases']
        if phases and 'finished_at' not in phases[-1]:
            phases[-1]['finished_at'] = now
        phases.append({'phase': phase, 'started_at': now})
        self.document.update(phase=phase, updated_at=now)
        atomic_json(self.path, self.document)

    def finish(self, *, error=None, pending=False, cleanup=None):
        now = time.time()
        self.document.update(status='collection_pending' if pending else ('failed' if error else 'finished'), updated_at=now)
        if self.document['phases']:
            self.document['phases'][-1]['finished_at'] = now
        if error:
            self.document['failure'] = attempt_failure(error, self.document['phase'])
        else:
            self.document.pop('failure', None)
        if cleanup is not None:
            # Cleanup diagnostic details already live in cleanup.json; no exception strings/secrets here.
            self.document['cleanup_remaining'] = cleanup.get('remaining')
        atomic_json(self.path, self.document)


def registry_root():
    return Path(os.environ.get('ABENCH_RECOVERY_DIR', str(Path.home() / '.abench/recovery'))).expanduser()


def registry_path(snapshot):
    key = hashlib.sha256((snapshot['daemon'] + '\0' + snapshot['label']).encode()).hexdigest()
    return registry_root() / (key + '.json')


def register_recovery(result, snapshot):
    atomic_json(registry_path(snapshot), {'schema': 'abench.collection_registry/v1',
                'run': str(Path(result).resolve()), 'run_id': snapshot['run_id'], 'daemon': snapshot['daemon'],
                'label': snapshot['label'], 'case': snapshot['case'], 'root': snapshot['root'],
                'containers': snapshot['ids'], 'volumes': snapshot['volumes']})


def unregister_recovery(snapshot):
    registry_path(snapshot).unlink(missing_ok=True)


def protected_objects(docker):
    """GC skips retained stopped objects on this daemon; stale registrations are harmless and removable."""
    protected = {'containers': set(), 'volumes': set()}
    paths = list(registry_root().glob('*.json')) if registry_root().is_dir() else []
    if not paths:
        return protected
    daemon = docker.info()['raw'].get('ID')
    for path in paths:
        record = read_json(path)
        if record.get('daemon') == daemon:
            for kind in protected:
                protected[kind].update(record.get(kind) or [])
    return protected
