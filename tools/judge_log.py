"""Host-side judge records in a run directory; never in an agent's view.

judge_log.jsonl: an append-only log of every judge attempt on the run, by the runner (its judge phase), `abench recover`
and `abench judge` (deferred judging, judging again after an infrastructure failure, --rejudge). An attempt appends a
"start" line before anything can fail and an "end" line when it ends, whatever its outcome: "recorded" (an
evaluation.json was written; its verdict and sha256 are in the line), "failed" (nothing was written; the error and the
last traceback frames are), "interrupted" (Ctrl-C, SIGTERM, SIGHUP) or "no_record" (ended without writing one). A
start line without an end line is an attempt whose process died (SIGKILL, OOM kill, reboot). The evaluation.json an
attempt wrote names it in judge_attempt, and attempt.json names it on the runner's judge phase and in "judging". The log
never changes judging: an attempt whose start line cannot be written is judged without an entry (start_attempt warns
on stderr), and its evaluation.json then names none.

judge_outputs-<attempt>.json: what the stages returned besides the metric values (per-problem rows, curves, per-item
fields), per seed run of the submission and of the case's baseline, size-capped. evaluation.json names it in
judge_outputs; an attempt that failed after some stage runs names it in its end line. The values are what the stages
returned before metrics.py read them; non-finite numbers are written as NaN/Infinity, as in evaluation.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

LOG = "judge_log.jsonl"
SCHEMA = "abench.judge_log/v1"
OUTPUTS_SCHEMA = "abench.judge_outputs/v1"
INLINE_ELEMENTS = 4096                  # an output array of at most this many elements keeps its values
OUTPUTS_MAX_BYTES = 4 * 1024**2         # the whole outputs file: above it, the largest arrays lose their values first
STATS_MAX_ELEMENTS = 50_000_000         # min/max/mean only below this size (a judge must not spend minutes on them)
ERROR_CHARS = 2000
TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _host() -> str:
    from agents.lifecycle import host_name
    return host_name()


def gpu_list(gpus) -> list[str] | None:
    if gpus is None:
        return None
    return [str(g) for g in (str(gpus).split(",") if isinstance(gpus, (str, int)) else gpus) if str(g)]


# --------------------------------------------------------------------------- stage outputs
def _plain(a: np.ndarray):
    if a.dtype.kind == "S":
        return np.char.decode(a, "utf-8", "replace").tolist()
    return a.tolist()


def _digest(a: np.ndarray) -> str:
    """sha256 of the array's bytes in C order, without copying a contiguous array."""
    a = np.ascontiguousarray(a)
    try:
        return hashlib.sha256(a.data).hexdigest()
    except (TypeError, ValueError, BufferError):      # dtypes without a buffer format (e.g. datetime)
        return hashlib.sha256(a.tobytes()).hexdigest()


def summarize_array(value) -> dict[str, Any]:
    """dtype, shape and sha256 of one stage output, min/max/mean (finite values) of a numeric one, and its values when
    it has at most INLINE_ELEMENTS elements of a plain kind (bool, integer, float, string)."""
    a = np.asarray(value)
    rec: dict[str, Any] = {"dtype": str(a.dtype), "shape": list(a.shape), "sha256": _digest(a)}
    if a.dtype.kind in "biuf" and 0 < a.size <= STATS_MAX_ELEMENTS:
        values = a
        if a.dtype.kind == "f":
            finite = np.isfinite(a)
            rec["nonfinite"] = int(a.size - int(finite.sum()))
            values = a[finite]
        if values.size:
            rec.update(min=values.min().item(), max=values.max().item(), mean=float(values.mean(dtype=np.float64)))
    if a.dtype.kind not in "biufUS":
        rec["values_omitted"] = f"dtype {a.dtype} is not kept"
    elif a.size > INLINE_ELEMENTS:
        rec["values_omitted"] = f"more than {INLINE_ELEMENTS} elements"
    else:
        rec["values"] = _plain(a)
    return rec


def outputs_entry(tag: str, seed_index: int, seed: int, result: dict) -> dict[str, Any]:
    """One seed run of oj_eval's pipeline (tag: "submission" or "baseline"): its status and a summary of every output
    of every stage that completed (abench_stage.run_pipeline result)."""
    entry: dict[str, Any] = {"tag": tag, "seed_index": seed_index, "seed": seed, "status": result.get("status")}
    if result.get("failed_stage"):
        entry["failed_stage"] = result["failed_stage"]
    stages = {}
    for stage, arrays in (result.get("outputs") or {}).items():
        stages[stage] = {}
        for key, value in arrays.items():
            try:
                stages[stage][key] = summarize_array(value)
            except Exception as error:        # a record must never change judging
                stages[stage][key] = {"error": f"{type(error).__name__}: {error}"[:500]}
    entry["outputs"] = stages
    return entry


def outputs_document(case: str | None, attempt: str, runs: list[dict], *, max_bytes: int = OUTPUTS_MAX_BYTES) -> dict:
    """The outputs file; while it is larger than max_bytes, the arrays with the most values lose them (their dtype,
    shape, sha256 and statistics stay)."""
    document = {"schema": OUTPUTS_SCHEMA, "case_id": case, "judge_attempt": attempt,
                "limits": {"inline_elements": INLINE_ELEMENTS, "max_bytes": max_bytes},
                "truncated": False, "runs": runs}
    total = _size(document)
    if total <= max_bytes:
        return document
    kept = [array for run in runs for stage in (run.get("outputs") or {}).values() for array in stage.values()
            if isinstance(array, dict) and "values" in array]
    kept.sort(key=lambda array: _size(array["values"]), reverse=True)
    reason = f"outputs file larger than {max_bytes} bytes"
    for array in kept:
        if total <= max_bytes:
            break
        # '"values": V' becomes '"values_omitted": R' (8 more characters of key)
        total += _size(reason) + 8 - _size(array.pop("values"))
        array["values_omitted"] = reason
    document["truncated"] = True
    return document


def _size(value) -> int:
    """Bytes of value in the outputs file's encoding (json.dumps, UTF-8)."""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


# --------------------------------------------------------------------------- the log
def _append(path: Path, line: dict) -> None:
    # private to the operator (0600), like attempt.json and the re-judge archive: runs sit on a shared filesystem
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(line, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _frames(error: BaseException) -> list[str]:
    frames = []
    for frame in traceback.extract_tb(error.__traceback__)[-8:]:
        path = Path(frame.filename)
        try:
            path = path.resolve().relative_to(ROOT)
        except (ValueError, OSError):
            path = Path(path.name)
        frames.append(f"{path}:{frame.lineno} {frame.name}")
    return frames


def describe(error: BaseException) -> dict[str, Any]:
    """exception_type, error (the message, truncated) and the last traceback frames (file:line function, no values);
    cause_traceback for an exception raised from another (e.g. the RuntimeError of a failed --rejudge)."""
    details = {"exception_type": type(error).__name__, "error": f"{type(error).__name__}: {error}"[:ERROR_CHARS],
               "traceback": _frames(error)}
    if error.__cause__ is not None:
        details["cause_traceback"] = _frames(error.__cause__)
    return details


class NoAttempt:
    """Stands in for JudgeAttempt where there is no run directory to log in: records nothing."""
    id = None
    outputs = None
    case = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        return False

    def note(self, **fields) -> None:
        pass

    def caught(self, error: BaseException) -> None:
        pass

    def link(self, evaluation: dict) -> dict:
        return evaluation

    def recorded(self, path, evaluation: dict) -> None:
        pass


class JudgeAttempt:
    """One judge attempt on a run: the start line is appended when it is created. Use it as a context manager; the end
    line is appended on exit, with the exception if one ends the block (it is never masked by a failure of the log).
    outputs: the sink oj_eval.evaluate fills with outputs_entry() records."""

    def __init__(self, run, *, by: str, backend: str | None = None, gpus=None, run_mode: str | None = None,
                 rejudge: str | None = None, case: str | None = None, run_id: str | None = None):
        self.run = Path(run)
        self.started = time.time()
        self.id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(self.started)) + "-" + uuid.uuid4().hex[:8]
        self.host = _host()
        self.case = case
        self.outputs: list[dict] = []
        self.outputs_ref: dict | None = None
        self.notes: dict[str, Any] = {}
        self.evaluation: dict | None = None
        self.linked = False
        line = {"schema": SCHEMA, "event": "start", "attempt": self.id, "at": utc(self.started), "by": by,
                "host": self.host, "pid": os.getpid(), "case_id": case, "run_id": run_id, "backend": backend,
                "gpus": gpu_list(gpus), "gpu_lease": os.environ.get("ABENCH_GPU_LEASE") or None, "run_mode": run_mode}
        if rejudge is not None:
            line["rejudge_reason"] = rejudge
        _append(self.run / LOG, line)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        try:
            self.end(error)
        except Exception as failure:              # the log never masks the judge's own outcome
            print(f"warning: judge log {self.run / LOG}: {type(failure).__name__}: {failure}", file=sys.stderr)
        return False

    def note(self, **fields) -> None:
        """Facts for the end line, e.g. the evaluation an attempt replaces."""
        self.notes.update(fields)

    def caught(self, error: BaseException) -> None:
        """An exception the caller turned into a record (the runner's judge_error): its details go into the end line."""
        self.notes.update(describe(error))

    def link(self, evaluation: dict) -> dict:
        """Write the stage outputs (if any) and name this attempt, and the outputs file, in the evaluation. Failing to
        write the outputs never costs the evaluation: the end line says why."""
        try:
            self.write_outputs()
        except Exception as failure:
            self.notes["outputs_error"] = f"{type(failure).__name__}: {failure}"[:500]
        evaluation["judge_attempt"] = {"id": self.id, "log": LOG, "host": self.host, "started_at": utc(self.started)}
        if self.outputs_ref:
            evaluation["judge_outputs"] = self.outputs_ref
        self.linked = True
        return evaluation

    def write_outputs(self) -> dict | None:
        """judge_outputs-<attempt>.json, created once (never replaced, so a later attempt cannot touch the file an
        earlier evaluation names); None when no stage ran."""
        if self.outputs_ref is not None or not self.outputs:
            return self.outputs_ref
        document = outputs_document(self.case, self.id, self.outputs)
        data = (json.dumps(document, ensure_ascii=False) + "\n").encode("utf-8")      # as outputs_document measures it
        name = f"judge_outputs-{self.id}.json"
        # 0600: what a submission produced on the hidden inputs (an oracle's predictions come close to the labels)
        descriptor = os.open(self.run / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.outputs_ref = {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                            "runs": len(self.outputs), "truncated": document["truncated"]}
        return self.outputs_ref

    def recorded(self, path, evaluation: dict) -> None:
        """The evaluation record this attempt wrote (its sha256 is read back from the file; a failed read-back is noted,
        never raised: the record is written by then)."""
        self.evaluation = {"path": Path(path).name, "verdict": evaluation.get("verdict"),
                           "scorable": evaluation.get("scorable")}
        try:
            self.evaluation["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError as failure:
            self.evaluation["sha256_error"] = f"{type(failure).__name__}: {failure}"[:500]
        if evaluation.get("verdict") == "judge_error" and "error" not in self.notes:
            self.notes["error"] = str(evaluation.get("error"))[:ERROR_CHARS]

    def _written_before_stop(self) -> None:
        """An attempt stopped just after its evaluation.json was written (e.g. Ctrl-C before recorded()) still names
        the record: the evaluation.json that carries this attempt's id."""
        path = self.run / "evaluation.json"
        try:
            evaluation = json.loads(path.read_bytes()) if path.is_file() and not path.is_symlink() else None
        except (OSError, ValueError):
            return
        if isinstance(evaluation, dict) and (evaluation.get("judge_attempt") or {}).get("id") == self.id:
            self.recorded(path, evaluation)

    def end(self, error: BaseException | None = None) -> None:
        now = time.time()
        if error is not None and self.evaluation is None and self.linked:
            self._written_before_stop()
        line: dict[str, Any] = {"schema": SCHEMA, "event": "end", "attempt": self.id, "at": utc(now),
                                "seconds": round(now - self.started, 3), "host": self.host, "pid": os.getpid()}
        if self.evaluation is not None:
            line["outcome"] = "recorded"
        elif error is not None:
            line["outcome"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        else:
            line["outcome"] = "no_record"
        line.update(self.notes)
        if error is not None:
            line.update(describe(error))
        if self.evaluation is not None:
            line["evaluation"] = self.evaluation
            line["verdict"] = self.evaluation["verdict"]
        if "outputs_error" not in line:
            try:
                self.write_outputs()             # an attempt that failed after some stage runs keeps them too
            except Exception as failure:
                line["outputs_error"] = f"{type(failure).__name__}: {failure}"[:500]
        if self.outputs_ref:
            line["outputs"] = self.outputs_ref
        _append(self.run / LOG, line)


def start_attempt(run, **fields) -> JudgeAttempt | NoAttempt:
    """JudgeAttempt(run, **fields), or NoAttempt with a warning when its start line cannot be written (e.g. a full or
    stale filesystem, or a symbolic link in place of the log, which is never followed): the log never stops judging."""
    try:
        return JudgeAttempt(run, **fields)
    except Exception as failure:
        print(f"warning: judge log {Path(run) / LOG}: {type(failure).__name__}: {failure}; judging without it",
              file=sys.stderr)
        return NoAttempt()


def read_log(run) -> list[dict]:
    """The judge log of a run as a list of lines ([] when there is none)."""
    path = Path(run) / LOG
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
