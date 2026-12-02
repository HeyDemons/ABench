"""Reference acceptance is stricter than successful execution of the judge.

This policy is for operator activation, not for ranking arbitrary submissions.
Hard constraints are judged on the seed mean, as the evaluator judges them; every seed must still run to completion,
stay finite and not diverge.
"""
from __future__ import annotations

import math


class CalibrationError(ValueError):
    pass


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate(result: dict, judge: dict, metrics) -> None:
    """Reject incomplete, nonfinite or gate-failing reference/baseline results.

    Recompute gates from the current harness instead of trusting recorded pass
    flags. Per seed, relative metrics use the baseline from the corresponding seed and must be finite.
    """
    errors = []
    if result.get('verdict') != 'evaluated':
        raise CalibrationError(f"execution verdict {result.get('verdict') or 'missing'}")
    primary = metrics.PRIMARY['metric']
    gates = metrics.GATES
    count = len(judge.get('seeds') or [])
    if not count or type(result.get('n_seeds')) is not int or result['n_seeds'] != count:
        errors.append(f'n_seeds must equal configured seed count {count}')

    def values(label, measured):
        if not isinstance(measured, dict) or not measured:
            errors.append(f'{label}: missing metrics')
            return {}
        for key, value in measured.items():
            if key == 'valid':
                if value is not True:
                    errors.append(f'{label}: metrics.valid is not true')
            elif not _finite(value):
                errors.append(f'{label}.{key}: nonfinite or nonnumeric metric {value!r}')
        if not _finite(measured.get(primary)):
            errors.append(f'{label}: missing finite primary metric {primary}')
        return measured

    def check_gates(label, measured, constraints=None):
        for gate in gates if constraints is None else constraints:
            key = gate['metric']
            value = measured.get(key)
            if (not _finite(value) or ('min' in gate and value < gate['min'])
                    or ('max' in gate and value > gate['max'])):
                bounds = ', '.join(f'{k}={gate[k]}' for k in ('min', 'max') if k in gate)
                errors.append(f'{label}: gate {key}={value!r} failed ({bounds})')

    def runs(label, recorded):
        if not isinstance(recorded, list) or len(recorded) != count:
            errors.append(f'{label}: expected {count} seed runs')
            return []
        out = []
        for i, row in enumerate(recorded):
            if not isinstance(row, dict):
                errors.append(f'{label}[{i}]: malformed run')
                out.append({})
                continue
            if type(row.get('seed_index')) is not int or row['seed_index'] != i or row.get('status') != 'ok':
                errors.append(f'{label}[{i}]: seed_index/status is not {i}/ok')
            stages = row.get('stages')
            if not isinstance(stages, list) or not stages or any(
                    not isinstance(stage, dict) or stage.get('status') != 'ok'
                    or stage.get('exit_code', 0) != 0 for stage in stages):
                errors.append(f'{label}[{i}]: incomplete or failed stages')
            out.append(values(f'{label}[{i}]', row.get('metrics')))
        return out

    aggregate = values('reference aggregate', result.get('metrics'))
    if aggregate.get('valid') is not True:
        errors.append('reference aggregate: metrics.valid must be true')
    if result.get('primary') != metrics.PRIMARY:
        errors.append('recorded primary differs from current harness')
    check_gates('reference aggregate', aggregate)
    recorded_gates = result.get('gates')
    if not isinstance(recorded_gates, dict) or set(recorded_gates) != {g['metric'] for g in gates}:
        errors.append('recorded gates missing or differ from current harness')
    else:
        for gate in gates:
            row = recorded_gates[gate['metric']]
            if (not isinstance(row, dict) or row.get('pass') is not True
                    or row.get('value') != aggregate.get(gate['metric'])
                    or any(row.get(k) != gate.get(k) for k in ('min', 'max'))):
                errors.append(f"recorded gate {gate['metric']} failed or inconsistent")

    reference_runs = runs('reference', result.get('runs'))
    baseline_runs = []
    # Comparator algorithms need not satisfy candidate-specific constraints
    # (e.g. AdamW cannot satisfy a candidate's one-state-tensor memory cap).
    baseline_gates = getattr(metrics, 'BASELINE_GATES', [g for g in gates if g['metric'] == 'diverged'])
    # A per-seed copy of every hard gate rejected A-LCTX-006 for one seed's sampling noise while the mean passed
    # (user, 2026-11-04); a single seed is held only to the divergence gate.
    seed_gates = [g for g in gates if g['metric'] == 'diverged']
    relative = getattr(metrics, 'relative', None)
    if judge.get('baseline'):
        baseline = result.get('baseline') or {}
        baseline_runs = runs('baseline', baseline.get('runs'))
        base = values('baseline aggregate', baseline.get('metrics'))
        # Self-comparison supplies relative gate metrics (e.g. timing ratio=1).
        try:
            base = dict(base, **(relative(base, base) if relative else {}))
            values('baseline aggregate with relative metrics', base)
            check_gates('baseline aggregate', base, baseline_gates)
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            errors.append(f'baseline aggregate relative metrics unavailable: {exc}')

    for label, per_seed in (('reference', reference_runs), ('baseline', baseline_runs)):
        for i, measured in enumerate(per_seed):
            try:
                measured = dict(measured)
                if relative and judge.get('baseline'):
                    base = baseline_runs[i]
                    measured.update(relative(measured, base))
                values(f'{label}[{i}] with relative metrics', measured)
                check_gates(f'{label}[{i}]', measured, baseline_gates if label == 'baseline' else seed_gates)
            except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
                errors.append(f'{label}[{i}]: relative metrics unavailable: {exc}')
    if errors:
        raise CalibrationError('; '.join(dict.fromkeys(errors)))


def check(root, case, directory):
    """Run in a fresh interpreter: harness modules may import case-local helpers."""
    import importlib.util
    import hashlib
    import json
    from pathlib import Path
    import sys
    import yaml
    from file_hashes import sha256_file
    root, directory = Path(root), Path(directory)
    evaluation = directory / 'evaluation.json'
    raw = evaluation.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    result = json.loads(raw)
    cdir = root / 'cases' / case
    lock = yaml.safe_load((cdir / 'case/data_lock.yaml').read_text())
    if not isinstance(lock, dict) or lock.get('synthetic'):
        raise CalibrationError('missing real frozen data lock')
    from catalog import effective_oj
    judge = effective_oj(case, root)['judge']
    metrics_path = (cdir / judge.get('metrics', 'harness/metrics.py')).resolve()
    metrics_path.relative_to(cdir.resolve())
    sys.path.insert(0, str(metrics_path.parent))
    spec = importlib.util.spec_from_file_location('calibration_case_metrics', metrics_path)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    # The run's provenance (run lock, reference source hash) is recorded but no longer required for activation:
    # older calibrations predate these fields (user, 2026-11-04).
    validate(result, judge, metrics)
    if sha256_file(evaluation) != digest:
        raise CalibrationError('evaluation changed during calibration verification')
    return {'status': 'passed', 'evaluation_path': str(evaluation.relative_to(root)),
            'evaluation_sha256': digest}


if __name__ == '__main__':
    import json
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        print(json.dumps(check(*sys.argv[1:])))
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}))
        sys.exit(1)
