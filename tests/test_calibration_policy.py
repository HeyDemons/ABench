"""Reference activation needs healthy seeds and current hard gates, independent of execution success."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from prepare.calibration_policy import CalibrationError, validate


def fixture(primary='loss', gates=None, measured=None, baseline=None, relative=None):
    """The evaluator records raw per-seed metrics and relative metrics only in the aggregate."""
    metrics = SimpleNamespace(PRIMARY={'metric': primary, 'goal': 'min'}, GATES=gates or [])
    if relative is not None:
        metrics.relative = relative
    measured = dict(measured or {primary: 1.0})
    judge = {'seeds': [17, 29, 43]}

    def runs(values):
        return [{'seed_index': i, 'status': 'ok',
                 'stages': [{'stage': 'train', 'status': 'ok', 'exit_code': 0},
                            {'stage': 'eval', 'status': 'ok', 'exit_code': 0}],
                 'metrics': copy.deepcopy(values)} for i in range(3)]

    aggregate = dict(measured)
    result = {'verdict': 'evaluated', 'primary': dict(metrics.PRIMARY), 'n_seeds': 3,
              'runs': runs(measured), 'metrics': aggregate}
    if baseline is not None:
        judge['baseline'] = 'harness/baseline'
        result['baseline'] = {'runs': runs(baseline), 'metrics': dict(baseline)}
        if relative:
            aggregate.update(relative(aggregate, baseline))
    aggregate['valid'] = True
    result['gates'] = {g['metric']: {k: v for k, v in g.items() if k != 'metric'}
                       | {'value': aggregate[g['metric']], 'pass': True} for g in metrics.GATES}
    return result, judge, metrics


class CalibrationPolicyTest(unittest.TestCase):
    def test_complete_finite_passing_reference_is_accepted(self):
        validate(*fixture(gates=[{'metric': 'diverged', 'max': 0.0}],
                          measured={'loss': 2.1, 'diverged': 0.0}))

    def test_each_reported_calibration_failure_is_rejected_despite_success_flags(self):
        cases = [
            ('B-OPT-001', 'val_loss', float('inf'), 'diverged', 1 / 3, {'max': 0.0}),
            ('A-LIN-002', 'mqar_accuracy', .000256, 'scaling_exponent', 1.520374, {'max': 1.3}),
            ('C-FA-004', 'relative_speed_geomean', 1.1, 'max_memory_ratio', 2.440964, {'max': 2.0}),
            ('PH-MLIP-003', 'mean_force_mae_mev', 10.0, 'stable_fraction', .6, {'min': .75}),
            ('U-DLM-005', 'mean_log_gen_ppl', 2.0, 'min_entropy_ratio', .076219, {'min': .9}),
        ]
        for case, primary, score, metric, value, bounds in cases:
            with self.subTest(case=case):
                result, judge, metrics = fixture(primary, [{'metric': metric, **bounds}],
                                                 {primary: score, metric: value})
                self.assertTrue(result['metrics']['valid'])
                self.assertTrue(result['gates'][metric]['pass'])
                with self.assertRaisesRegex(CalibrationError, 'gate ' + metric):
                    validate(result, judge, metrics)

    def test_nonfinite_metrics_rejected_in_aggregate_reference_and_baseline_seeds(self):
        for value in (float('inf'), float('-inf'), float('nan')):
            for location in ('aggregate', 'reference', 'baseline', 'baseline aggregate'):
                for key in ('loss', 'auxiliary'):
                    with self.subTest(value=value, location=location, key=key):
                        result, judge, metrics = fixture(measured={'loss': 1.0, 'auxiliary': 0.0},
                                                         baseline={'loss': 2.0, 'auxiliary': 0.0})
                        target = {'aggregate': result['metrics'],
                                  'reference': result['runs'][0]['metrics'],
                                  'baseline': result['baseline']['runs'][0]['metrics'],
                                  'baseline aggregate': result['baseline']['metrics']}[location]
                        target[key] = value
                        with self.assertRaisesRegex(CalibrationError, 'nonfinite'):
                            validate(result, judge, metrics)

    def test_incomplete_or_failed_seed_execution_rejects_entire_calibration(self):
        mutations = {
            'missing reference seed': lambda r: r['runs'].pop(),
            'missing baseline seed': lambda r: r['baseline']['runs'].pop(),
            'missing seed count': lambda r: r.pop('n_seeds'),
            'wrong seed count': lambda r: r.update(n_seeds=2),
            'duplicate seed index': lambda r: r['runs'][1].update(seed_index=0),
            'failed run': lambda r: r['runs'][0].update(status='timeout'),
            'missing stages': lambda r: r['runs'][0].update(stages=[]),
            'failed stage': lambda r: r['runs'][0]['stages'][0].update(status='failed'),
            'failed stage exit': lambda r: r['runs'][0]['stages'][0].update(exit_code=1),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                result, judge, metrics = fixture(baseline={'loss': 2.0})
                mutate(result)
                with self.assertRaises(CalibrationError):
                    validate(result, judge, metrics)

    def test_gates_are_judged_on_the_mean_but_no_seed_may_diverge(self):
        result, judge, metrics = fixture(gates=[{'metric': 'scaling_exponent', 'max': 1.3},
                                                {'metric': 'diverged', 'max': 0.0}],
                                         measured={'loss': 1.0, 'scaling_exponent': 1.2, 'diverged': 0.0})
        for run, exponent in zip(result['runs'], (1.4, 1.1, 1.1)):
            run['metrics']['scaling_exponent'] = exponent
        validate(result, judge, metrics)
        result['runs'][2]['metrics']['diverged'] = 1.0
        with self.assertRaisesRegex(CalibrationError, r'reference\[2\]: gate diverged'):
            validate(result, judge, metrics)

    def test_relative_metrics_use_the_matching_baseline_seed_and_must_be_finite(self):
        def relative(sub, base):
            return {'time_ratio': sub['seconds'] / base['seconds']}

        result, judge, metrics = fixture(gates=[{'metric': 'time_ratio', 'max': 1.25}],
                                         measured={'loss': 1.0, 'seconds': 2.0},
                                         baseline={'loss': 2.0, 'seconds': 3.0}, relative=relative)
        result['baseline']['runs'][0]['metrics']['seconds'] = 1.0       # seed 0 alone has ratio 2: the mean decides
        validate(result, judge, metrics)
        result['baseline']['runs'][1]['metrics']['seconds'] = 0.0
        with self.assertRaisesRegex(CalibrationError, r'reference\[1\]: relative metrics unavailable'):
            validate(result, judge, metrics)

    def test_baseline_may_exceed_candidate_memory_cap_but_must_not_diverge(self):
        # B-OPT-003 compares a one-state-tensor candidate against two-state-tensor AdamW.
        result, judge, metrics = fixture(gates=[{'metric': 'state_ratio', 'max': 1.0},
                                               {'metric': 'diverged', 'max': 0.0}],
                                         measured={'loss': 1.0, 'state_ratio': .9, 'diverged': 0.0},
                                         baseline={'loss': 2.0, 'state_ratio': 2.0, 'diverged': 0.0})
        validate(result, judge, metrics)
        result['baseline']['runs'][1]['metrics']['diverged'] = 1.0
        with self.assertRaisesRegex(CalibrationError, r'baseline\[1\]: gate diverged'):
            validate(result, judge, metrics)

    def test_explicit_baseline_gates_are_enforced_at_aggregate_and_seed_levels(self):
        result, judge, metrics = fixture(measured={'loss': 1.0}, baseline={'loss': 2.0, 'health': .9})
        metrics.BASELINE_GATES = [{'metric': 'health', 'min': .75}]
        validate(result, judge, metrics)
        for location in ('aggregate', 'seed'):
            with self.subTest(location=location):
                bad = copy.deepcopy(result)
                target = bad['baseline']['metrics'] if location == 'aggregate' else bad['baseline']['runs'][2]['metrics']
                target['health'] = .6
                with self.assertRaisesRegex(CalibrationError, 'gate health'):
                    validate(bad, judge, metrics)

    def test_missing_invalid_or_inconsistent_acceptance_metadata_is_rejected(self):
        changes = {
            'execution verdict': lambda r: r.update(verdict='not_evaluated'),
            'invalid aggregate': lambda r: r['metrics'].update(valid=False),
            'missing aggregate validity': lambda r: r['metrics'].pop('valid'),
            'changed primary': lambda r: r['primary'].update(goal='max'),
            'missing gate': lambda r: r.update(gates={}),
            'failed recorded gate': lambda r: r['gates']['limit'].update({'pass': False}),
            'changed bound': lambda r: r['gates']['limit'].update(max=3),
            'changed value': lambda r: r['gates']['limit'].update(value=2),
        }
        for name, mutate in changes.items():
            with self.subTest(name=name):
                result, judge, metrics = fixture(gates=[{'metric': 'limit', 'max': 2}],
                                                 measured={'loss': 1.0, 'limit': 1.0})
                mutate(result)
                with self.assertRaises(CalibrationError):
                    validate(result, judge, metrics)


class CalibrationPolicyProcessTest(unittest.TestCase):
    def test_concurrent_cli_checks_load_their_own_sibling_harness_module(self):
        from catalog import case_lock
        from file_hashes import tree_hash

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = ('TEST-A-001', 'TEST-B-002')
            for case, primary in zip(cases, ('score_a', 'score_b')):
                cdir = root / 'cases' / case
                for directory in ('case', 'harness', 'example_submission'):
                    (cdir / directory).mkdir(parents=True)
                (cdir / 'harness' / 'shared_metric_helper.py').write_text(
                    f"PRIMARY = {{'metric': '{primary}', 'goal': 'min'}}\nGATES = []\n")
                (cdir / 'harness' / 'metrics.py').write_text('from shared_metric_helper import PRIMARY, GATES\n')
                (cdir / 'example_submission' / 'model.py').write_text('def predict(x): return x\n')
                lock = {'activation': 'awaiting_data', 'synthetic': False, 'public_dir': 'public', 'public': [],
                        'hidden': {'path': 'hidden.npz.enc', 'sha256_plain': 'a' * 64}}
                oj = {'data': {k: v for k, v in lock.items() if k != 'activation'},
                      'submission': {'allowed_top_level': ['model.py']},
                      'environment': {'profile': 'cpu-sci', 'version': '1.0.0'},
                      'judge': {'activation': 'awaiting_data', 'seeds': [17, 29, 43]}}
                (cdir / 'case' / 'data_lock.yaml').write_text(yaml.safe_dump(lock))
                (cdir / 'case' / 'oj.yaml').write_text(yaml.safe_dump(oj))
                directory = root / 'runs' / case
                directory.mkdir(parents=True)
                shutil.copytree(cdir / 'example_submission', directory / 'submission')
                result, _, _ = fixture(primary=primary)
                result.update(case_id=case, provenance='judge_real', judge_isolation='container',
                              submission_tree_sha256=tree_hash(directory / 'submission'))
                (directory / 'evaluation.json').write_text(json.dumps(result))
                (directory / 'run_lock.json').write_text(json.dumps({
                    'schema': 'abench.run_lock/v1', 'agent': {'harness': 'oracle'},
                    'case': case_lock(case, root)}))

            def check_case(case):
                return subprocess.run([sys.executable, str(ROOT / 'tools/prepare/calibration_policy.py'),
                                       str(root), case, str(root / 'runs' / case)],
                                      capture_output=True, text=True, timeout=30)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(check_case, cases))
            for case, completed in zip(cases, results):
                with self.subTest(case=case):
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    self.assertEqual(json.loads(completed.stdout)['status'], 'passed')


if __name__ == '__main__':
    unittest.main()
