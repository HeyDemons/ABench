"""Frozen data lives only in the git-ignored case/data_lock.yaml; the tracked oj.yaml is a pure function of the spec and
catalog.effective_oj overlays the lock on it, giving the contract (and the run-lock oj_sha256) that the merged oj.yaml
gave before 2026-11-25."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_standard_cases  # noqa: E402
import catalog  # noqa: E402
from prepare.data_identity import data_identity  # noqa: E402

H = 'a' * 64


def merged_before_2026_11_25(text, lock, handcrafted):
    """The lock merge of tools/build_standard_cases.py until 2026-11-25 (merge_oj, and build_handcrafted for
    IC-SPD-001), kept verbatim as the reference for run locks recorded with merged oj.yaml files."""
    head, oj = text.split('\n', 1)[0] + '\n', yaml.safe_load(text)
    if handcrafted:
        for key in ("public_dir", "public", "hidden", "sources_sha256"):
            if key in lock:
                oj["data"][key] = lock[key]
        if lock.get("synthetic"):
            oj["data"]["synthetic"] = True
        else:
            oj["data"].pop("synthetic", None)
        if lock.get("activation") == "active" and not lock.get("synthetic"):
            oj["judge"]["activation"] = "active"
        return head + yaml.safe_dump(oj, sort_keys=False, allow_unicode=True, width=110)
    d = dict(oj["data"])
    for k in ("public_dir", "public", "hidden", "models_dir", "models", "judge_models_dir", "judge_models", "sources_sha256"):
        if k in lock:
            d[k] = lock[k]
    d["synthetic"] = bool(lock.get("synthetic"))
    oj["data"] = d
    if lock.get("activation") == "active" and not lock.get("synthetic"):
        oj["judge"]["activation"] = "active"
    return head + yaml.safe_dump(oj, allow_unicode=True, sort_keys=False, width=110)


def oj_sha256_before_2026_11_25(text):
    """catalog.case_lock's oj_sha256 as it was computed from the merged oj.yaml."""
    oj = yaml.safe_load(text)
    return hashlib.sha256(json.dumps(oj, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def lock_shapes(case):
    """Locks as tools/prepare/run.py writes them: awaiting, active, synthetic, with frozen models (and judge models)."""
    base = {'case_id': case, 'synthetic': False, 'activation': 'awaiting_data', 'public_dir': f'sandbox/data/{case}',
            'public': [{'path': f'sandbox/data/{case}/train.npz', 'sha256': H, 'keys': ['x', 'y'], 'rows': 10}],
            'hidden': {'path': f'sandbox/hidden/{case}/hidden.npz.enc', 'sha256_plain': 'b' * 64, 'keys': ['y'],
                       'rows': 4},
            'sources_sha256': {'raw.csv': 'c' * 64}, 'data_identity': 'd' * 64,
            'source_verification': [{'file': 'raw.csv', 'status': 'verified'}]}
    models = {'models_dir': f'sandbox/models/{case}',
              'models': [{'name': 'm', 'path': f'sandbox/models/{case}/m', 'tree_sha256': 'e' * 64}],
              'judge_models_dir': f'sandbox/judge_models/{case}',
              'judge_models': [{'name': 'r', 'path': f'sandbox/judge_models/{case}/r', 'tree_sha256': 'f' * 64}]}
    shapes = {'awaiting': base, 'active': dict(base, activation='active', calibration={'status': 'passed'}),
              'synthetic': dict(base, synthetic=True), 'synthetic marked active': dict(base, synthetic=True, activation='active'),
              'withdrawn': dict(base, activation='judge_pending'), 'models': dict(base, activation='active', **models),
              'empty file': {}}
    if case == 'IC-SPD-001':           # the layout tools/prepare_ic_spd.py wrote before it became a prepare module
        shapes['written by prepare_ic_spd'] = {
            'case_id': case, 'activation': 'active', 'synthetic': False, 'public_dir': 'sandbox/data/IC-SPD-001',
            'public': [{'path': 'sandbox/data/IC-SPD-001/train.npz', 'sha256': H, 'rows': 50000, 'dev_rows': 5000}],
            'hidden': {'path': 'sandbox/hidden/IC-SPD-001/test.npz.enc', 'sha256_plain': 'b' * 64, 'rows': 12000,
                       'rows_by_src': {'cifar10': 10000, 'cifar10_1': 2000}},
            'sources_sha256': {'cifar-10-python.tar.gz': 'c' * 64}}
    return shapes


def checkout(root, cases):
    """A checkout with the real specs and these cases' tracked files (no lock)."""
    root.mkdir(parents=True, exist_ok=True)
    for name in ('spec', 'index.yaml', 'verify.csv'):
        (root / name).symlink_to(ROOT / name)
    for case in cases:
        shutil.copytree(ROOT / 'cases' / case, root / 'cases' / case,       # never this host's own data lock
                        ignore=shutil.ignore_patterns('__pycache__', 'data_lock.yaml'))
    return root


class OverlayTests(unittest.TestCase):
    # a standard case, a filled case with frozen models, one with judge models, and the handcrafted case
    CASES = ('DS-GBM-001', 'V-SMP-002', 'U-DLM-005', 'IC-SPD-001')

    def test_overlay_gives_the_contract_and_oj_sha256_of_the_merged_oj_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            root = checkout(Path(d), self.CASES)
            for case in self.CASES:
                case_dir = root / 'cases' / case / 'case'
                pure = (case_dir / 'oj.yaml').read_text()
                handcrafted = bool(yaml.safe_load(pure).get('handcrafted'))
                for shape, lock in lock_shapes(case).items():
                    with self.subTest(case=case, lock=shape):
                        (case_dir / 'data_lock.yaml').write_text(yaml.safe_dump(lock, sort_keys=False))
                        merged = merged_before_2026_11_25(pure, lock, handcrafted)
                        recorded = oj_sha256_before_2026_11_25(merged)
                        # a pure oj.yaml (this checkout after the change) ...
                        self.assertEqual(catalog.effective_oj(case, root), yaml.safe_load(merged))
                        self.assertEqual(catalog.case_lock(case, root)['oj_sha256'], recorded)
                        # ... and a merged one (a server checkout before its oj.yaml files are regenerated)
                        (case_dir / 'oj.yaml').write_text(merged)
                        self.assertEqual(catalog.effective_oj(case, root), yaml.safe_load(merged))
                        self.assertEqual(catalog.case_lock(case, root)['oj_sha256'], recorded)
                        (case_dir / 'oj.yaml').write_text(pure)
                (case_dir / 'data_lock.yaml').unlink()
                self.assertEqual(catalog.effective_oj(case, root), yaml.safe_load(pure))

    def test_every_reader_of_the_catalog_sees_the_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = checkout(Path(d), [])
            for path in (ROOT / 'cases').iterdir():
                (root / 'cases').mkdir(exist_ok=True)
                (root / 'cases' / path.name).symlink_to(path)
            (root / 'cases' / 'DS-GBM-001').unlink()
            shutil.copytree(ROOT / 'cases/DS-GBM-001', root / 'cases/DS-GBM-001',
                            ignore=shutil.ignore_patterns('__pycache__', 'data_lock.yaml'))
            lock = lock_shapes('DS-GBM-001')['active']
            (root / 'cases/DS-GBM-001/case/data_lock.yaml').write_text(yaml.safe_dump(lock))
            row = next(r for r in catalog.load_catalog(root, only={'DS-GBM-001'}))
            self.assertEqual(row['oj']['judge']['activation'], 'active')
            self.assertEqual(row['oj']['data']['hidden'], lock['hidden'])
            import oj_eval
            with patch.object(oj_eval, 'ROOT', root):
                self.assertEqual(oj_eval.load_oj('DS-GBM-001')['data']['public'], lock['public'])

    def test_data_locks_are_not_tracked(self):
        self.assertIn('/cases/*/case/data_lock.yaml', (ROOT / '.gitignore').read_text().splitlines())


class WritersLeaveTheContract(unittest.TestCase):
    """Freezing, activating and importing write only the lock; the generated oj.yaml stays as built from the spec."""
    case = 'DS-GBM-001'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.root = checkout(self.directory / 'checkout', [self.case])
        self.oj = self.root / 'cases' / self.case / 'case/oj.yaml'
        self.generated = self.oj.read_bytes()
        self.key = self.directory / 'fixture.key'
        self.key.write_text('ab' * 32)
        self.key.chmod(0o600)

    def generator_check(self, root):
        """build_standard_cases.py --check for the case in that checkout."""
        with patch.object(build_standard_cases, 'ROOT', root):
            return build_standard_cases.build(catalog.spec_path(self.case), check=True)

    def freeze(self, root=None):
        from prepare import run
        from prepare.common import Frozen
        model = self.directory / 'model'
        model.mkdir(exist_ok=True)
        (model / 'weights.bin').write_bytes(b'w' * 7)
        value = Frozen(public={'train.npz': {'x': np.arange(5)}}, hidden={'y': np.arange(3)},
                       sources_sha256={'raw': 'same'}, models={'model': model})
        with patch.object(run, 'ROOT', root or self.root):
            return run.freeze(self.case, value, self.key, False)

    def test_freeze_and_activation_write_only_the_lock(self):
        from prepare import batch
        lock = self.freeze()
        self.assertEqual(self.oj.read_bytes(), self.generated)
        self.assertEqual(self.generator_check(self.root), [])
        effective = catalog.effective_oj(self.case, self.root)
        self.assertEqual(data_identity(self.case, effective['data']), lock['data_identity'])
        self.assertEqual(effective['judge']['activation'], 'awaiting_data')
        (self.root / 'verify.csv').unlink()
        (self.root / 'verify.csv').write_text(f'case_id,baseline_tuned\n{self.case},done\n')
        accepted = {'status': 'passed', 'run_id': 'chosen-run', 'evaluation_sha256': 'a' * 64}
        with patch.object(batch, 'ROOT', self.root), patch.object(batch, 'require_calibration', return_value=accepted), \
                patch.object(batch.subprocess, 'run') as execute:
            self.assertEqual(batch.activate(self.case, 'chosen-run'), 'activated')
        execute.assert_not_called()                     # the generator is no longer run
        self.assertEqual(self.oj.read_bytes(), self.generated)
        self.assertEqual(self.generator_check(self.root), [])
        self.assertEqual(catalog.effective_oj(self.case, self.root)['judge']['activation'], 'active')

    def test_import_writes_only_the_lock_and_the_generator_check_passes(self):
        import data_bundle
        source = checkout(self.directory / 'publisher', [self.case])
        lock = self.freeze(source)
        lock['activation'] = 'active'
        (source / 'cases' / self.case / 'case/data_lock.yaml').write_text(yaml.safe_dump(lock))
        archive = self.directory / 'release.tar.gz'
        release = data_bundle.export_bundle(source, [self.case], archive, key=self.key)
        data_bundle.import_bundle(self.root, archive, self.key, expected_id=release['data_release_id'])
        self.assertEqual(self.oj.read_bytes(), self.generated)
        self.assertEqual(self.generator_check(self.root), [])
        effective = catalog.effective_oj(self.case, self.root)
        self.assertEqual(effective['judge']['activation'], 'active')
        self.assertEqual(data_identity(self.case, effective['data']), lock['data_identity'])

    def test_regenerating_never_drops_frozen_data_that_only_oj_yaml_holds(self):
        lock = lock_shapes(self.case)['active']
        merged = merged_before_2026_11_25(self.generated.decode(), lock, False)
        self.oj.write_text(merged)
        spec = catalog.spec_path(self.case)
        with patch.object(build_standard_cases, 'ROOT', self.root):
            with self.assertRaisesRegex(SystemExit, 'does not reproduce'):
                build_standard_cases.build(spec, check=False)
            self.assertEqual(self.oj.read_text(), merged)
            (self.oj.parent / 'data_lock.yaml').write_text(yaml.safe_dump(lock))
            build_standard_cases.build(spec, check=False)            # the lock holds it: oj.yaml becomes pure
        self.assertEqual(self.oj.read_bytes(), self.generated)
        self.assertEqual(oj_sha256_before_2026_11_25(merged), catalog.case_lock(self.case, self.root)['oj_sha256'])


if __name__ == '__main__':
    unittest.main()
