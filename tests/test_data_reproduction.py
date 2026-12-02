"""Cross-checkout frozen input identity and transfer; no real datasets, keys or GPUs."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import data_bundle as bundle
import hidden_store
from file_hashes import sha256_file, tree_hash
from prepare.data_identity import data_identity
from prepare.seeds import resolve_seed


class SeedTests(unittest.TestCase):
    def test_seed_is_explicit_first_then_reused_and_never_silently_replaced(self):
        with tempfile.TemporaryDirectory() as raw:
            key = Path(raw) / 'hidden.key'
            with self.assertRaisesRegex(ValueError, 'abench data import'):
                resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {})
            self.assertEqual(resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {'ABENCH_TEST_SEED': '041'}), '41')
            path = key.parent / 'seeds/X-TEST.json'
            path.parent.mkdir()
            path.write_text(json.dumps({'case': 'X-TEST', 'env': 'ABENCH_TEST_SEED', 'seed': '41'}))
            self.assertEqual(resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {}), '41')
            self.assertEqual(resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {'ABENCH_TEST_SEED': '041'}), '41')
            with self.assertRaisesRegex(ValueError, 'conflicts') as error:
                resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {'ABENCH_TEST_SEED': '42'})
            self.assertNotIn('42', str(error.exception))
            path.write_text('{broken json')
            with self.assertRaisesRegex(ValueError, 'invalid private seed'):
                resolve_seed('X-TEST', 'ABENCH_TEST_SEED', key, {'ABENCH_TEST_SEED': '42'})

    def test_batch_freeze_propagates_the_escrowed_seed_and_refuses_missing_seed(self):
        import prepare.batch as batch
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw)
            escrow = path / 'seeds/X-TEST.json'
            escrow.parent.mkdir()
            escrow.write_text(json.dumps({'case': 'X-TEST', 'env': 'ABENCH_TEST_SEED', 'seed': '41'}))
            def execute(*args, **kwargs):
                self.assertEqual(kwargs['env']['ABENCH_TEST_SEED'], '41')
                self.assertFalse(any('41' == value for value in args[0]))
                return SimpleNamespace(returncode=0)
            with patch.dict(os.environ, {}, clear=True), patch.object(batch, 'sources', return_value=[]), \
                    patch.object(batch, 'module_for', return_value=SimpleNamespace(SECRET_SEED_ENV='ABENCH_TEST_SEED')), \
                    patch.object(batch.subprocess, 'run', side_effect=execute) as run:
                batch.freeze('X-TEST', path, path / 'hidden.key', False)
                run.assert_called_once()
                escrow.unlink()
                with self.assertRaisesRegex(batch.Manual, 'no frozen generator seed'):
                    batch.freeze('X-TEST', path, path / 'hidden.key', False)

    def test_rebuild_cannot_replace_a_release_with_another_split(self):
        from prepare import run
        from prepare.common import Frozen
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / 'checkout'
            key = Path(raw) / 'fixture.key'
            key.write_text('ab' * 32)
            value = Frozen(public={}, hidden={'y': np.arange(4)}, sources_sha256={})
            with patch.object(run, 'ROOT', root):
                lock = run.freeze('X-TEST', value, key, False)
                path = root / 'cases/X-TEST/case/data_lock.yaml'
                lock['activation'] = 'active'
                lock['calibration'] = {'status': 'passed', 'run_id': 'already-finished'}
                path.write_text(yaml.safe_dump(lock))
                before = path.read_bytes()
                different = Frozen(public={}, hidden={'y': np.arange(5)}, sources_sha256={})
                with self.assertRaisesRegex(ValueError, 'differ from the frozen data release'):
                    run.freeze('X-TEST', different, key, False, expected_identity=lock['data_identity'])
                self.assertEqual(path.read_bytes(), before)
                rebuilt = run.freeze('X-TEST', value, key, False, expected_identity=lock['data_identity'])
                self.assertEqual(rebuilt['activation'], 'active')
                self.assertEqual(rebuilt['calibration'], lock['calibration'])
                # A different publisher may replace the lock while the generator is running.
                changed = copy.deepcopy(rebuilt)
                changed['hidden']['sha256_plain'] = 'f' * 64
                path.write_text(yaml.safe_dump(changed))
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, 'changed while preparing'):
                    run.freeze('X-TEST', value, key, False, expected_identity=lock['data_identity'])
                self.assertEqual(path.read_bytes(), before)


class BundleTests(unittest.TestCase):
    case = 'X-TEST'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.source = self.directory / 'publisher'
        self.target = self.directory / 'recipient'
        self.key = self.directory / 'fixture.key'
        self.key.write_text('ab' * 32)
        self.key.chmod(0o600)
        self.lock = self.freeze_source()
        self.fresh_checkout(self.target)
        self.archive = self.directory / 'release.tar.gz'

    def write(self, root, name, data):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
        return p

    def fresh_checkout(self, root):
        self.write(root, f'spec/standard_cases/{self.case}.yaml', 'id: X-TEST\nversion: fixture\n')
        self.write(root, f'cases/{self.case}/harness/stages.py', '# identical case implementation\n')
        oj = {'case_id': self.case, 'judge': {'activation': 'awaiting_data', 'seeds': [11]},
              'data': {'sources': [{'name': 'fixture', 'verified': True}], 'hidden': {'sha256_plain': 'pending'}}}
        self.write(root, f'cases/{self.case}/case/oj.yaml', yaml.safe_dump(oj))

    def freeze_source(self):
        self.fresh_checkout(self.source)
        public = self.write(self.source, f'sandbox/data/{self.case}/train.bin', b'fixed-public-data')
        model = self.write(self.source, f'sandbox/models/{self.case}/model/weights.bin', b'fixed-weights').parent
        self.write(self.source, f'sandbox/models/{self.case}/model/config.json', '{"width": 4}')
        arrays = io.BytesIO()
        np.savez(arrays, x=np.arange(8), y=np.arange(8) + 1)
        plain = arrays.getvalue()
        hidden = self.write(self.source, f'sandbox/hidden/{self.case}/hidden.npz.enc',
                            hidden_store.encrypt_bytes(hidden_store.read_key(self.key), plain))
        lock = {'case_id': self.case, 'activation': 'active', 'synthetic': False,
                'public_dir': str(public.parent.relative_to(self.source)),
                'public': [{'path': str(public.relative_to(self.source)), 'sha256': sha256_file(public)}],
                'hidden': {'path': str(hidden.relative_to(self.source)), 'sha256_plain': hashlib.sha256(plain).hexdigest(), 'rows': 8},
                'models_dir': str(model.parent.relative_to(self.source)),
                'models': [{'name': 'model', 'path': str(model.relative_to(self.source)), 'tree_sha256': tree_hash(model)}],
                'secret_seed': {'env': 'ABENCH_TEST_SEED', 'escrowed': True}}
        self.write(self.source, f'cases/{self.case}/case/data_lock.yaml', yaml.safe_dump(lock))
        path = self.source / f'cases/{self.case}/case/oj.yaml'
        oj = yaml.safe_load(path.read_text())
        oj['data'].update({k: copy.deepcopy(v) for k, v in lock.items() if k in bundle.FIELDS})
        oj['judge']['activation'] = 'active'
        path.write_text(yaml.safe_dump(oj))
        self.write(self.source, 'private/seeds/X-TEST.json', '{"seed": "51337"}')
        return lock

    def rewrite_archive(self, mutate):
        output = self.directory / 'tampered.tar.gz'
        with tarfile.open(self.archive) as source:
            entries = {m.name: source.extractfile(m).read() for m in source if m.isfile()}
        mutate(entries)
        with tarfile.open(output, 'w:gz') as target:
            for name, data in entries.items():
                info = tarfile.TarInfo(name); info.size = len(data)
                target.addfile(info, io.BytesIO(data))
        return output

    def test_round_trip_preserves_exact_data_and_model_identity_without_secrets(self):
        before = {str(p.relative_to(self.source)): sha256_file(p) for p in self.source.rglob('*') if p.is_file()}
        contract = (self.target / f'cases/{self.case}/case/oj.yaml').read_bytes()
        release = bundle.export_bundle(self.source, [self.case], self.archive, key=self.key)
        with tarfile.open(self.archive) as tf:
            names = tf.getnames()
            self.assertFalse(any('seeds/' in p or p.endswith('.key') for p in names))
            self.assertNotIn(b'51337', tf.extractfile(bundle.MANIFEST).read())
        result = bundle.import_bundle(self.target, self.archive, self.key, expected_id=release['data_release_id'])
        self.assertEqual(result['cases'][0]['data_identity'], data_identity(self.case, self.lock))
        self.assertEqual(bundle.verify(self.target, [self.case], self.key)[0]['data_identity'], data_identity(self.case, self.lock))
        for path in (f'sandbox/data/{self.case}/train.bin', f'sandbox/hidden/{self.case}/hidden.npz.enc',
                     f'sandbox/models/{self.case}/model/weights.bin'):
            self.assertEqual((self.source / path).read_bytes(), (self.target / path).read_bytes())
            self.assertEqual((self.target / path).stat().st_mode & 0o777,
                             0o600 if '/hidden/' in path else 0o644)
        for path in (f'sandbox/data/{self.case}', f'sandbox/models/{self.case}/model'):
            self.assertEqual((self.target / path).stat().st_mode & 0o777, 0o755)
        after = {str(p.relative_to(self.source)): sha256_file(p) for p in self.source.rglob('*') if p.is_file() and 'sandbox/.prepare/' not in str(p.relative_to(self.source))}
        self.assertEqual(before, after)
        # Only the lock is written; the effective contract overlays it on the unchanged oj.yaml.
        self.assertEqual((self.target / f'cases/{self.case}/case/oj.yaml').read_bytes(), contract)
        from catalog import effective_oj
        self.assertEqual(effective_oj(self.case, self.target)['judge']['activation'], 'active')

    def test_model_free_bundle_requires_matching_existing_models(self):
        bundle.export_bundle(self.source, [self.case], self.archive, include_models=False)
        with self.assertRaisesRegex(ValueError, 'matching frozen model'):
            bundle.import_bundle(self.target, self.archive, self.key)
        shutil.copytree(self.source / f'sandbox/models/{self.case}', self.target / f'sandbox/models/{self.case}')
        bundle.import_bundle(self.target, self.archive, self.key)
        self.assertEqual(bundle.verify(self.target, [self.case], self.key)[0]['data_identity'], data_identity(self.case, self.lock))

    def test_different_encryption_nonce_does_not_change_logical_identity(self):
        other = copy.deepcopy(self.lock)
        other['hidden']['path'] = 'different/hidden.enc'
        other['activation'] = 'awaiting_data'
        other['calibration'] = {'run_id': 'another-machine'}
        other['public_dir'] = 'relocated/public'
        other['public'][0]['path'] = 'relocated/public/train.bin'
        other['models'][0]['path'] = 'relocated/model'
        self.assertEqual(data_identity(self.case, self.lock), data_identity(self.case, other))
        other['hidden']['sha256_plain'] = 'f' * 64
        self.assertNotEqual(data_identity(self.case, self.lock), data_identity(self.case, other))
        for kind, field in (('public', 'sha256'), ('models', 'tree_sha256')):
            changed = copy.deepcopy(self.lock)
            changed[kind][0][field] = 'd' * 64
            self.assertNotEqual(data_identity(self.case, self.lock), data_identity(self.case, changed))

    def test_same_release_repairs_missing_data_and_rolls_back_a_failed_install(self):
        bundle.export_bundle(self.source, [self.case], self.archive)
        bundle.import_bundle(self.target, self.archive, self.key)
        public = self.target / f'sandbox/data/{self.case}/train.bin'
        public.unlink()
        bundle.import_bundle(self.target, self.archive, self.key)
        self.assertEqual(public.read_bytes(), b'fixed-public-data')
        public.write_bytes(b'preexisting-damage')
        oj = self.target / f'cases/{self.case}/case/oj.yaml'
        before = oj.read_bytes()
        original = bundle.Publication.publish
        def fail(publication, mappings, before_commit=None, last=()):
            def reject():
                raise RuntimeError('injected install failure')
            return original(publication, mappings, before_commit=reject, last=last)
        with patch.object(bundle.Publication, 'publish', fail), self.assertRaisesRegex(RuntimeError, 'install failure'):
            bundle.import_bundle(self.target, self.archive, self.key)
        self.assertEqual(public.read_bytes(), b'preexisting-damage')
        self.assertEqual(oj.read_bytes(), before)

    def test_checksum_wrong_key_wrong_release_and_changed_code_never_publish(self):
        release = bundle.export_bundle(self.source, [self.case], self.archive)
        before = (self.target / f'cases/{self.case}/case/oj.yaml').read_bytes()
        bad = self.rewrite_archive(lambda files: files.__setitem__(f'sandbox/data/{self.case}/train.bin', b'changed'))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            bundle.import_bundle(self.target, bad, self.key)
        with self.assertRaisesRegex(ValueError, 'requested data release'):
            bundle.import_bundle(self.target, self.archive, self.key, expected_id='0' * 64)
        wrong = self.directory / 'wrong.key'; wrong.write_text('cd' * 32)
        with self.assertRaises(ValueError):
            bundle.import_bundle(self.target, self.archive, wrong)
        self.assertEqual(before, (self.target / f'cases/{self.case}/case/oj.yaml').read_bytes())
        self.assertFalse((self.target / 'sandbox/data').exists())
        self.write(self.target, f'cases/{self.case}/harness/stages.py', '# different implementation')
        with self.assertRaisesRegex(ValueError, 'matching case code'):
            bundle.import_bundle(self.target, self.archive, self.key, expected_id=release['data_release_id'])

    def test_an_existing_different_release_and_undeclared_files_are_rejected(self):
        bundle.export_bundle(self.source, [self.case], self.archive)
        lock = copy.deepcopy(self.lock); lock['hidden']['sha256_plain'] = 'e' * 64
        self.write(self.target, f'cases/{self.case}/case/data_lock.yaml', yaml.safe_dump(lock))
        with self.assertRaisesRegex(ValueError, 'different frozen release'):
            bundle.import_bundle(self.target, self.archive, self.key)
        (self.target / f'cases/{self.case}/case/data_lock.yaml').unlink()
        def add_override(files):
            path = f'sandbox/data/{self.case}/overrides.json'
            body = b'{"steps": 1}'
            files[path] = body
            m = json.loads(files[bundle.MANIFEST])
            m['files'][path] = {'size': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
            files[bundle.MANIFEST] = json.dumps(m).encode()
        bad = self.rewrite_archive(add_override)
        with self.assertRaisesRegex(ValueError, 'undeclared frozen resources'):
            bundle.import_bundle(self.target, bad, self.key)

    def test_real_release_can_replace_unscored_synthetic_plumbing_data(self):
        bundle.export_bundle(self.source, [self.case], self.archive)
        old = copy.deepcopy(self.lock)
        old['synthetic'] = True
        old['activation'] = 'awaiting_data'
        old['hidden']['sha256_plain'] = 'e' * 64
        self.write(self.target, f'cases/{self.case}/case/data_lock.yaml', yaml.safe_dump(old))
        bundle.import_bundle(self.target, self.archive, self.key)
        lock = yaml.safe_load((self.target / f'cases/{self.case}/case/data_lock.yaml').read_text())
        self.assertFalse(lock['synthetic'])
        self.assertEqual(lock['data_identity'], data_identity(self.case, self.lock))

    def test_unsafe_archive_paths_and_unknown_output_destinations(self):
        bundle.export_bundle(self.source, [self.case], self.archive)
        bad = self.rewrite_archive(lambda files: files.__setitem__('../escape', b'bad'))
        with self.assertRaises(ValueError):
            bundle.import_bundle(self.target, bad, self.key)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            bundle.export_bundle(self.source, [self.case], self.archive)


if __name__ == '__main__':
    unittest.main()
