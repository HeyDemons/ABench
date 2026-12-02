"""The oracle's run lock records the hash of the reference recipe it started from."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from prepare import calibration_evidence as evidence


class ReferenceSourceHashTest(unittest.TestCase):
    def test_hash_covers_the_recipe_and_ignores_checkpoints_and_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / 'train.py').write_text('initial training recipe\n')
            first = evidence.reference_source_hash(source)
            (source / 'checkpoint').mkdir()
            (source / 'checkpoint' / 'weights.bin').write_bytes(b'trained weights')
            (source / '__pycache__').mkdir()
            (source / '__pycache__' / 'train.cpython-311.pyc').write_bytes(b'cache')
            self.assertEqual(evidence.reference_source_hash(source), first)
            (source / 'train.py').write_text('changed training recipe\n')
            self.assertNotEqual(evidence.reference_source_hash(source), first)

    def test_symlinked_reference_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / 'model.py').write_text('def predict(x): return x\n')
            (source / 'link.py').symlink_to(source / 'model.py')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                evidence.reference_source_hash(source)


if __name__ == '__main__':
    unittest.main()
