"""Repairing the evaluator reference must not silently change the agent's public starting point."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_standard_cases as builder


class PublicBaselineBoundaryTest(unittest.TestCase):
    def test_generation_preserves_published_baseline_and_does_not_expose_new_reference_helpers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / 'cases/U-DLM-005'
            baseline = case / 'harness/baseline'
            baseline.mkdir(parents=True)
            (baseline / 'sampler.py').write_text('# original published sampler\n')
            (case / 'harness/stages.py').write_text('# unchanged judge stages\n')
            (case / 'harness/metrics.py').write_text('# unchanged metrics\n')
            example = case / 'example_submission'
            example.mkdir()
            (example / 'sampler.py').write_text('# repaired evaluator reference\n')
            (example / 'helper.py').write_text('# reference-only helper\n')
            with patch.object(builder, 'ROOT', root):
                builder.build(ROOT / 'spec/cases/U-DLM-005.yaml', check=False)
                self.assertEqual(builder.build(ROOT / 'spec/cases/U-DLM-005.yaml', check=True), [])
            self.assertEqual((baseline / 'sampler.py').read_text(), '# original published sampler\n')
            self.assertFalse((baseline / 'helper.py').exists())
            import yaml
            oj = yaml.safe_load((case / 'case/oj.yaml').read_text())
            self.assertNotIn('harness/baseline/helper.py', oj['agent_visible']['interface'])

    def test_new_case_can_bootstrap_a_baseline_but_an_existing_empty_directory_is_not_refilled(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            example = case / 'example_submission'
            example.mkdir()
            source = example / 'sampler.py'
            source.write_text('# initial reference\n')
            target = case / 'harness/baseline/sampler.py'
            self.assertEqual(builder.baseline_sources(case, {'show_baseline': True}), {target: source})
            target.parent.mkdir(parents=True)
            self.assertEqual(builder.baseline_sources(case, {'show_baseline': True}), {})


if __name__ == '__main__':
    unittest.main()
