"""A run from before the unified task image is judged in it, with the environment change recorded."""
import contextlib
import copy
import hashlib
import io
from pathlib import Path
import shutil
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import catalog
from container_policy import resources_for


class UnifiedEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = 'DS-GBM-001'
        self.spec = self.root / 'spec/cases' / (self.case + '.yaml')
        self.oj_path = self.root / 'cases' / self.case / 'case/oj.yaml'
        harness = self.root / 'cases' / self.case / 'harness'
        for path in (self.spec.parent, self.oj_path.parent, harness):
            path.mkdir(parents=True)
        self.stage = harness / 'stages.py'
        self.stage.write_text('def train(): return 1\n')
        self.source = ('id: DS-GBM-001\nenvironment:\n  profile: cpu-sci\n  version: 1.0.0\n'
                       'resources:\n  gpus: 0\n  budget_tier: budget\n'
                       'judge:\n  seeds: [1, 2]\n')
        self.original = yaml.safe_load(self.source)
        self.spec.write_text(self.source)
        self.oj_path.write_text(yaml.safe_dump(self.original))
        shutil.copyfile(catalog.ROOT / 'spec/container_policy.yaml', self.root / 'spec/container_policy.yaml')
        self.frozen = {'id': self.case, 'spec_sha256': hashlib.sha256(self.source.encode()).hexdigest(),
                       'judge_sha256': catalog.judge_hash(self.case, self.root),
                       'environment': self.original['environment']}
        (self.root / 'spec/suites.yaml').write_text(yaml.safe_dump({
            'default_versions': {'all': '1.0.0'}, 'suites': {'all@1.0.0': {'cases': [self.frozen]}}}))
        self.record = {'case_id': self.case, 'run_config': {'suite': 'all@1.0.0',
                       'run_lock': {'case': catalog.case_lock(self.case, self.root)}}}
        migrated = self.source.replace('profile: cpu-sci', 'profile: abench').replace(
            'resources:\n', 'resources:\n  pids: 1024\n')
        self.spec.write_text(migrated)
        self.oj_path.write_text(yaml.safe_dump(yaml.safe_load(migrated)))

    @patch.dict(os.environ, {'ABENCH_STRICT': '0'})   # development mode
    def test_old_run_is_judged_in_the_unified_image_with_the_drift_recorded(self):
        current = yaml.safe_load(self.oj_path.read_text())
        with contextlib.redirect_stderr(io.StringIO()):
            drift = []
            self.assertEqual(catalog.check_run_lock(self.record, self.root, drift=drift), current)
            self.assertIn('differs from the frozen suite', drift[0])
            self.assertIn('environment cpu-sci@1.0.0 is now abench@1.0.0', drift[0])
            self.assertRegex(drift[1], r'changed since the run started \(.*environment.*\)')
            legacy = copy.deepcopy(self.record)                  # a record without a run lock
            del legacy['run_config']['run_lock']
            drift = []
            self.assertEqual(catalog.check_run_lock(legacy, self.root, drift=drift), current)
            self.assertEqual(len(drift), 1)
            self.assertIn('environment cpu-sci@1.0.0 is now abench@1.0.0', drift[0])
        self.assertEqual(current['environment'], {'profile': 'abench', 'version': '1.0.0'})

    @patch.dict(os.environ, {'ABENCH_STRICT': '0'})   # development mode
    def test_other_changes_are_recorded_beside_the_environment(self):
        self.spec.write_text(self.spec.read_text().replace('seeds: [1, 2]', 'seeds: [7, 8]'))
        oj = yaml.safe_load(self.oj_path.read_text())
        oj['judge']['seeds'] = [7, 8]
        oj['resources']['pids'] = 8192
        self.oj_path.write_text(yaml.safe_dump(oj))
        self.stage.write_text('def train(): return 2\n')
        drift = []
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(catalog.check_run_lock(self.record, self.root, drift=drift), oj)
        self.assertIn('environment cpu-sci@1.0.0 is now abench@1.0.0', drift[0])
        self.assertIn('judge code differs', drift[0])
        self.assertRegex(drift[1], r'changed since the run started \(.*judge_sha256.*oj_sha256.*\)')

    @patch.dict(os.environ, {'ABENCH_STRICT': '1'})   # release mode
    def test_strict_mode_refuses_an_old_run_and_says_how_to_proceed(self):
        with self.assertRaisesRegex(ValueError, r'environment cpu-sci@1\.0\.0 is now abench@1\.0\.0.*'
                                                r'judge it without ABENCH_STRICT=1'):
            catalog.check_run_lock(self.record, self.root)

    @patch.dict(os.environ, {'ABENCH_STRICT': '0'})   # development mode
    def test_all_current_cases_share_one_image_and_keep_resource_limits(self):
        import images
        # The one exception (owner, 2026-11-25): E-VLA-003 runs in abench-lerobot, the task image plus lerobot, which
        # extends abench and keeps its resource defaults.
        derived = {'E-VLA-003': 'abench-lerobot'}
        defaults = yaml.safe_load((catalog.ROOT / 'spec/container_policy.yaml').read_text())['defaults']
        for profile in derived.values():
            self.assertEqual(images.profiles()[profile]['extends'], 'abench')
            self.assertEqual(defaults[profile], defaults['abench'])
        entries, key = catalog.suite_definition('all@2.2.13')
        for item in entries:
            with self.subTest(case=item['id']):
                profile = derived.get(item['id'], 'abench')
                version = images.image_version(profile)
                current = yaml.safe_load((catalog.ROOT / 'cases' / item['id'] / 'case/oj.yaml').read_text())
                drift = []
                with contextlib.redirect_stderr(io.StringIO()):
                    contract = catalog.check_run_lock({'case_id': item['id'], 'run_config': {'suite': key}},
                                                      drift=drift)
                self.assertEqual(current['environment'], {'profile': profile, 'version': version})
                self.assertEqual(contract, current)             # judged with today's contract and resources
                self.assertEqual(resources_for(contract), resources_for(current))
                self.assertIn(f"environment {item['environment']['profile']}@{item['environment']['version']} "
                              f'is now {profile}@{version}', drift[0])

if __name__ == '__main__':
    unittest.main()
