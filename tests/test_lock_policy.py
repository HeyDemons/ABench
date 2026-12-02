"""Development lock policy (ABENCH_STRICT unset): version drift is recorded and warned about, never blocking.

The strict counterparts (ABENCH_STRICT=1) are the release-mode tests in the files that own each site."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import abench
import catalog
import jobs
import oj_eval
import strictness
from agents import get_agent
from agents.runner import _select_gpus, run, verify_harness_version
from agents.scoring import apply_agent_attestation

class Development(unittest.TestCase):
    """Runs with ABENCH_STRICT removed, whatever the caller's shell sets, and captures the warnings."""
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('ABENCH_STRICT', None)
        strictness._warned.clear()
        stderr = contextlib.redirect_stderr(io.StringIO())
        self.stderr = stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)


class DevelopmentPolicyTest(Development):

    def test_switch(self):
        self.assertFalse(strictness.strict())
        self.assertEqual(strictness.policy_name(), 'development')
        self.assertEqual(strictness.enforce('drifted'), 'drifted')
        strictness.enforce('drifted')
        self.assertEqual(self.stderr.getvalue().count('drifted'), 1)            # warned once
        with patch.dict(os.environ, {'ABENCH_STRICT': '1'}):
            self.assertEqual(strictness.policy_name(), 'strict')
            with self.assertRaisesRegex(ValueError, 'drifted'):
                strictness.enforce('drifted')
        with patch.dict(os.environ, {'ABENCH_STRICT': 'yes'}):
            self.assertFalse(strictness.strict())

    def test_switch_never_reaches_the_agent_environment(self):
        from agents.workspace import agent_env
        args = SimpleNamespace(case='TC-FT-001', run_id='r', device='cpu', smoke=True, pass_env=[], backend='docker')
        paths = {name: Path('/abench') / name for name in ('home', 'tmp', 'view', 'workspace', 'submission', 'model',
                                                           'checkpoint')}
        with patch.dict(os.environ, {'ABENCH_STRICT': '1'}):
            env, _ = agent_env(args, paths)
        self.assertNotIn('ABENCH_STRICT', env)

    # S1
    def test_suite_drift_is_returned_and_marked(self):
        rows = catalog.load_catalog(only={'DS-GBM-001', 'TC-FT-001'})
        tampered = copy.deepcopy(rows)
        tampered[0]['environment']['version'] = 'future'
        tampered[0]['judge_sha256'] = '0' * 64
        selected, key = catalog.suite_cases(rows=tampered, only={r['id'] for r in rows})
        drifted = next(r for r in selected if r['id'] == tampered[0]['id'])
        self.assertEqual(drifted['suite_drift'], ['environment', 'judge_sha256'])
        self.assertNotIn('suite_drift', tampered[0])                          # the caller's rows are not modified
        self.assertTrue(all('suite_drift' not in r for r in selected if r['id'] != tampered[0]['id']))
        self.assertIn('differs from the frozen suite', self.stderr.getvalue())
        self.assertNotIn('suite_drift', catalog.snapshot(drifted))           # job entries keep the snapshot fields only
        # Typos still raise: an unknown suite, a case that is not a member, a member missing from the catalog.
        with self.assertRaisesRegex(ValueError, 'unknown suite'):
            catalog.suite_cases('all@1999.01', rows=rows)
        with self.assertRaisesRegex(ValueError, 'does not contain'):
            catalog.suite_cases(key, rows=rows, only={'NOT-A-CASE'})
        with self.assertRaisesRegex(ValueError, 'differs from the frozen suite'):
            catalog.suite_cases(key, rows=rows[1:], only={rows[0]['id']})

    def test_runner_records_suite_drift_and_policy(self):
        with tempfile.TemporaryDirectory() as raw:
            args = SimpleNamespace(case='TC-FT-001', timeout_seconds=5, suite='all', device='cpu', run_id='drift',
                                   backend='host', smoke=True, harness='mock', network=None, model=None, base_url=None,
                                   allow_private_model_endpoint=False, claude_model=None, dry_run=True, gpus=None,
                                   hidden_key_file=None, defer_evaluation=True, result_root=raw, papers_index=None,
                                   models_dir=None, image=None, pass_env=[], claude_effort=None,
                                   claude_max_budget_usd=None, attempt=1)
            row = {'id': args.case, 'suite_drift': ['spec_sha256']}
            def view(case, oj, target, **kwargs):
                target.mkdir(parents=True)
                return {}
            output = io.StringIO()
            with patch('catalog.suite_cases', Mock(return_value=([row], 'all@2.3.0'))), \
                    patch('catalog.snapshot', Mock(return_value={})), \
                    patch('sandbox_runner.build_agent_view', Mock(side_effect=view)), \
                    patch('sandbox_runner.paper_index_info', Mock(return_value=None)), \
                    patch('sandbox_runner.agent_prompt', Mock(return_value='test prompt')), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(run(args), 0)
        config = json.loads(output.getvalue())['run_config']
        self.assertEqual(config['suite_drift'], ['spec_sha256'])
        self.assertEqual(config['lock_policy'], 'development')

    # S6
    def test_cli_version_mismatch_is_recorded_and_the_run_continues(self):
        for output, reason in ((b'0.0.1', 'does not match'), (b'could not read version', 'unrecognized')):
            with self.subTest(output=output), tempfile.TemporaryDirectory() as raw:
                def execute(probe, env, timeout, out, err):
                    out.write_bytes(output)
                    err.write_bytes(b'')
                    return 'succeeded', 0
                record = verify_harness_version(get_agent('gemini'), SimpleNamespace(),
                                                SimpleNamespace(execute=execute), {}, Path(raw))
                self.assertFalse(record['verified'])
                self.assertIn(reason, record['error'])
                self.assertEqual(json.loads((Path(raw) / 'harness_version.json').read_text()), record)
                self.assertIn(reason, self.stderr.getvalue())
        with tempfile.TemporaryDirectory() as raw:                       # a broken CLI still stops the run
            def broken(probe, env, timeout, out, err):
                out.write_bytes(b'')
                err.write_bytes(b'')
                return 'failed', 127
            with self.assertRaisesRegex(ValueError, 'did not finish'):
                verify_harness_version(get_agent('gemini'), SimpleNamespace(), SimpleNamespace(execute=broken), {},
                                       Path(raw))

    # S7
    def test_nonreference_gpu_needs_no_flag(self):
        row = next(r for r in catalog.load_catalog(only={'A-LIN-002'}))
        inventory = [{'index': '0', 'class': 'other', 'idle': True}, {'index': '1', 'class': 'other', 'idle': False}]
        self.assertEqual(jobs.compatible_gpus(row, inventory), ['0'])
        self.assertIsNone(jobs.skip_reason(row, inventory, cpu_count=64))
        pool = jobs.ResourcePool(inventory, lock_dir=Path(tempfile.mkdtemp()))
        self.addCleanup(shutil.rmtree, pool.lock_dir)
        self.assertEqual(pool.acquire('entry', row), ['0'])
        pool.release('entry')
        args = SimpleNamespace(gpus='0', allow_nonreference_gpu=False)
        with patch('jobs.gpu_inventory', return_value=[dict(inventory[0], free_memory_mb=49000, utilization=0)]):
            selected, _, gpu_class_matches = _select_gpus(args, row['oj'], False)
        self.assertEqual([g['index'] for g in selected], ['0'])
        self.assertFalse(gpu_class_matches)                                     # still recorded
        with patch('jobs.gpu_inventory', return_value=inventory[1:]):          # a busy card is still refused
            with self.assertRaisesRegex(ValueError, 'sufficient free'):
                _select_gpus(SimpleNamespace(gpus='1', allow_nonreference_gpu=False), row['oj'], False)

    # S8
    def test_doctor_reports_the_image_lock_without_requiring_it(self):
        info = {'ServerVersion': '27', 'OSType': 'linux', 'Architecture': 'x86_64', 'SecurityOptions': [],
                'MemoryLimit': True, 'CpuCfsQuota': True, 'PidsLimit': True}
        def fake_run(command, **kwargs):
            if command[:2] == ['docker', 'info']:
                return SimpleNamespace(returncode=0, stdout=json.dumps(info), stderr='')
            if any(str(part).endswith('tools/images.py') for part in command):
                return SimpleNamespace(returncode=1, stdout='', stderr='not locked')
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        for strict, ready in (('0', True), ('1', False)):
            output = io.StringIO()
            with self.subTest(strict=strict), patch.dict(os.environ, {'ABENCH_STRICT': strict}), \
                    patch('abench.subprocess.run', side_effect=fake_run), patch('jobs.gpu_inventory', return_value=[]), \
                    patch('abench.paper_index_check', return_value={'passed': True}), \
                    patch('images.resolve_image', return_value='image'), patch('runtime.probe.probe', return_value={}), \
                    contextlib.redirect_stdout(output):
                abench.doctor()
            checks = json.loads(output.getvalue())
            self.assertFalse(checks['image_lock']['passed'])
            self.assertEqual(checks['lock_policy'], 'strict' if strict == '1' else 'development')
            self.assertEqual(checks['ready_for_scoring'], ready)


class DevelopmentJudgeTest(Development):
    """S4, S5 and S11: an unlocked image is recorded, not unscored; calibration never gates scoring."""
    def setUp(self):
        super().setUp()
        self.record = {'harness': 'claude', 'run_mode': 'benchmark', 'isolation': 'container', 'status': 'succeeded',
                       'network': {'mode': 'none'}, 'budget': {'over_budget': False}, 'catalog': {'leaderboard': 'all'},
                       'sandbox': {'backend': 'docker', 'verified': True, 'resources_enforced': True,
                                   'platform': 'linux/amd64', 'image_attestation': {'locked': True},
                                   'hardware_matches': True,
                                   'harness_cli_version': {'verified': True, 'requested_version': '1',
                                                           'actual_version': '1'}}}

    def oj(self, activation='awaiting_data', synthetic=False, hashed=True):
        return {'environment': {'profile': 'abench', 'version': '1.0.0'}, 'resources': {'leaderboard': 'all'},
                'judge': {'kind': 'harness', 'activation': activation, 'device': 'cuda'},
                'data': {'synthetic': synthetic, 'hidden': {'sha256_plain': 'a' * 64 if hashed else ''}}}

    def evaluate(self, oj, locked=True, backend='docker'):
        launcher = SimpleNamespace(image='image@sha256:' + 'a' * 64, locked=locked, lock='published' if locked else None,
                                   digest='sha256:' + 'a' * 64, platform='linux/amd64', resources_enforced=True,
                                   records=[], input_record={}, hardware_matches=True, gpu_inventory=None)
        with tempfile.TemporaryDirectory() as raw, \
                patch.dict(os.environ, {'ABENCH_JUDGE_TOOLS_SHA256': ''}), \
                patch.object(oj_eval, 'validate_submission_dir', return_value=[]), \
                patch.object(oj_eval, 'report_heading_warnings', return_value=[]), \
                patch('judge_container.DockerStageLauncher.for_case', return_value=launcher), \
                patch.object(oj_eval, 'evaluate_harness', side_effect=lambda case, sub, key, oj, rec, **kwargs: rec):
            rec = oj_eval.evaluate('TC-FT-001', Path(raw), Path(raw) / 'key', backend=backend, oj=oj)
        rec.pop('_launcher', None)
        return rec

    # S4
    def test_unlocked_judge_image_is_recorded_and_scored(self):
        with patch.dict(os.environ, {'ABENCH_JUDGE_TOOLS_SHA256': ''}):
            dependency = oj_eval._dependency_attestation('image', locked=False)
            self.assertTrue(dependency['trusted'])
            self.assertFalse(dependency['image_locked'])
            self.assertEqual(dependency['lock_policy'], 'development')
            self.assertFalse(oj_eval._dependency_attestation()['trusted'])          # host judge: isolation, not a lock
        environment = oj_eval._environment_check('TC-FT-001', 'image', False, self.oj())
        self.assertTrue(environment['matches'])
        self.assertFalse(environment['image_locked'])
        self.assertFalse(oj_eval._environment_check('TC-FT-001', oj=self.oj())['matches'])
        rec = self.evaluate(self.oj('active'), locked=False)
        self.assertTrue(rec['scorable'], rec.get('scoreability_reason'))
        self.assertFalse(rec['judge_dependency']['image_locked'])
        rec = self.evaluate(self.oj('active'), backend='host')
        self.assertFalse(rec['scorable'])
        self.assertIn('host', rec['scoreability_reason'])

    # S5
    def test_unlocked_agent_images_and_unverified_cli_are_recorded_not_unscored(self):
        record = copy.deepcopy(self.record)
        record['sandbox']['image_attestation'] = {'locked': False}
        record['sandbox']['harness_cli_version'] = {'verified': False, 'requested_version': '1', 'actual_version': '0'}
        record['network'] = {'mode': 'egress', 'summary': {'chain_ok': True}}
        record['sandbox']['sidecar'] = {'image_attestation': {'locked': False}}
        result = apply_agent_attestation({'scorable': True, 'judge_dependency': {'image_lock': None}}, record)
        self.assertTrue(result['scorable'], result.get('scoreability_reason'))
        self.assertIn('image_locks', result)
        record['sandbox']['verified'] = False                                   # the container itself must verify
        result = apply_agent_attestation({'scorable': True}, record)
        self.assertFalse(result['scorable'])
        self.assertIn('agent container', result['scoreability_reason'])

    # S11
    def test_scoring_does_not_require_reference_calibration(self):
        for activation, calibrated in (('awaiting_data', False), ('active', True)):
            with self.subTest(activation=activation):
                rec = self.evaluate(self.oj(activation))
                self.assertTrue(rec['scorable'], rec.get('scoreability_reason'))
                self.assertIs(rec['reference_calibrated'], calibrated)
                self.assertNotIn('calibration', rec)
                self.assertEqual(rec['judge_isolation'], 'container')
        rec = self.evaluate(self.oj(hashed=False))                              # no frozen data: nothing to judge
        self.assertEqual(rec['verdict'], 'judge_pending')
        rec = self.evaluate(self.oj(synthetic=True))
        self.assertEqual(rec['verdict'], 'judge_pending')
        with patch.dict(os.environ, {'ABENCH_ALLOW_SYNTHETIC': '1'}):
            rec = self.evaluate(self.oj(synthetic=True))
        self.assertFalse(rec['scorable'])
        self.assertTrue(rec['synthetic_data'])
        self.assertIn('SYNTHETIC', rec['scoreability_reason'])

    def test_reference_calibration_runs_are_never_scored(self):
        for strict in ('0', '1'):
            with self.subTest(strict=strict), patch.dict(os.environ, {'ABENCH_STRICT': strict}):
                result = apply_agent_attestation({'scorable': True}, dict(self.record, harness='oracle'))
                self.assertFalse(result['scorable'])
                self.assertIn('reference calibration run', result['scoreability_reason'])


class DevelopmentContractTest(Development):
    """S2 and hard rule 2: a finished run is always judgeable, with what drifted recorded."""
    def setUp(self):
        super().setUp()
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
        source = ('id: DS-GBM-001\nenvironment:\n  profile: cpu-sci\n  version: 1.0.0\n'
                  'resources:\n  gpus: 0\n  budget_tier: budget\njudge:\n  seeds: [1, 2]\n')
        self.original = yaml.safe_load(source)
        self.spec.write_text(source)
        self.oj_path.write_text(yaml.safe_dump(self.original))
        shutil.copyfile(catalog.ROOT / 'spec/container_policy.yaml', self.root / 'spec/container_policy.yaml')
        frozen = {'id': self.case, 'spec_sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'judge_sha256': catalog.judge_hash(self.case, self.root), 'environment': self.original['environment']}
        (self.root / 'spec/suites.yaml').write_text(yaml.safe_dump({
            'default_versions': {'all': '1.0.0'},
            'suites': {'all@1.0.0': {'cases': [frozen]}, 'other@1.0.0': {'cases': []}}}))
        # An old-format record: an old suite version, a legacy environment and a recorded judge image lock.
        with patch('images.local_lock_entries',
                   return_value={'cpu-sci@1.0.0': {'linux/amd64': {'image_id': 'sha256:legacy'}}}):
            self.lock = catalog.case_lock(self.case, self.root)
        self.assertIsNotNone(self.lock['judge_image_lock'])
        self.record = {'case_id': self.case, 'run_config': {'suite': 'all@1.0.0', 'run_lock': {'case': self.lock}}}
        migrated = source.replace('profile: cpu-sci', 'profile: abench').replace('resources:\n', 'resources:\n  pids: 1024\n')
        self.spec.write_text(migrated)
        self.oj_path.write_text(yaml.safe_dump(yaml.safe_load(migrated)))

    def test_old_record_with_a_legacy_environment_stays_judgeable(self):
        current = yaml.safe_load(self.oj_path.read_text())
        drift = []
        # judged with the current contract, in the unified image; the environment change is recorded
        self.assertEqual(catalog.check_run_lock(self.record, self.root, drift=drift), current)
        self.assertEqual(len(drift), 2)
        self.assertIn('environment cpu-sci@1.0.0 is now abench@1.0.0', drift[0])
        self.assertRegex(drift[1], r'changed since the run started \(.*environment.*judge_image_lock.*\)')

    def test_changed_case_falls_back_to_the_current_contract(self):
        self.stage.write_text('def train(): return 2\n')
        self.spec.write_text(self.spec.read_text().replace('seeds: [1, 2]', 'seeds: [7, 8]'))
        current = yaml.safe_load(self.oj_path.read_text())
        drift = []
        self.assertEqual(catalog.check_run_lock(self.record, self.root, drift=drift), current)
        self.assertIn('differs from the frozen suite', drift[0])
        self.assertRegex(drift[1], r'changed since the run started \(.*environment.*judge_sha256.*\)')
        for config, message in (({'suite': 'all@1999.01'}, 'unknown suite'), ({}, 'names no suite'),
                                ({'suite': 'other@1.0.0'}, 'does not contain')):
            with self.subTest(message=message):
                drift = []
                record = {'case_id': self.case, 'run_config': config}
                self.assertEqual(catalog.check_run_lock(record, self.root, drift=drift), current)
                self.assertIn(message, drift[0])

    def test_deferred_judge_records_contract_drift(self):
        self.stage.write_text('def train(): return 2\n')
        run = self.root / 'run'
        (run / 'submission').mkdir(parents=True)
        (run / 'submission' / 'model.py').write_text('def predict(x): return x\n')
        key = self.root / 'hidden.key'
        key.write_text('00' * 32 + '\n')
        key.chmod(0o600)
        record = dict(self.record, run_mode='benchmark', isolation='container', status='succeeded',
                      network={'mode': 'none'}, budget={'over_budget': False}, catalog={'leaderboard': 'all'},
                      sandbox={'backend': 'docker', 'verified': True, 'resources_enforced': True,
                               'platform': 'linux/amd64', 'image_attestation': {'locked': True},
                               'hardware_matches': True},
                      submission={'tree_sha256': oj_eval.tree_hash(run / 'submission')})
        (run / 'agent_run.json').write_text(json.dumps(record))
        real = catalog.check_run_lock
        with patch('catalog.check_run_lock', side_effect=lambda r, drift=None: real(r, self.root, drift=drift)), \
                patch('oj_eval.evaluate', return_value={'verdict': 'evaluated', 'scorable': True}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(abench.main(['judge', '--run', str(run), '--hidden-key-file', str(key)]), 0)
        evaluation = json.loads((run / 'evaluation.json').read_text())
        self.assertTrue(evaluation['scorable'])
        self.assertTrue(any('judge code differs' in note for note in evaluation['contract_drift']))


if __name__ == '__main__':
    unittest.main()
