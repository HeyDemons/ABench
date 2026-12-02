"""Judge records beside evaluation.json: the append-only judge log and the stage outputs file (tools/judge_log.py)."""
import hashlib
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import judge_log  # noqa: E402
from judge_log import JudgeAttempt, NoAttempt, outputs_document, outputs_entry, read_log, summarize_array  # noqa: E402


def kernel_rows():
    """K-FUS-002 bench rows (has, worst, correct, t_new, m_new): a failed problem is inf/NaN."""
    return np.array([[1, 0.5, 1, 0.5, 5.0], [1, np.inf, 0, np.inf, np.nan], [0, np.inf, 0, np.inf, np.nan]])


class SummaryTests(unittest.TestCase):
    def test_non_finite_rows_strings_and_bytes_keep_their_values(self):
        rows = summarize_array(kernel_rows())
        self.assertEqual((rows['dtype'], rows['shape'], rows['nonfinite']), ('float64', [3, 5], 6))
        self.assertEqual(rows['values'][1][1], float('inf'))
        self.assertTrue(np.isnan(rows['values'][2][4]))
        self.assertEqual((rows['min'], rows['max']), (0.0, 5.0))           # over the finite values
        self.assertEqual(rows['sha256'], hashlib.sha256(np.ascontiguousarray(kernel_rows()).tobytes()).hexdigest())
        self.assertEqual(summarize_array(np.array(['a', 'bé']))['values'], ['a', 'bé'])
        self.assertEqual(summarize_array(np.array([b'x', b'\xff']))['values'], ['x', '�'])
        self.assertEqual(summarize_array(np.array([3, 7], np.int64))['values'], [3, 7])
        self.assertEqual(summarize_array(np.array(2.5))['values'], 2.5)
        # Python's json writes non-finite numbers as in evaluation.json, and reads them back
        self.assertEqual(json.loads(json.dumps(rows))['values'][1][3], float('inf'))

    def test_large_or_unusual_arrays_keep_their_identity_and_statistics_only(self):
        curve = np.linspace(0, 1, judge_log.INLINE_ELEMENTS + 1)
        summary = summarize_array(curve)
        self.assertNotIn('values', summary)
        self.assertIn('more than', summary['values_omitted'])
        self.assertEqual((summary['min'], summary['max'], summary['nonfinite']), (0.0, 1.0, 0))
        self.assertAlmostEqual(summary['mean'], 0.5)
        complex_summary = summarize_array(np.array([1 + 2j]))
        self.assertNotIn('values', complex_summary)
        self.assertIn('dtype', complex_summary['values_omitted'])

    def test_summarizing_changes_neither_the_outputs_nor_the_metrics(self):
        harness = ROOT / 'cases/K-FUS-002/harness'
        sys.path.insert(0, str(harness))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location('kfus_metrics_records', harness / 'metrics.py')
            metrics = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(metrics)
        finally:
            sys.path.remove(str(harness))
        outputs = {'reference': {'rows': np.array([[2.0, 1.0, 10.0], [4.0, np.nan, 10.0], [1.0, 1.0, 10.0]])},
                   'bench': {'rows': kernel_rows(), 'forbidden_api': np.array([0]), 'tampered': np.array([0])}}
        before = {s: {k: v.copy() for k, v in arrays.items()} for s, arrays in outputs.items()}
        expected = metrics.score(before, {}, {}, {})
        entry = outputs_entry('submission', 0, 7, {'status': 'ok', 'outputs': outputs})
        for stage, arrays in outputs.items():
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, before[stage][key])
        self.assertEqual(json.dumps(metrics.score(outputs, {}, {}, {})), json.dumps(expected))
        self.assertEqual(entry['outputs']['bench']['rows']['values'][0], [1.0, 0.5, 1.0, 0.5, 5.0])
        self.assertEqual((entry['tag'], entry['seed'], entry['status']), ('submission', 7, 'ok'))

    def test_a_failed_run_keeps_the_outputs_of_the_stages_that_completed(self):
        entry = outputs_entry('baseline', 1, 3, {'status': 'runtime_error', 'failed_stage': 'bench',
                                                 'outputs': {'reference': {'rows': np.ones((2, 3))}}})
        self.assertEqual((entry['failed_stage'], list(entry['outputs'])), ('bench', ['reference']))

    def test_the_outputs_file_drops_the_largest_values_first_when_over_its_cap(self):
        big, small = np.arange(4000, dtype=np.float64), np.arange(10, dtype=np.float64)
        runs = [outputs_entry('submission', 0, 1, {'status': 'ok', 'outputs': {'run': {'curve': big, 'loss': small}}})]
        document = outputs_document('U-DLM-004', 'a1', runs, max_bytes=20_000)
        arrays = document['runs'][0]['outputs']['run']
        self.assertTrue(document['truncated'])
        self.assertNotIn('values', arrays['curve'])
        self.assertIn('larger than 20000 bytes', arrays['curve']['values_omitted'])
        self.assertEqual(arrays['loss']['values'], small.tolist())
        self.assertLessEqual(len(json.dumps(document)), 20_000)
        self.assertEqual(arrays['curve']['max'], 3999.0)                   # statistics stay
        self.assertFalse(outputs_document('U-DLM-004', 'a1', runs)['truncated'])


class AttemptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)

    def test_a_recorded_attempt_links_both_ways_and_keeps_its_outputs(self):
        with JudgeAttempt(self.run, by='abench judge', backend='docker', gpus='2,3', rejudge=None, case='K-FUS-002') as log:
            self.assertEqual(read_log(self.run)[0]['event'], 'start')       # before anything can fail
            log.outputs.append(outputs_entry('submission', 0, 1, {'status': 'ok', 'outputs': {'bench': {'rows': kernel_rows()}}}))
            evaluation = log.link({'verdict': 'evaluated', 'scorable': True})
            (self.run / 'evaluation.json').write_text(json.dumps(evaluation, indent=2))
            log.recorded(self.run / 'evaluation.json', evaluation)
        start, end = read_log(self.run)
        self.assertEqual((start['gpus'], start['backend'], start['by']), (['2', '3'], 'docker', 'abench judge'))
        self.assertEqual(evaluation['judge_attempt']['id'], start['attempt'])
        self.assertEqual((end['attempt'], end['outcome'], end['verdict']), (start['attempt'], 'recorded', 'evaluated'))
        self.assertEqual(end['evaluation']['sha256'], hashlib.sha256((self.run / 'evaluation.json').read_bytes()).hexdigest())
        ref = evaluation['judge_outputs']
        self.assertEqual(end['outputs'], ref)
        data = (self.run / ref['path']).read_bytes()
        self.assertEqual((hashlib.sha256(data).hexdigest(), len(data)), (ref['sha256'], ref['bytes']))
        document = json.loads(data)
        self.assertEqual((document['case_id'], document['judge_attempt']), ('K-FUS-002', start['attempt']))
        for path in (self.run / judge_log.LOG, self.run / ref['path']):      # operator-only, as attempt.json is
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path.name)
        self.assertEqual(document['runs'][0]['outputs']['bench']['rows']['values'][2][0], 0.0)

    def test_a_failed_or_interrupted_attempt_leaves_its_trace(self):
        for error, outcome in ((SystemExit('baseline failed (runtime_error)'), 'failed'),
                               (KeyboardInterrupt('signal 15'), 'interrupted')):
            with self.subTest(outcome=outcome), self.assertRaises(type(error)):
                with JudgeAttempt(self.run, by='runner', gpus=['1']) as log:
                    log.outputs.append({'tag': 'baseline', 'seed_index': 0, 'status': 'runtime_error', 'outputs': {}})
                    raise error
            end = read_log(self.run)[-1]
            self.assertEqual((end['event'], end['outcome'], end['exception_type']), ('end', outcome, type(error).__name__))
            self.assertIn(str(error), end['error'])
            self.assertTrue(end['traceback'][-1].startswith('tests/test_judge_records.py:'))
            self.assertTrue((self.run / end['outputs']['path']).is_file())  # what the stages returned before it failed
            self.assertNotIn('evaluation', end)
        self.assertFalse((self.run / 'evaluation.json').exists())

    def test_an_attempt_stopped_just_after_writing_its_record_names_it(self):
        with self.assertRaises(KeyboardInterrupt):
            with JudgeAttempt(self.run, by='abench judge') as log:
                (self.run / 'evaluation.json').write_text(json.dumps(log.link({'verdict': 'evaluated'})))
                raise KeyboardInterrupt('signal 15')
        end = read_log(self.run)[-1]
        self.assertEqual((end['outcome'], end['verdict'], end['exception_type']), ('recorded', 'evaluated', 'KeyboardInterrupt'))

    def test_the_log_never_masks_the_judges_own_outcome(self):
        real = judge_log._append
        def broken_end(path, line):
            if line['event'] == 'end':
                raise OSError('No space left on device')
            real(path, line)
        with patch('judge_log._append', side_effect=broken_end), patch('sys.stderr'):
            with self.assertRaisesRegex(SystemExit, 'baseline failed'):
                with JudgeAttempt(self.run, by='runner'):
                    raise SystemExit('baseline failed')
            with JudgeAttempt(self.run, by='runner'):          # nor turns a judged run into a failure
                pass
        self.assertEqual([line['event'] for line in read_log(self.run)], ['start', 'start'])

    def test_an_outputs_file_is_never_replaced_and_its_failure_never_costs_the_evaluation(self):
        log = JudgeAttempt(self.run, by='runner')
        (self.run / f'judge_outputs-{log.id}.json').write_text('{}')    # e.g. left by something else
        log.outputs.append({'tag': 'submission', 'seed_index': 0, 'status': 'ok', 'outputs': {}})
        evaluation = log.link({'verdict': 'evaluated'})
        self.assertNotIn('judge_outputs', evaluation)
        self.assertEqual((self.run / f'judge_outputs-{log.id}.json').read_text(), '{}')
        log.end()
        end = read_log(self.run)[-1]
        self.assertIn('FileExistsError', end['outputs_error'])
        self.assertEqual(end['outcome'], 'no_record')

    def test_the_log_refuses_a_symbolic_link(self):
        (self.run / 'elsewhere').write_text('')
        (self.run / judge_log.LOG).symlink_to(self.run / 'elsewhere')
        with self.assertRaises(OSError):
            JudgeAttempt(self.run, by='abench judge')
        # The callers judge on without an entry (start_attempt): the link is still never followed.
        with patch('sys.stderr') as stderr:
            self.assertIsInstance(judge_log.start_attempt(self.run, by='abench judge'), NoAttempt)
        self.assertIn('judging without it', ''.join(call.args[0] for call in stderr.write.call_args_list))
        self.assertEqual((self.run / 'elsewhere').read_text(), '')

    def test_a_failed_read_back_of_the_record_is_noted_never_raised(self):
        with JudgeAttempt(self.run, by='runner') as log:
            evaluation = log.link({'verdict': 'evaluated'})
            log.recorded(self.run / 'evaluation.json', evaluation)          # not there to read back
        end = read_log(self.run)[-1]
        self.assertEqual((end['outcome'], end['verdict']), ('recorded', 'evaluated'))
        self.assertNotIn('sha256', end['evaluation'])
        self.assertIn('FileNotFoundError', end['evaluation']['sha256_error'])

    def test_no_attempt_records_nothing(self):
        with NoAttempt() as log:
            self.assertEqual(log.link({'verdict': 'evaluated'}), {'verdict': 'evaluated'})
            log.note(x=1)
            log.recorded(self.run / 'absent', {})
        self.assertEqual(list(self.run.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
