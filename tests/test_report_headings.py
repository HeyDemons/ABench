import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from validate_submission import report_heading_warnings, validate_submission_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ReportHeadingTest(unittest.TestCase):
    def test_a_result_word_in_a_heading_is_a_warning_not_a_format_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / 'submission'
            shutil.copytree(ROOT / 'cases/DS-GBM-001/example_submission', sub)
            self.assertEqual(report_heading_warnings(sub), [])
            html = sub / 'report/index.html'
            text = html.read_text()
            head = '<h2 class="ltx_title ltx_title_section">'
            i = text.index(head) + len(head)
            html.write_text(text[:i] + 'Tabular benchmarks and ' + text[i:])
            self.assertEqual(validate_submission_dir(sub, 'DS-GBM-001'), [])
            warnings = report_heading_warnings(sub)
            self.assertEqual(len(warnings), 1)
            self.assertIn('benchmark', warnings[0])


    def test_report_structure_and_reference_links_are_warnings(self):
        # As in X-DPO-006, FN-LTSF-005 and PH-MLIP-003: a missing ltx_document wrapper, a bibliography that is not
        # an ltx_bibitem list, and a reference without arxiv/doi/url leave the submission scorable.
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / 'submission'
            shutil.copytree(ROOT / 'cases/DS-GBM-001/example_submission', sub)
            html = sub / 'report/index.html'
            html.write_text(html.read_text().replace('ltx_document', 'document').replace('ltx_bibitem', 'item'))
            refs = sub / 'references.yaml'
            text = refs.read_text()
            for key in ('arxiv', 'doi', 'url'):
                text = text.replace(f'\n  {key}: ', f'\n  note_{key}: ', 1)
            refs.write_text(text)
            warnings = []
            self.assertEqual(validate_submission_dir(sub, 'DS-GBM-001', warnings), [])
            self.assertTrue(any('no element has class "ltx_document"' in w for w in warnings), warnings)
            self.assertTrue(any('is not counted as a report bibliography entry' in w and 'class="item"> lacks class '
                                '"ltx_bibitem"' in w for w in warnings), warnings)
            (sub / 'report/index.html').unlink()
            self.assertTrue(validate_submission_dir(sub, 'DS-GBM-001'))


if __name__ == '__main__':
    unittest.main()
