#!/usr/bin/env python3
"""Static and mocked-network regression tests for reference integrity checks."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import validate_references  # noqa: E402


REPORT = """<article><section id='bib' class='ltx_bibliography'><ul>
<li id='bib.good' class='ltx_bibitem'>Good</li>
</ul></section><p><a href='#bib.good'>cite</a></p></article>"""


class ReferenceIntegrityTest(unittest.TestCase):
    def _write(self, ref_text: str) -> Path:
        root = Path(tempfile.mkdtemp())
        (root / "report").mkdir()
        (root / "report/index.html").write_text(REPORT, encoding="utf-8")
        path = root / "references.yaml"
        path.write_text(ref_text, encoding="utf-8")
        return path

    def test_static_valid_and_malformed_id(self) -> None:
        valid = self._write("""schema: abench.references/v2\nreferences:\n  - id: good\n    title: A paper\n    year: 2020\n    used_for: context\n    arxiv: "1234.56789"\n""")
        self.assertEqual(validate_references.check_file(valid, False, False, 1.0)["errors"], [])
        bad = self._write("""references:\n  - id: good\n    title: A paper\n    year: 2020\n    used_for: context\n    arxiv: "2202.05846-wrong"\n""")
        self.assertTrue(any("malformed arXiv" in x for x in validate_references.check_file(bad, False, False, 1.0)["errors"]))

    def test_title_mismatch_is_always_an_error(self) -> None:
        path = self._write("""references:\n  - id: good\n    title: Claimed optimizer title\n    year: 2020\n    used_for: context\n    arxiv: "1234.56789"\n""")
        mismatch = {"id": "good", "arxiv": "1234.56789", "registered_title": "Claimed optimizer title",
                    "canonical_title": "A completely different paper", "title_match": False}
        with patch.object(validate_references, "check_arxiv", return_value=mismatch):
            result = validate_references.check_file(path, True, False, 1.0)
        self.assertTrue(any("title mismatch" in x for x in result["errors"]))


class ReportStructureTest(unittest.TestCase):
    """The bibliography counts by its ltx_bibitem entries, whatever class its section carries; a missing structure is
    recorded as a warning (user, 2026-11-05)."""
    def warnings(self, html: str) -> list[str]:
        import shutil
        import validate_submission
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        shutil.copytree(ROOT / "cases/RS-SEQ-001/example_submission", root / "sub")
        (root / "sub/report/index.html").write_text(html, encoding="utf-8")
        errors: list[str] = []
        warnings: list[str] = []
        oj = validate_submission.load_oj("RS-SEQ-001")
        validate_submission.validate_report(root / "sub", "RS-SEQ-001", validate_submission.load_profiles(), errors, oj,
                                            warnings)
        self.assertEqual(errors, [])
        return warnings

    def check(self, html: str) -> list[str]:
        return [w for w in self.warnings(html) if "arXiv HTML structure" in w]

    def test_bibliography_in_an_ordinary_section_is_accepted_but_entries_are_expected(self) -> None:
        html = (ROOT / "cases/RS-SEQ-001/example_submission/report/index.html").read_text(encoding="utf-8")
        self.assertIn('class="ltx_bibliography"', html)
        self.assertEqual(self.check(html), [])
        self.assertEqual(self.check(html.replace('class="ltx_bibliography"', 'class="ltx_section"')), [])
        self.assertEqual(self.check(html.replace("ltx_bibitem", "ltx_item")),
                         ['report/index.html lacks arXiv HTML structure: no element has class "ltx_bibitem" (expected on '
                          'each bibliography entry: <li id="bib.<id in references.yaml>" class="ltx_bibitem">, as in the '
                          'report template); 5 element(s) with id "bib.…" lack it'])
        self.assertEqual(self.check(html.replace("ltx_document", "document")),
                         ['report/index.html lacks arXiv HTML structure: no element has class "ltx_document" (expected on '
                          'the element that wraps the whole report, e.g. <article class="ltx_document">, as in the report '
                          'template)'])

    def test_hints_name_the_element_that_comes_closest_and_what_it_lacks(self) -> None:
        """As in FN-LTSF-005's trial run: its <li id="bib.…"> entries lacked class ltx_bibitem, so every reference and
        citation was reported, by hints that did not say so. Each finding is still one warning; its text names the
        element and what it lacks."""
        html = (ROOT / "cases/RS-SEQ-001/example_submission/report/index.html").read_text(encoding="utf-8")
        entry = '<li id="bib.kang2018sasrec" class="ltx_bibitem">'
        self.assertIn(entry, html)
        expected = 'expected <li id="bib.kang2018sasrec" class="ltx_bibitem">'
        def bibliography(changed: str) -> list[str]:
            return [w for w in self.warnings(changed) if "arXiv HTML structure" not in w]
        self.assertEqual(bibliography(html), [])
        for replacement, found in (('<li id="bib.kang2018sasrec">', '<li id="bib.kang2018sasrec"> lacks class "ltx_bibitem"'),
                                   ('<li id="kang2018sasrec" class="ltx_bibitem">',
                                    '<li id="kang2018sasrec" class="ltx_bibitem"> lacks the "bib." id prefix'),
                                   ('<li id="kang2018sasrec">',
                                    '<li id="kang2018sasrec"> lacks class "ltx_bibitem" and lacks the "bib." id prefix'),
                                   ('<div id="bib.kang2018sasrec" class="ltx_bibitem">',
                                    '<div id="bib.kang2018sasrec" class="ltx_bibitem"> is a <div>, not an <li>')):
            with self.subTest(replacement=replacement):
                self.assertEqual(bibliography(html.replace(entry, replacement)), [
                    f"kang2018sasrec in references.yaml is not counted as a report bibliography entry: {found}; {expected}",
                    f"citation #bib.kang2018sasrec in the body does not resolve to a bibliography entry: {found}; {expected}"])
        self.assertEqual(bibliography(html.replace(entry, "<li>")), [
            f'kang2018sasrec in references.yaml does not appear in the report bibliography: no element has id '
            f'"bib.kang2018sasrec"; {expected}',
            f'citation #bib.kang2018sasrec in the body has no bibliography entry: no element has id "bib.kang2018sasrec"; '
            f'{expected}'])
        self.assertEqual(bibliography(html.replace(entry, '<li id="bib.extra" class="ltx_bibitem">x</li>' + entry)), [
            'report bibliography entry <li id="bib.extra"> is not registered in references.yaml; expected an entry with '
            'id: extra'])
        self.assertEqual(bibliography(html.replace('id="S2"', 'id="related"')), [
            'report/index.html lacks required anchor #S2: no element has id "S2" (expected <section id="S2" '
            'class="ltx_section">)'])


if __name__ == "__main__":
    unittest.main()
