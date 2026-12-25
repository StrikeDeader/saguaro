#!/usr/bin/env python3
"""tools/test_review_lint.py - tools/review_lint.py against sample review files (the plan's four: pass, missing
table, MERGE with a missing row, missing rules line) plus the verdict/row rule's other edges and the CLI's
exit codes and one-line output.

The samples are written under scratch/ (gitignored) so the CLI runs read real files, as the supervisor's call
does. CPU only, no engine, no GPU. Run: python tools/test_review_lint.py
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import review_lint  # noqa: E402

LINT = ROOT / "tools" / "review_lint.py"

PASS = """# REVIEW-RESULT-test

MERGE

## Rules checked

Rules checked: VER-6, R10, R24

## Plan conformance

| Item | Status |
|------|--------|
| 1 | done (abc1234) |
| 2 | done (def5678) |
"""

MISSING_TABLE = """# REVIEW-RESULT-test

MERGE

## Rules checked

Rules checked: VER-6, R10, R24

No conformance section at all - the review skipped the table.
"""

MERGE_MISSING = """# REVIEW-RESULT-test

MERGE

Rules checked: VER-6

## Plan conformance

| Item | Status |
|------|--------|
| 1 | done (abc1234) |
| 2 | missing |
"""

NITS_DEFERRED = """# REVIEW-RESULT-test

MERGE-WITH-NITS

Rules checked: VER-6

## Plan conformance

| Item | Status |
|------|--------|
| 1 | done (abc1234) |
| 2 | deferred to the manager |
"""

FIX_FIRST_MISSING = """# REVIEW-RESULT-test

FIX-FIRST

Rules checked: VER-6

## Plan conformance

| Item | Status |
|------|--------|
| 1 | missing |
"""

MISSING_RULES = """# REVIEW-RESULT-test

MERGE

## Plan conformance

| Item | Status |
|------|--------|
| 1 | done (abc1234) |

The review never named the spec rules it checked.
"""

EMPTY_TABLE = """# REVIEW-RESULT-test

MERGE

Rules checked: VER-6

## Plan conformance

| Item | Status |
|------|--------|
"""


def run_cli(path):
    return subprocess.run(
        [sys.executable, str(LINT), str(path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )


class ReviewLintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "scratch").mkdir(exist_ok=True)
        cls.dir = Path(tempfile.mkdtemp(dir=str(ROOT / "scratch"), prefix="review_lint_test_"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return path

    def test_pass_review(self):
        self.assertIsNone(review_lint.lint(PASS))
        rc = run_cli(self.write("pass.md", PASS))
        self.assertEqual(rc.returncode, 0)
        self.assertEqual(rc.stdout.strip(), "OK")

    def test_missing_table(self):
        self.assertEqual(review_lint.lint(MISSING_TABLE), 'no "Plan conformance" table')
        rc = run_cli(self.write("notable.md", MISSING_TABLE))
        self.assertEqual(rc.returncode, 1)
        self.assertTrue(rc.stdout.startswith("FAIL: no \"Plan conformance\" table"))

    def test_merge_with_missing_row(self):
        reason = review_lint.lint(MERGE_MISSING)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("verdict MERGE but the Plan conformance row at line "))
        self.assertIn("missing", reason)
        rc = run_cli(self.write("mergemissing.md", MERGE_MISSING))
        self.assertEqual(rc.returncode, 1)
        self.assertIn("FAIL: verdict MERGE", rc.stdout)

    def test_merge_with_nits_deferred_row(self):
        reason = review_lint.lint(NITS_DEFERRED)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("verdict MERGE-WITH-NITS but the Plan conformance row at line "))
        self.assertIn("deferred", reason)

    def test_fix_first_with_missing_row_passes(self):
        # VER-6: a required item missing makes the verdict FIX-FIRST - that combination is the legal one
        self.assertIsNone(review_lint.lint(FIX_FIRST_MISSING))

    def test_missing_rules_line(self):
        self.assertEqual(review_lint.lint(MISSING_RULES), 'no "rules checked" line')
        rc = run_cli(self.write("norules.md", MISSING_RULES))
        self.assertEqual(rc.returncode, 1)
        self.assertTrue(rc.stdout.startswith("FAIL: no \"rules checked\" line"))

    def test_empty_conformance_table(self):
        self.assertEqual(review_lint.lint(EMPTY_TABLE), '"Plan conformance" table has no item rows')

    def test_prefixed_verdict_with_a_missing_row_fails(self):
        # (p0-review-lint MEDIUM-1: a verdict line with a blockquote / bullet / bold prefix was invisible -
        #  the regex allowed only whitespace + an optional `verdict:` label - so find_verdict returned None,
        #  the row check was skipped with it, and a MERGE review with a missing row PASSED)
        body = ("\nRules checked: VER-6\n\n## Plan conformance\n\n| Item | Status |\n|------|--------|\n"
                "| 1 | done (abc1234) |\n| 2 | missing |\n")
        for verdict_line in ("> VERDICT: MERGE", "- MERGE", "**MERGE**", "- **VERDICT:** MERGE",
                             "> - MERGE-WITH-NITS"):
            with self.subTest(verdict_line=verdict_line):
                text = "# REVIEW-RESULT-test\n\n" + verdict_line + body
                self.assertIsNotNone(review_lint.find_verdict(text.splitlines()), verdict_line)
                reason = review_lint.lint(text)
                self.assertIsNotNone(reason, verdict_line)
                self.assertTrue(reason.startswith("verdict MERGE"), reason)

    def test_a_review_with_no_verdict_fails(self):
        # (p0-review-lint INFO-1: a review with no recognisable verdict passed the lint - the row check was
        #  skipped silently with the verdict; a review must state its verdict)
        text = ("# REVIEW-RESULT-test\n\nRules checked: VER-6\n\n## Plan conformance\n\n| Item | Status |\n"
                "|------|--------|\n| 1 | done (abc1234) |\n")
        self.assertIsNone(review_lint.find_verdict(text.splitlines()))
        reason = review_lint.lint(text)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("no verdict line"), reason)

    def test_one_line_output_and_exit_codes(self):
        for name, text, rc_want in (
            ("pass.md", PASS, 0),
            ("notable.md", MISSING_TABLE, 1),
            ("mergemissing.md", MERGE_MISSING, 1),
            ("norules.md", MISSING_RULES, 1),
        ):
            with self.subTest(name=name):
                rc = run_cli(self.write(name, text))
                self.assertEqual(rc.returncode, rc_want)
                self.assertEqual(len(rc.stdout.strip().splitlines()), 1)

    def test_missing_file(self):
        rc = run_cli(self.dir / "nope.md")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("not found", rc.stdout)
        self.assertEqual(len(rc.stdout.strip().splitlines()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])