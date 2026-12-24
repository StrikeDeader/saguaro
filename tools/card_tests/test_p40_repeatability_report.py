#!/usr/bin/env python3
"""tools/card_tests/test_p40_repeatability_report.py - the rp1 table's comparison logic, CPU only: no
server, no card, no GPU.  Run: python -m unittest tools.card_tests.test_p40_repeatability_report -v
(or the module alone from tools/card_tests/).

The figures the plan asks for are pinned here on hand-built cells: all runs identical; two answers with a
known first difference; a prefix case (one run stopped at max_tokens); a tie broken to the first run's
sha; the reference-arm comparison's count and first position; runs.jsonl parsing (a half-written line is
an error, blank lines are not); and the rendered table carrying every arm, prompt and verdict.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p40_repeatability_report as rp   # noqa: E402


def probe(p, text, tokens=None, finish="stop", sha=None):
    import hashlib
    return {"p": p, "text": text, "sha": sha or hashlib.sha256(text.encode()).hexdigest()[:16],
            "tokens": len(text.split()) if tokens is None else tokens, "finish": finish}


def run_line(arm, run, probes):
    return {"arm": arm, "run": run, "ts": "2026-12-05T00:00:00Z", "gpu": "1:Tesla P40",
            "changes": {"env": {}, "args": []}, "probes": probes}


class FirstDifference(unittest.TestCase):
    def test_equal_is_none(self):
        self.assertIsNone(rp.first_difference("abc", "abc"))

    def test_mid_string(self):
        self.assertEqual(rp.first_difference("abcd", "abXd"), 2)

    def test_prefix(self):
        self.assertEqual(rp.first_difference("abc", "abcd"), 3)
        self.assertEqual(rp.first_difference("abcd", "abc"), 3)

    def test_empty_against_text(self):
        self.assertEqual(rp.first_difference("", "a"), 0)


class CellVerdict(unittest.TestCase):
    def test_all_identical(self):
        recs = [probe("p0", "OK") for _ in range(5)]
        v = rp.cell_verdict(recs)
        self.assertTrue(v["identical"])
        self.assertEqual(v["distinct"], 1)
        self.assertIsNone(v["first_diff"])
        self.assertEqual(v["n"], 5)

    def test_one_run_differs(self):
        recs = [probe("p0", "OK"), probe("p0", "OK"), probe("p0", "Ok"), probe("p0", "OK"), probe("p0", "OK")]
        v = rp.cell_verdict(recs)
        self.assertFalse(v["identical"])
        self.assertEqual(v["distinct"], 2)
        self.assertEqual(v["first_diff"], 1)

    def test_late_difference_position(self):
        recs = [probe("p0", "the cat sat"), probe("p0", "the cat sat"),
                probe("p0", "the cat sit"), probe("p0", "the cat sat"), probe("p0", "the cat sat")]
        v = rp.cell_verdict(recs)
        self.assertEqual(v["first_diff"], 9)

    def test_prefix_case_shorter_run(self):
        recs = [probe("p0", "one two three"), probe("p0", "one two three"),
                probe("p0", "one two"), probe("p0", "one two three"), probe("p0", "one two three")]
        v = rp.cell_verdict(recs)
        self.assertEqual(v["first_diff"], 7)

    def test_tie_breaks_to_first_run(self):
        a, b = probe("p0", "alpha"), probe("p0", "bravo")
        sha, text, _ = rp.majority([a, b])            # 1 vs 1: a tie, the first run's sha wins
        self.assertEqual(sha, a["sha"])
        self.assertEqual(text, "alpha")
        sha, text, _ = rp.majority([b, a])
        self.assertEqual(sha, b["sha"])
        sha, text, _ = rp.majority([a, b, b])         # a clear majority is not a tie
        self.assertEqual(sha, b["sha"])

    def test_empty_cell(self):
        v = rp.cell_verdict([])
        self.assertIsNone(v["identical"])
        self.assertEqual(v["n"], 0)


class VsReference(unittest.TestCase):
    def test_counts_and_positions(self):
        recs = [probe("p0", "the cat sat"), probe("p0", "the cat sat"),
                probe("p0", "the dog sat"), probe("p0", "the cat sat"), probe("p0", "the cat sat!")]
        sha, text = rp.majority(recs)[0], rp.majority(recs)[1]
        self.assertEqual(text, "the cat sat")
        differ, first = rp.vs_reference(recs, {"sha": sha, "text": text})
        self.assertEqual(differ, 2)
        self.assertEqual(first, 4)


class LoadRuns(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="rp1-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_blank_lines_skipped_and_malformed_stops(self):
        good = self.dir / "runs.jsonl"
        good.write_text(json.dumps(run_line("A", 1, [probe("p0", "OK")])) + "\n\n", encoding="utf-8")
        self.assertEqual(len(rp.load_runs(good)), 1)
        bad = self.dir / "bad.jsonl"
        bad.write_text(json.dumps(run_line("A", 1, [probe("p0", "OK")])) + "\n{oops\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            rp.load_runs(bad)


class CellsAndRender(unittest.TestCase):
    def setUp(self):
        self.runs = []
        for arm, env, argl in (("A", {}, []), ("B", {"SAGUARO_ELASTIC_SLOTS_GIVE": "0"}, []),
                               ("C", {}, [("--mtp-max-t", "1"), ("--suffix-draft", "0")]),
                               ("D", {"SAGUARO_ELASTIC_SLOTS_GIVE": "0"},
                                [("--mtp-max-t", "1"), ("--suffix-draft", "0")]),
                               ("E", {}, [("--suffix-draft", "0"), ("--spec-min-p", "0")])):
            for run in range(1, 6):
                probes = [probe("p0", "OK", 1), probe("p4", "the cat sat on the mat", 6)]
                if arm in ("C", "D") and run == 3:
                    probes[0] = probe("p0", "Ok", 1)      # the no-draft arm's one odd run
                self.runs.append(run_line(arm, run, probes))

    def test_cells_groups_by_arm_and_prompt_in_run_order(self):
        per, order = rp.cells(self.runs)
        self.assertEqual(order[0], "A")
        self.assertEqual(len(per[("A", "p0")]), 5)
        # the odd run of C and D is run 3, and the cell keeps run order
        self.assertNotEqual(per[("C", "p0")][2]["sha"], per[("C", "p0")][0]["sha"])
        self.assertEqual(per[("C", "p0")][2]["text"], "Ok")

    def test_render_carries_every_arm_prompt_and_verdict(self):
        text = rp.render(self.runs)
        for arm in "ABCDE":
            self.assertIn(arm, text)
        for p in ("p0", "p4"):
            self.assertIn(p, text)
        self.assertIn("NO", text)          # C and D have a NO cell (the odd run)
        self.assertIn("yes", text)         # A, B, E identical
        self.assertIn("vs-C", text)

    def test_render_ref_missing_is_tolerated(self):
        text = rp.render([r for r in self.runs if r["arm"] != "C"])
        self.assertIn("arm A", text)


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    here = Path(__file__).resolve().parent
    scratch = here.parent.parent / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


if __name__ == "__main__":
    unittest.main()