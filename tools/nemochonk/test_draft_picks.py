#!/usr/bin/env python3
"""tools/nemochonk/test_draft_picks.py - draft_picks.py's parsing and arithmetic on canned traces, no card, no
server, no GPU (the plan: the tool reads a saved run; the card run is the manager's).

What is pinned:
  parse    a DT1 line with and without q, blanks and #-comments skipped, and every refusal (a non-DT1 line, a
           wrong field count, a non-int figure, a drafts/picks/q list of the wrong length, an accepted prefix
           outside 0..w-1, and - the load-bearing one - a line whose claimed acc disagrees with the prefix its
           own drafts and picks give)
  summarize  the per-position offered / matched / reached figures and the run-wide acceptance on hand-built step
           lists whose right answers are worked out by hand, including the case a deep position is offered but
           its prefix never reaches it (an early rejection), and the q means split match vs miss
  report   format_report's headline and per-position lines, the deep-worse note, and the empty-trace message
  main     the tool end to end on a temp trace file (exit 0, the report on stdout, --json written), and exit 2
           on a missing file and on a malformed one

A step's picks[0] is the trunk's pick after the anchor: for the first draft to be accepted it must equal
drafts[0].  The hand-built lists below keep that in mind (a prefix of k means drafts[i] == picks[i] for every
i < k and drafts[k] != picks[k]).

Run: /opt/llm/saguaro/.venv/bin/python tools/nemochonk/test_draft_picks.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))

import draft_picks as DP   # noqa: E402


def step(pos, anchor, drafts, picks, q=None):
    """A step dict as parse_trace would give it (acc derived the way the parser derives it)."""
    w = 1 + len(drafts)
    acc = 0
    while acc < w - 1 and drafts[acc] == picks[acc]:
        acc += 1
    return {"pos": pos, "anchor": anchor, "w": w, "acc": acc, "drafts": list(drafts), "picks": list(picks), "q": q}


class ParseTest(unittest.TestCase):
    def test_valid_line_without_q(self):
        # w 4, drafts [101,202,303], picks [101,202,404,999]: prefix 2 (101,202 match, 303 vs 404 not)
        r = DP.parse_line("DT1 512 7 4 2 101,202,303 101,202,404,999")
        self.assertEqual(r["pos"], 512)
        self.assertEqual(r["anchor"], 7)
        self.assertEqual(r["w"], 4)
        self.assertEqual(r["acc"], 2)
        self.assertEqual(r["drafts"], [101, 202, 303])
        self.assertEqual(r["picks"], [101, 202, 404, 999])
        self.assertIsNone(r["q"])

    def test_valid_line_with_q(self):
        r = DP.parse_line("DT1 9 1 2 1 55 55,77 0.9")
        self.assertEqual(r["drafts"], [55])
        self.assertEqual(r["picks"], [55, 77])
        self.assertEqual(r["q"], [0.9])

    def test_blank_and_comment_skipped(self):
        self.assertIsNone(DP.parse_line(""))
        self.assertIsNone(DP.parse_line("   "))
        self.assertIsNone(DP.parse_line("# a comment"))

    def test_non_dt1_refused(self):
        with self.assertRaises(DP.TraceError):
            DP.parse_line("XX 1 2 3 4 5 6")

    def test_wrong_field_count_refused(self):
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 1 2 3 4 5")          # 5 fields
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 1 2 3 4 5 6 7 8")    # 8 fields

    def test_non_int_refused(self):
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 x 2 3 4 5 6")

    def test_wrong_list_lengths_refused(self):
        with self.assertRaises(DP.TraceError):   # drafts not w-1 (w 3, one draft)
            DP.parse_line("DT1 1 2 3 1 10 2,3,4")
        with self.assertRaises(DP.TraceError):   # picks not w (w 2, one pick)
            DP.parse_line("DT1 1 2 2 1 10 2")

    def test_acc_out_of_range_refused(self):
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 1 2 2 5 10 2,3")   # acc 5 > w-1 = 1

    def test_acc_disagrees_with_prefix_refused(self):
        # drafts [10, 11], picks [10, 11, 99]: the prefix is 2 (both match), but the line claims acc 1
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 1 2 3 1 10,11 10,11,99")

    def test_q_wrong_length_refused(self):
        # everything else consistent (prefix 2 = acc 2); only q's length (1, want w-1 = 2) is wrong
        with self.assertRaises(DP.TraceError):
            DP.parse_line("DT1 1 2 3 2 10,11 10,11,99 0.5")

    def test_parse_trace_collects_and_stops_at_bad(self):
        text = "# header\n\nDT1 1 2 2 1 10 10,99\nDT1 3 4 2 0 10 4,99\n"
        steps = DP.parse_trace(text)
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["acc"], 1)
        self.assertEqual(steps[1]["acc"], 0)
        with self.assertRaises(DP.TraceError):
            DP.parse_trace("DT1 1 2 2 1 10 10,99\ngarbage\n")


class SummarizeTest(unittest.TestCase):
    def test_hand_worked_rates(self):
        # three width-3 steps (2 drafts each); the first draft (position 1) always matches, the second sometimes.
        #   s1: drafts [101,202] picks [101,202,404] -> prefix 2 (101,202 match)
        #   s2: drafts [101,202] picks [101,505,303] -> prefix 1 (101 matches; 202 vs 505 not)
        #   s3: drafts [101,707] picks [101,202,404] -> prefix 1 (101 matches; 707 vs 202 not)
        # position 1: offered 3, matched 3, reached 3.
        # position 2: offered 3, matched 1 (only s1), reached 1 (only s1's prefix reached index 1).
        steps = [
            step(0, 1, [101, 202], [101, 202, 404]),
            step(0, 1, [101, 202], [101, 505, 303]),
            step(0, 1, [101, 707], [101, 202, 404]),
        ]
        s = DP.summarize(steps)
        self.assertEqual(s["steps"], 3)
        self.assertEqual(s["offered"], 6)          # 3 steps x 2 draft positions each
        self.assertEqual(s["accepted"], 4)         # 2 + 1 + 1
        self.assertAlmostEqual(s["acceptance"], 4 / 6)
        self.assertAlmostEqual(s["mean_accepted_len"], 1 + 4 / 3)
        p1, p2 = s["per_position"]
        self.assertEqual((p1["offered"], p1["matched"], p1["reached"]), (3, 3, 3))
        self.assertEqual((p2["offered"], p2["matched"], p2["reached"]), (3, 1, 1))
        self.assertAlmostEqual(p1["match_rate"], 1.0)
        self.assertAlmostEqual(p2["match_rate"], 1 / 3)

    def test_deep_position_offered_but_never_reached(self):
        # an early rejection: position 1 mismatches every step, so the prefix is 0 everywhere and position 2 is
        # never reached - yet position 2 can still match raw (s2), which the matched figure shows.
        steps = [
            step(0, 1, [101, 202], [999, 888, 777]),   # pos1 101 vs 999 miss; pos2 202 vs 888 miss
            step(0, 1, [101, 202], [999, 202, 777]),   # pos1 101 vs 999 miss; pos2 202 vs 202 MATCH raw
        ]
        s = DP.summarize(steps)
        p1, p2 = s["per_position"]
        self.assertEqual((p1["offered"], p1["matched"], p1["reached"]), (2, 0, 0))
        self.assertEqual((p2["offered"], p2["matched"], p2["reached"]), (2, 1, 0))
        self.assertEqual(s["accepted"], 0)

    def test_q_split_match_miss(self):
        steps = [
            step(0, 1, [101, 202], [101, 999, 888], q=[0.8, 0.2]),   # pos1 match (q .8), pos2 miss (q .2)
            step(0, 1, [303, 404], [303, 777, 666], q=[0.6, 0.4]),   # pos1 match (q .6), pos2 miss (q .4)
        ]
        s = DP.summarize(steps)
        p1, p2 = s["per_position"]
        self.assertAlmostEqual(p1["q_match"], 0.7)   # (.8 + .6) / 2
        self.assertIsNone(p1["q_miss"])
        self.assertAlmostEqual(p2["q_miss"], 0.3)    # (.2 + .4) / 2
        self.assertIsNone(p2["q_match"])

    def test_empty(self):
        s = DP.summarize([])
        self.assertEqual(s["steps"], 0)
        self.assertIsNone(s["acceptance"])
        self.assertEqual(s["per_position"], [])

    def test_widths_histogram(self):
        steps = [step(0, 1, [101], [101, 202]), step(0, 1, [101, 202], [101, 202, 303])]
        s = DP.summarize(steps)
        self.assertEqual(s["widths"], {2: 1, 3: 1})

    def test_a_run_deeper_than_the_old_fixed_cap_is_not_truncated(self):
        # the review's N2: summarize() walked a fixed range(64) of positions, so a trace deeper than that dropped
        # its deep positions from offered/per_position while `accepted` still counted them - acceptance above 1.0.
        # offered, accepted and the per-position table must come from the widths the trace really carries.
        drafts = list(range(1000, 1070))          # 70 drafts, every one matching
        picks = list(range(1000, 1071))           # 71 picks: the prefix reaches all 70
        s = DP.summarize([step(0, 1, drafts, picks), step(1, 2, drafts, picks)])
        self.assertEqual(s["steps"], 2)
        self.assertEqual(s["offered"], 140)
        self.assertEqual(s["accepted"], 140)
        self.assertAlmostEqual(s["acceptance"], 1.0)
        self.assertLessEqual(s["acceptance"], 1.0)          # never above
        self.assertEqual(len(s["per_position"]), 70)        # every position, past the old cap
        self.assertEqual(s["per_position"][-1]["position"], 70)
        self.assertEqual((s["per_position"][-1]["offered"], s["per_position"][-1]["matched"]), (2, 2))
        self.assertAlmostEqual(s["mean_accepted_len"], 1.0 + 70.0)


class ReportTest(unittest.TestCase):
    def test_headline_and_positions(self):
        steps = [step(0, 1, [101, 202], [101, 202, 303])]   # both drafts match -> 2 offered, 2 accepted
        s = DP.summarize(steps)
        rep = DP.format_report(s)
        self.assertIn("1 steps", rep)
        self.assertIn("2 drafts offered", rep)
        self.assertIn("2 accepted", rep)
        self.assertIn("100.0%", rep)
        self.assertIn("pos", rep)

    def test_empty_message(self):
        rep = DP.format_report(DP.summarize([]))
        self.assertIn("no decode steps", rep)

    def test_fall_note_present_when_deep_is_worse(self):
        # position 1 matches every step, position 3 never does -> the "raw agreement falls" note must appear
        steps = [
            step(0, 1, [101, 202, 303], [101, 202, 999, 888]),
            step(0, 1, [101, 202, 303], [101, 202, 888, 777]),
        ]
        rep = DP.format_report(DP.summarize(steps))
        self.assertIn("raw agreement falls", rep)

    def test_verbose_lists_steps(self):
        steps = [step(5, 7, [101, 202], [101, 999, 888])]   # first mismatch at draft 2 (index 1)
        rep = DP.format_report(DP.summarize(steps), verbose=True, steps=steps)
        self.assertIn("per step", rep)
        self.assertIn("pos 5 anchor 7", rep)
        self.assertIn("first mismatch at draft 2", rep)


class MainTest(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = DP.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_end_to_end_and_json(self):
        # line 1: w 4, drafts [101,202,303], picks [101,202,404,505] -> prefix 2; line 2: w 2, draft [5],
        # picks [5,77] -> prefix 1
        trace = "# saved run\nDT1 512 7 4 2 101,202,303 101,202,404,505\nDT1 516 999 2 1 5 5,77\n"
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "dt.txt"
            tp.write_text(trace, encoding="utf-8")
            jp = Path(d) / "sum.json"
            rc, out, err = self._run([str(tp), "--json", str(jp)])
            self.assertEqual(rc, 0, err)
            self.assertIn("2 steps", out)
            self.assertTrue(jp.exists())
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["steps"], 2)

    def test_missing_file_exit_2(self):
        rc, out, err = self._run(["/nonexistent/trace/file.txt"])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", err)

    def test_malformed_trace_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "dt.txt"
            tp.write_text("DT1 1 2 3 9 10 2,3\n", encoding="utf-8")   # acc 9 out of range
            rc, out, err = self._run([str(tp)])
            self.assertEqual(rc, 2)
            self.assertIn("draft-picks", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)