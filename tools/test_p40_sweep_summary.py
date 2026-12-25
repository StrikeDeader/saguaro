#!/usr/bin/env python3
"""tools/test_p40_sweep_summary.py - PLAN-p40-sweep-batch, no card and no model: the P40 sweep's summary matcher
(tools/card_tests/p40_sweep.sh's wait_summary) reads a --batch (parallel > 1) config's requests, which 1.3.9 serves
in batch slots that never write the engine's "saguaro serve:" summary line (issue #4, comment 1215).  The matcher is
the pure region between its SUMMARY definition and the measure() python's MODEL line, extracted from the script and
run here (the house way: tools/test_p40_sweep_disk.py takes the shell functions the same way, so the test runs the
shipped code, not a copy).  Both log shapes and the precedence:

  * the serve: summary line's own 8 groups are unchanged (single-request configs read as before), including the
    cancelled read's "N of M" variant;
  * a batch slot's two lines - "slot S admitted beside the decoding slots: N prompt tokens (R reused) read in
    X ms ..." and, last, "slot S's answer done (...): M generated in Y ms (Z tok/s), ..." - become the same 8 groups
    (read tok/s = (N - R) / X), the slot's latest admitted line before its done wins;
  * the serve: line still matches first when both shapes are present;
  * a done without the slot's admitted line before it is None (wait_summary keeps waiting: the figures would
    come from the wrong request);
  * the engine's current source still writes the three line shapes the regexes match (engines/qfn/src/program/
    generate.cpp), so a reword fails here rather than as a 1800 s stall on the card.

    /opt/llm/saguaro/.venv/bin/python tools/test_p40_sweep_summary.py    (or python3; stdlib only)"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "tools" / "card_tests" / "p40_sweep.sh"
GENERATE_CPP = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"
BATCH_STATS_HPP = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "obs" / "batch_stats.hpp"


def matcher():
    """the shipped SUMMARY / BATCH_READ / BATCH_DONE / match_summary, extracted from p40_sweep.sh's embedded python."""
    src = SWEEP.read_text(encoding="utf-8")
    start = src.index("SUMMARY = re.compile")
    end = src.index("MODEL = json.load")
    ns = {"re": re}
    exec(src[start:end], ns)
    return ns


M = matcher()
match_summary = M["match_summary"]

SERVE = ("saguaro serve: prompt 8192 tokens = 0 reused + 8192 read in 8600 ms (952.6 tok/s), "
         "512 generated in 6000.0 ms (85.3 tok/s), drafts accepted 1 of 1, 0 checkpoints")
SERVE_8_GROUPS = ("8192", "0", "8192", "8600", "952.6", "512", "6000.0", "85.3")
# the reporter's own production figures (issue #4, comment 1215): 6,595 tokens read in 6,931 ms -> 951.5
BATCH = ("saguaro batch: slot 3 admitted beside the decoding slots: 6595 prompt tokens (0 reused) read in 6931 ms "
         "after 35 ms queued; the other slots decoded 12 rows during the read; first token 40 ms after its BGEN\n"
         "saguaro batch: slot 3's answer done (length): 256 generated in 330.5 ms (774.6 tok/s), drafts accepted 7 of 7\n")
BATCH_8_GROUPS = ("6595", "0", "6595", "6931", "951.5", "256", "330.5", "774.6")


class MatchSummaryTest(unittest.TestCase):
    # ---- the serve: shape: unchanged ---------------------------------------------------------------------------------
    def test_serve_line_gives_the_same_8_groups(self):
        self.assertEqual(match_summary(SERVE), SERVE_8_GROUPS)

    def test_serve_line_reused_and_cancelled_read_variants(self):
        line = ("saguaro serve: prompt 32768 tokens = 32768 reused + 0 of 32768 read in 800 ms (0.0 tok/s), "
                "8 generated in 90.0 ms (88.9 tok/s), drafts accepted 0 of 0, 2 checkpoints")
        self.assertEqual(match_summary(line), ("32768", "32768", "0", "800", "0.0", "8", "90.0", "88.9"))

    def test_serve_line_is_found_among_other_log_lines(self):
        self.assertEqual(match_summary("saguaro serve: warning: something\n" + SERVE + "\na later line\n"),
                         SERVE_8_GROUPS)

    # ---- the batch shape: the two slot lines become the same 8 groups ------------------------------------------------
    def test_batch_slot_lines_give_the_8_groups(self):
        self.assertEqual(match_summary(BATCH), BATCH_8_GROUPS)

    def test_batch_read_rate_is_new_tokens_over_read_ms(self):
        # the reporter's warm-up shape: 29 prompt tokens (0 reused) read in 364 ms -> 79.7 tok/s
        text = ("saguaro batch: slot 0 admitted beside the decoding slots: 29 prompt tokens (0 reused) read in "
                "364 ms after 35 ms queued; the other slots decoded 0 rows during the read; first token 1 ms "
                "after its BGEN\n"
                "saguaro batch: slot 0's answer done (length): 16 generated in 330.5 ms (48.4 tok/s), "
                "drafts accepted 7 of 7")
        self.assertEqual(match_summary(text), ("29", "0", "29", "364", "79.7", "16", "330.5", "48.4"))

    def test_batch_reused_tokens_count_as_read_only_once(self):
        text = ("saguaro batch: slot 1 admitted beside the decoding slots: 8192 prompt tokens (4096 reused) read "
                "in 4000 ms after 2 ms queued; the other slots decoded 0 rows during the read; first token 3 ms "
                "after its BGEN\n"
                "saguaro batch: slot 1's answer done (stop): 512 generated in 6000.0 ms (85.3 tok/s), "
                "drafts accepted 0 of 0")
        self.assertEqual(match_summary(text), ("8192", "4096", "4096", "4000", "1024.0", "512", "6000.0", "85.3"))

    def test_batch_latest_admitted_before_the_done_wins(self):
        text = ("saguaro batch: slot 2 admitted beside the decoding slots: 100 prompt tokens (0 reused) read in "
                "100 ms after 0 ms queued; the other slots decoded 0 rows during the read; first token 0 ms after "
                "its BGEN\n"
                "saguaro batch: slot 5 admitted beside the decoding slots: 200 prompt tokens (50 reused) read in "
                "200 ms after 0 ms queued; the other slots decoded 0 rows during the read; first token 0 ms after "
                "its BGEN\n"
                "saguaro batch: slot 2 admitted beside the decoding slots: 300 prompt tokens (0 reused) read in "
                "300 ms after 0 ms queued; the other slots decoded 0 rows during the read; first token 0 ms after "
                "its BGEN\n"
                "saguaro batch: slot 2's answer done (length): 64 generated in 500.0 ms (128.0 tok/s), "
                "drafts accepted 0 of 0")
        # the slot's own second admitted line (300), not the first (100) and not the other slot's (200)
        self.assertEqual(match_summary(text), ("300", "0", "300", "300", "1000.0", "64", "500.0", "128.0"))

    def test_batch_admitted_after_the_done_is_not_this_request(self):
        # the next request's admission already in the slice: the done's own read is gone, so None (keep waiting)
        text = ("saguaro batch: slot 0's answer done (length): 16 generated in 330.5 ms (48.4 tok/s), "
                "drafts accepted 7 of 7\n"
                "saguaro batch: slot 0 admitted beside the decoding slots: 29 prompt tokens (0 reused) read in "
                "364 ms after 35 ms queued; the other slots decoded 0 rows during the read; first token 1 ms "
                "after its BGEN")
        self.assertIsNone(match_summary(text))

    def test_batch_done_without_an_admitted_line_is_none(self):
        self.assertIsNone(match_summary("saguaro batch: slot 0's answer done (length): 16 generated in 330.5 ms "
                                        "(48.4 tok/s), drafts accepted 7 of 7"))

    def test_batch_other_slots_admitted_does_not_substitute(self):
        text = ("saguaro batch: slot 7 admitted beside the decoding slots: 29 prompt tokens (0 reused) read in "
                "364 ms after 35 ms queued; the other slots decoded 0 rows during the read; first token 1 ms after "
                "its BGEN\n"
                "saguaro batch: slot 0's answer done (length): 16 generated in 330.5 ms (48.4 tok/s), "
                "drafts accepted 7 of 7")
        self.assertIsNone(match_summary(text))

    # ---- precedence and empties ---------------------------------------------------------------------------------------
    def test_serve_line_wins_when_both_shapes_are_present(self):
        self.assertEqual(match_summary(BATCH + SERVE), SERVE_8_GROUPS)
        self.assertEqual(match_summary(SERVE + BATCH), SERVE_8_GROUPS)

    def test_no_matching_line_is_none(self):
        self.assertIsNone(match_summary(""))
        self.assertIsNone(match_summary("saguaro serve: prompt chunk auto: 12288 tokens, a 64-slot ring\n"
                                        "saguaro batch: STAT line: 12 hits 13 lookups\n"))


class EngineFormatTest(unittest.TestCase):
    """the engine's current source still writes the three line shapes: a reword fails here, not as a 1800 s
    stall on the card (the serve: line's own regex predates this test; both batch ones are checked)"""

    @classmethod
    def setUpClass(cls):
        cls.src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        cls.batch_src = BATCH_STATS_HPP.read_text(encoding="utf-8", errors="replace")

    def test_engine_writes_the_batch_admitted_line(self):
        self.assertIn('"saguaro batch: slot %d admitted beside the decoding slots: %lld prompt tokens (%lld reused) "',
                      self.src)

    def test_engine_writes_the_batch_answer_done_line(self):
        self.assertIn("\"saguaro batch: slot %d's answer done (%s): %lld generated in %.1f ms (%.1f tok/s), \"",
                      self.batch_src)

    def test_engine_writes_the_serve_summary_line(self):
        self.assertIn('"saguaro serve: prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), "',
                      self.src)


if __name__ == "__main__":
    unittest.main(verbosity=2)