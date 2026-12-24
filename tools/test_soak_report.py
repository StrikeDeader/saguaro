"""tools/soak_report.py over small fixture logs built here: the parser reads the install's time-stamped log (the
server's lines and the engine's stderr, serve/logctx.py's StampedLog), the windows split it into the deploy window and
the baseline, and the report sets their figures side by side.  No server, no GPU, no log is read from disk except the
two main() cases' temp files.

    python -m unittest tools.test_soak_report
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import soak_report as SR  # noqa: E402

# A log spanning a baseline (before the 12:03 deploy) and a deploy window, one line of every kind the report counts.
# The baseline holds a start, a stop answer with its solo read, a batch summary + MTP line, an expert-cache line, a
# conversation-reuse line, a batch admission, a non-finite fault and an exit code 1; the deploy holds a start, three
# answers (stop / a 0-token error / length / cancel), a "no progress" stall, a signal-6 death, a batch stall and an
# out-of-memory fault.
LOG = """2026-12-10 08:00:00.000 saguaro generate: session is up (engine 0.1.66)
2026-12-10 08:05:00.000 [req a conv b slot 0] [saguaro] done: 100 tokens in 5 s (20.0 tok/s) (stop, cancel=False), expert cache 80.0% hit
2026-12-10 08:05:00.100 saguaro serve: prompt 1000 tokens = 200 reused + 800 read in 1000 ms (800.0 tok/s), 100 generated in 5000 ms (20.0 tok/s), drafts accepted 10 of 20, 1 checkpoints
2026-12-10 08:10:00.000 saguaro batch (pipelined, 4 groups of 2): 10 group-steps, 20 rows in 2000 ms = 10.0 rows/s (admissions included)
2026-12-10 08:10:00.100 saguaro batch (pipelined): MTP proposals accepted 15 of 20 (75.0%); 10 windows of 2.0 rows avg, 3.0 ms launch to picks, drafts 2.0 ms after; 1.75 tokens per window
2026-12-10 08:15:00.000 saguaro serve: decode expert cache hit rate: 80.0% (80 hits / 100 lookups)
2026-12-10 08:20:00.000 saguaro serve: conversation cache: retained K/V reused for 200 of its 500 tokens (the rest is not this conversation's)
2026-12-10 09:00:00.000 saguaro batch: slot 0 admitted beside the decoding slots: 500 prompt tokens (100 reused) read in 1000 ms after 5 ms queued; the other slots decoded 2 rows during the read
2026-12-10 09:30:00.000 saguaro serve: non-finite logits (#879) in a window at position 5: its answer ends
2026-12-10 10:00:00.000 [saguaro] the engine had stopped (exit code 1); starting it again (a minute or two) ...
2026-12-10 12:03:00.000 saguaro generate: session is up (engine 0.1.66)
2026-12-10 12:05:00.000 [req c conv d slot 0] [saguaro] done: 50 tokens in 2 s (25.0 tok/s) (stop, cancel=False)
2026-12-10 12:06:00.000 [req e conv f slot 1] [saguaro] done: 0 tokens in 1 s (0.0 tok/s) (error, cancel=False)
2026-12-10 12:07:00.000 [req g conv h slot 0] [saguaro] done: 30 tokens in 3 s (10.0 tok/s) (length, cancel=False)
2026-12-10 12:08:00.000 saguaro serve: no progress for 30 s during a request (decode) - stopping the engine so the server starts it again (issue #29)
2026-12-10 12:09:00.000 [saguaro] the engine stopped unexpectedly (killed by signal 6 (SIGABRT, Aborted))
2026-12-10 12:10:00.000 saguaro batch: stall 6200 ms: elastic-idle park
2026-12-10 12:11:00.000 saguaro generate: out of memory at the start (some MiB needed)
2026-12-10 12:12:00.000 [req i conv j slot 2] [saguaro] done: 10 tokens in 1 s (10.0 tok/s) (cancel, cancel=True)
"""

# The serial (single-GPU) batch path's two lines - the shape a Mac's log carries, where n_pipe is 1 and the batch
# never takes the pipelined path (generate.cpp's batch_step): the timing line with its windows, average rows and
# wall time, and the MTP line beside it with no "(pipelined)" tag.  Two look-alikes beside them: the stall
# detector's start-up line and a slot admission - neither may read as a batch summary.
SERIAL_LOG = """2026-12-10 08:00:00.000 saguaro generate: session is up (engine 0.1.66)
2026-12-10 08:01:00.000 saguaro batch: stall detector on: a batch window that has not run for 1500 ms while slots decode is said as 'saguaro batch: stall N ms: <the step>' (SAGUARO_STALL_WARN_MS)
2026-12-10 08:02:00.000 saguaro batch: slot 0 admitted beside the decoding slots: 500 prompt tokens (100 reused) read in 1000 ms after 5 ms queued; the other slots decoded 2 rows during the read
2026-12-10 08:10:00.000 saguaro batch: 123 windows, avg 2.00 rows, 15.50 ms/window = run 10.00 (CUDA0 GPU-reach wait 5.00 + CPU experts 3.00) + commit 1.00 + emit 1.00 + adapt wait 0.00; per stage (ms/window): CUDA0 wait 1.00 + pool 2.00; per layer-window: CPU experts 0.10, VRAM hits 0.20, PCIe 0.00; routed entries per window: VRAM 1.0 (50.0%), PCIe 0.0 (0.0%), CPU 1.0 (50.0%); 45.6 rows/s over 2700 ms of wall time (admissions included)
2026-12-10 08:10:00.100 saguaro batch: MTP proposals accepted 91 of 114 (79.8%)
"""
SERIAL_ENTRIES = SR.parse(SERIAL_LOG)

SINCE = SR.since_to_epoch("2026-12-10 12:03")
ENTRIES = SR.parse(LOG)
STAMPED = [e.ts for e in ENTRIES if e.ts is not None]
LOG_START, LOG_END = min(STAMPED), max(STAMPED)


def deploy_stats():
    return SR.aggregate(ENTRIES, lambda ts: SINCE <= ts <= LOG_END)


def baseline_stats():
    return SR.aggregate(ENTRIES, lambda ts: SINCE - 24 * 3600 <= ts < SINCE)


class ParseTest(unittest.TestCase):
    def test_the_stamp_and_the_body(self):
        # the first line: a stamp, then the engine's text; the time is read as epoch
        e = ENTRIES[0]
        self.assertIsNotNone(e.ts)
        self.assertEqual(e.stamp, "2026-12-10 08:00:00.000")
        self.assertEqual([k for k, _ in e.events], ["start"])

    def test_an_unstamped_line_belongs_to_the_last_stamped_one(self):
        log = ("2026-12-10 12:36:00.000 saguaro serve: non-finite logits at position 12\n"
               "because the K/V could not grow: out of memory\n")
        es = SR.parse(log)
        self.assertEqual(len(es), 2)
        self.assertEqual(es[0].ts, es[1].ts)                    # (the continuation keeps the first line's time)
        kinds = [k for k, _ in es[1].events]
        self.assertIn("fault", kinds)                           # (and it is scanned for faults at that time)

    def test_a_line_before_any_stamp_has_no_time(self):
        es = SR.parse("orphan fault line\n2026-12-10 12:00:00.000 saguaro generate: session is up\n")
        self.assertIsNone(es[0].ts)
        self.assertIsNotNone(es[1].ts)

    def test_the_answer_line(self):
        answers = [(d["reason"], d["rate"], d["tokens"], d["cancel"])
                   for e in ENTRIES for k, d in e.events if k == "answer"]
        self.assertEqual(answers, [("stop", 20.0, 100, False), ("stop", 25.0, 50, False),
                                   ("error", 0.0, 0, False), ("length", 10.0, 30, False),
                                   ("cancel", 10.0, 10, True)])

    def test_the_exit_line_carries_its_code_and_signal(self):
        exits = [d for e in ENTRIES for k, d in e.events if k == "exit"]
        self.assertEqual(len(exits), 2)
        self.assertEqual((exits[0]["code"], exits[0]["signal"]), ("1", None))       # (exit code 1)
        self.assertEqual((exits[1]["code"], exits[1]["signal"]), (None, "6"))       # (killed by signal 6)

    def test_a_death_is_not_also_a_fault(self):
        # "killed by signal 6 (SIGABRT, Aborted)" carries "abort" but is an exit, counted there and not again
        e = next(e for e in ENTRIES if any(k == "exit" and d["signal"] == "6" for k, d in e.events))
        self.assertNotIn("fault", [k for k, _ in e.events])

    def test_the_prompt_read_solo_and_batch(self):
        prefills = [d for e in ENTRIES for k, d in e.events if k == "prefill"]
        self.assertAlmostEqual(prefills[0], 800.0)               # (the solo line's own tok/s)
        self.assertAlmostEqual(prefills[1], 400.0)               # ((500 - 100) over 1000 ms, the batch admission)

    def test_the_batch_and_mtp_and_expert_and_reuse_lines(self):
        batch = [d for e in ENTRIES for k, d in e.events if k == "batch"]
        mtp = [d for e in ENTRIES for k, d in e.events if k == "mtp"]
        expert = [d for e in ENTRIES for k, d in e.events if k == "expert"]
        reuse = [d for e in ENTRIES for k, d in e.events if k == "reuse"]
        self.assertEqual(batch[0], {"steps": 10, "rows": 20, "ms": 2000.0})
        self.assertEqual(mtp[0], {"acc": 15, "prop": 20})
        self.assertEqual(expert[0], {"hits": 80, "lookups": 100})
        self.assertEqual(reuse[0], {"kept": 200, "total": 500})

    def test_the_stall_detector_start_line_is_not_a_stall(self):
        log = "2026-12-10 12:00:00.000 saguaro batch: stall detector on: a batch window that has not run for 1500 ms\n"
        es = SR.parse(log)
        self.assertNotIn("bstall", [k for k, _ in es[0].events])


class SerialBatchTest(unittest.TestCase):
    """The serial path's shapes (a Mac's log: one GPU, so n_pipe is 1 and the batch never runs pipelined groups)."""

    def test_the_serial_batch_and_mtp_lines(self):
        batch = [d for e in SERIAL_ENTRIES for k, d in e.events if k == "batch"]
        mtp = [d for e in SERIAL_ENTRIES for k, d in e.events if k == "mtp"]
        # the windows are the steps, the rows the windows x the average (123 x 2.00), the ms the wall time
        self.assertEqual(batch, [{"steps": 123, "rows": 246, "ms": 2700.0}])
        self.assertEqual(mtp, [{"acc": 91, "prop": 114}])

    def test_the_look_alikes_are_not_batch_summaries(self):
        # the stall detector's start-up line and the slot admission carry no batch-summary event
        for e in SERIAL_ENTRIES[:3]:
            kinds = [k for k, _ in e.events]
            self.assertNotIn("batch", kinds)
            self.assertNotIn("mtp", kinds)

    def test_the_serial_regexes_refuse_the_pipelined_lines(self):
        piped_summary = ("saguaro batch (pipelined, 4 groups of 2): 10 group-steps, 20 rows in 2000 ms = "
                         "10.0 rows/s (admissions included)")
        piped_mtp = ("saguaro batch (pipelined): MTP proposals accepted 15 of 20 (75.0%); 10 windows of 2.0 rows avg, "
                     "3.0 ms launch to picks, drafts 2.0 ms after; 1.75 tokens per window")
        self.assertIsNone(SR.BATCH_SERIAL_RE.search(piped_summary))
        self.assertIsNone(SR.MTP_SERIAL_RE.search(piped_mtp))

    def test_the_pipelined_regexes_refuse_the_serial_lines(self):
        serial_summary = ("saguaro batch: 123 windows, avg 2.00 rows, 15.50 ms/window = run 10.00; "
                          "45.6 rows/s over 2700 ms of wall time (admissions included)")
        serial_mtp = "saguaro batch: MTP proposals accepted 91 of 114 (79.8%)"
        self.assertIsNone(SR.BATCH_RE.search(serial_summary))
        self.assertIsNone(SR.MTP_RE.search(serial_mtp))

    def test_the_serial_figures_reach_the_report(self):
        stamped = [e.ts for e in SERIAL_ENTRIES if e.ts is not None]
        out = SR.report(SERIAL_ENTRIES, SR.since_to_epoch("2026-12-10 00:00"), 24.0, [],
                        min(stamped), max(stamped), examples=0)
        self.assertIn("1 reports, 123 group-steps, 246 rows, 91.1 rows/s avg", out)   # (1000 x 246 / 2700)
        self.assertIn("79.8%  (91 of 114)", out)


class AggregateTest(unittest.TestCase):
    def test_the_deploy_window(self):
        s = deploy_stats()
        self.assertEqual(s["starts"], 1)
        self.assertEqual(s["exits"], 1)
        self.assertEqual(s["exit_signals"], {"6": 1})
        self.assertEqual(s["exit_codes"], {})
        self.assertEqual(s["stalls"], 1)
        self.assertEqual(s["bstalls"], 1)
        self.assertEqual(s["faults"], 1)                         # (the out-of-memory line; the error answer is not a fault)
        self.assertEqual(s["answers"], 4)
        self.assertEqual(s["reasons"], {"stop": 1, "error": 1, "length": 1, "cancel": 1})
        self.assertEqual(sorted(s["decode"]), [10.0, 10.0, 25.0])   # (the 0-token error answer states 0.0: not a decode)
        self.assertNotIn(0.0, s["decode"])
        self.assertEqual(s["prefill"], [])
        self.assertEqual(s["expert_lookups"], 0)

    def test_the_baseline_window(self):
        s = baseline_stats()
        self.assertEqual(s["starts"], 1)
        self.assertEqual(s["exits"], 1)
        self.assertEqual(s["exit_codes"], {"1": 1})
        self.assertEqual(s["faults"], 1)                         # (the non-finite line)
        self.assertEqual(s["answers"], 1)
        self.assertEqual(s["decode"], [20.0])
        self.assertEqual(sorted(s["prefill"]), [400.0, 800.0])
        self.assertEqual((s["expert_hits"], s["expert_lookups"]), (80, 100))
        self.assertEqual((s["reuse_lines"], s["reuse_tokens"]), (1, 200))
        self.assertEqual((s["batch_reports"], s["batch_steps"], s["batch_rows"], s["batch_ms"]), (1, 10, 20, 2000.0))
        self.assertEqual((s["mtp_acc"], s["mtp_prop"]), (15, 20))

    def test_the_windows_do_not_overlap(self):
        # an event exactly at --since is in the deploy, not the baseline
        d, b = deploy_stats(), baseline_stats()
        self.assertEqual(d["starts"] + b["starts"], 2)
        self.assertEqual(d["answers"] + b["answers"], 5)


class PercentileTest(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(SR.percentile([10.0, 10.0, 25.0], 10), 10.0)
        self.assertAlmostEqual(SR.percentile([10.0, 10.0, 25.0], 50), 10.0)
        self.assertAlmostEqual(SR.percentile([10.0, 10.0, 25.0], 90), 22.0)
        self.assertAlmostEqual(SR.percentile([400.0, 800.0], 50), 600.0)

    def test_empty_and_single(self):
        self.assertIsNone(SR.percentile([], 50))
        self.assertAlmostEqual(SR.percentile([7.0], 90), 7.0)
        self.assertEqual(SR.pct_triple([]), "n/a")


class ReportTest(unittest.TestCase):
    def test_the_report_has_both_windows_and_their_figures(self):
        out = SR.report(ENTRIES, SINCE, 24.0, [], LOG_START, LOG_END, examples=5)
        self.assertIn("=== deploy (since the build under test)", out)
        self.assertIn("=== baseline", out)
        self.assertIn("engine starts", out)
        self.assertIn("decode tok/s p10/p50/p90", out)
        self.assertIn("10.0 / 10.0 / 22.0", out)                 # (the deploy's decode triple)
        self.assertIn("exit code 1", out)                        # (the baseline's exit code, listed)
        self.assertIn("signal 6", out)                           # (the deploy's signal death)

    def test_the_baseline_split_reads_as_its_own_windows(self):
        split = SR.since_to_epoch("2026-12-10 09:10")
        out = SR.report(ENTRIES, SINCE, 24.0, [split], LOG_START, LOG_END, examples=5)
        self.assertIn("baseline 1/2", out)
        self.assertIn("baseline 2/2", out)
        # the 09:30 non-finite fault falls in the second baseline window (after 09:10)
        second = out.split("baseline 2/2", 1)[1]
        self.assertIn("fault lines", second)

    def test_the_deploy_lists_recent_exits_stalls_and_faults(self):
        out = SR.report(ENTRIES, SINCE, 24.0, [], LOG_START, LOG_END, examples=5)
        deploy = out.split("=== baseline", 1)[0]
        self.assertIn("recent engine exits", deploy)
        self.assertIn("recent stalls", deploy)
        self.assertIn("recent fault lines", deploy)
        self.assertIn("out of memory", deploy)


class MainTest(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = SR.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_a_good_run_exits_0_and_prints_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            p.write_text(LOG, encoding="utf-8")
            rc, out, _ = self._run([str(p), "--since", "2026-12-10 12:03"])
        self.assertEqual(rc, 0)
        self.assertIn("soak report", out)
        self.assertIn("=== deploy", out)

    def test_a_missing_log_exits_2(self):
        rc, _, err = self._run(["scratch/does-not-exist.log", "--since", "2026-12-10 12:03"])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", err)

    def test_a_bad_since_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            p.write_text(LOG, encoding="utf-8")
            rc, _, err = self._run([str(p), "--since", "not a time"])
        self.assertEqual(rc, 2)
        self.assertIn("--since is not a time", err)

    def test_a_bad_baseline_split_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            p.write_text(LOG, encoding="utf-8")
            rc, _, err = self._run([str(p), "--since", "2026-12-10 12:03", "--baseline-split", "nope"])
        self.assertEqual(rc, 2)
        self.assertIn("--baseline-split is not a time", err)

    def test_a_nonpositive_baseline_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            p.write_text(LOG, encoding="utf-8")
            rc, _, err = self._run([str(p), "--since", "2026-12-10 12:03", "--baseline-hours", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("--baseline-hours must be positive", err)


if __name__ == "__main__":
    unittest.main()
