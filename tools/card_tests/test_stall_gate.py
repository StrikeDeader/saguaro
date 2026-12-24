#!/usr/bin/env python3
"""tools/card_tests/test_stall_gate.py - stall_gate's analysis on fake engine logs, no card and no GPU.

The card run (tools/card_tests/stall_gate.sh) needs the cards and a loaded model; the analysis half does not.  This
feeds stall_gate fake engine logs - the detector's stall lines mixed into ordinary serve output - and pins what the
release gate reads off a card run:

  parse_stall_lines - every 'saguaro batch: stall N ms: <step>' line, in order, with its step verbatim; ordinary
                      lines (BT / BDONE / INFO / the detector's start-up line) skipped; a fractional ms still parses;
  TestReadLabels     - PLAN-gate-read-stall: the detector's read phase markers ("a prompt read", "a prompt read's
                      piece", "a prompt read beside the slots", "prompt chunk beside") parse, and the gate names
                      the read that held the batch - not the next wrapped operation to exit after it (the 1.3.5
                      'turn save capture' mislabel);
  TestIdleGap        - PLAN-gate-read-stall (a), CORRECTION 12-08 13:10: the workload's pause between one answer's
                      end and the next request's admission is idle time, not a stall - it produces no detector line
                      and the gate PASSes the run; a real gap after the pause still fails;
  worst / verdict   - PASS when no gap is over the gate, FAIL naming the worst over-gap and the step that held it;
                      a run with no stalls PASSes; the gate bar is exclusive (a gap exactly at it passes);
  report            - carries every detector line whatever the verdict, so a PASS still says what happened between
                      windows and a FAIL names the step;
  run_verdict       - the card run's whole verdict: the stall verdict weighed with the workload's own health - a
                      run with workload errors, no completed turn or a failed restart FAILs whatever the detector
                      said (a degenerate run proves nothing: the detector said nothing because no work ran);
  AnswerError /
  ask_turn_across_
  restart           - the mid-run restart's retry classification (REVIEW-RESULT finding 1): CR.ask's HTTP error
                      carries the status; the server's OWN transient answers (the restart's loading wall's 503
                      "the model is loading", Retry-After: 5) retry like the no-answer failures, a 4xx fails once,
                      a timeout is not retried.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_stall_gate.py
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun as CR  # noqa: E402
import stall_gate as SG  # noqa: E402
import stall_gate_run as SGR  # noqa: E402


class TestParse(unittest.TestCase):
    def test_finds_stall_lines_in_order(self):
        log = (
            "saguaro batch: stall detector on: a batch window that has not run for 1500 ms ...\n"
            "BT 3 1234\n"
            "saguaro batch: stall 6200 ms: turn save capture\n"
            "BDONE 3 966 stop 12345.0\n"
            "saguaro batch: stall 2100 ms: elastic idle tick\n"
            "INFO sess_event=parked\n"
        )
        stalls = SG.parse_stall_lines(log)
        self.assertEqual([s.ms for s in stalls], [6200.0, 2100.0])
        self.assertEqual([s.step for s in stalls], ["turn save capture", "elastic idle tick"])
        # line numbers point at the detector lines (1-based), not the ordinary ones
        self.assertEqual([s.line_no for s in stalls], [3, 5])

    def test_no_stall_lines(self):
        log = "BT 0 1\nBDONE 0 5 stop 100.0\nsaguaro batch: stall detector on: ...\n"
        self.assertEqual(SG.parse_stall_lines(log), [])

    def test_fractional_ms_parses(self):
        log = "saguaro batch: stall 1875.4 ms: admission prompt read\n"
        stalls = SG.parse_stall_lines(log)
        self.assertEqual(len(stalls), 1)
        self.assertAlmostEqual(stalls[0].ms, 1875.4)
        self.assertEqual(stalls[0].step, "admission prompt read")

    def test_step_is_verbatim(self):
        log = "saguaro batch: stall 3000 ms: copy a slot's state into a slot (slot 13)\n"
        stalls = SG.parse_stall_lines(log)
        self.assertEqual(stalls[0].step, "copy a slot's state into a slot (slot 13)")


class TestReadLabels(unittest.TestCase):
    """PLAN-gate-read-stall TODO (3)+(4) + fix round (b): the detector names the prompt read that held the batch,
    not the next wrapped operation to exit after it (the 1.3.5 mislabel: a 90K read held mortar 10 s and Paul 56 s
    and the gap was named 'turn save capture').  The engine wraps the read itself - a whole read, each piece, and
    the concurrent read's main loop - with these phase markers; a capped beside chunk (fix round (b): the chunk
    stays under ~1 s while a slot answers) is named 'prompt chunk beside', the manager's label for the real 3.2 s
    gap.  Pinned here off-card (mock engine lines) so the gate reports the read."""

    READ_LABELS = ("a prompt read", "a prompt read's piece", "a prompt read beside the slots", "prompt chunk beside")

    def test_every_read_label_parses(self):
        for label in self.READ_LABELS:
            stalls = SG.parse_stall_lines(f"saguaro batch: stall 9000 ms: {label}\n")
            self.assertEqual(len(stalls), 1, label)
            self.assertEqual(stalls[0].step, label)
            self.assertAlmostEqual(stalls[0].ms, 9000.0)

    def test_the_read_is_named_as_the_holder(self):
        # the mortar shape: a long read held the batch while slots decoded, then the turn save ran.  The detector
        # names the read (the operation that held), and the gate's verdict quotes it - not the save that followed.
        log = (
            "BT 0 5\n"
            "saguaro batch: stall 10051 ms: a prompt read's piece\n"
            "saguaro batch: stall 3176 ms: slot grow or end\n"
            "BDONE 0 96 stop 12345.0\n"
        )
        stalls = SG.parse_stall_lines(log)
        self.assertEqual([s.step for s in stalls], ["a prompt read's piece", "slot grow or end"])
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertFalse(ok)                      # 10051 and 3176 are both over the 2 s gate
        self.assertIn("10051", why)
        self.assertIn("a prompt read's piece", why)   # the read is named, not 'turn save capture'
        rep = SG.report(stalls, 2000.0)
        self.assertIn("a prompt read's piece", rep)
        self.assertIn("slot grow or end", rep)        # the under-cause line is still reported

    def test_concurrent_read_label_names_the_read_beside(self):
        # the read-beside path's own marker: if the windows cannot run beside the read, the gap names the read
        stalls = SG.parse_stall_lines("saguaro batch: stall 56000 ms: a prompt read beside the slots\n")
        self.assertEqual(stalls[0].step, "a prompt read beside the slots")
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertFalse(ok)
        self.assertIn("a prompt read beside the slots", why)


class TestIdleGap(unittest.TestCase):
    """PLAN gate-read-stall (a), CORRECTION 12-08 13:10: the three gaps that failed the 1.3.5 gate were the
    workload's pause between one answer's end and the next request's admission - idle time the old detector
    counted as a stall (Paul's 55,871 ms and 113,306 ms, mortar's 10,051 ms, each between one answer's end and
    the next request's admission, nothing decoded in between).  The detector now counts a gap only while a slot
    has an answer in progress (it restarts the gap at the admission that ends the pause), so the pause produces
    no line and the gate PASSes the run - while a real gap after the pause still fails."""

    def test_the_workload_pause_says_nothing_and_passes(self):
        # the pause-era log: an answer ends, the engine sits idle for the agents' pause, the next request is
        # admitted - no window ran and no slot answered in between, so the detector says nothing
        log = (
            "BDONE 3 966 stop 12345.0\n"
            "INFO sess_event=parked\n"
            "BT 2 1234\n"
            "BDONE 2 966 stop 23456.0\n"
        )
        stalls = SG.parse_stall_lines(log)
        self.assertEqual(stalls, [])
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertTrue(ok)
        self.assertIn("never stalled", why)

    def test_a_real_gap_after_the_pause_still_fails(self):
        # the pause ends at the next admission; a gap over the gate after it is the operation's own, and named
        log = (
            "BDONE 3 966 stop 12345.0\n"
            "BT 2 1234\n"
            "saguaro batch: stall 3176 ms: a prompt read's piece\n"
        )
        stalls = SG.parse_stall_lines(log)
        self.assertEqual([s.ms for s in stalls], [3176.0])
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertFalse(ok)
        self.assertIn("3176", why)


class TestVerdict(unittest.TestCase):
    def mk(self, *pairs):
        return [SG.Stall(ms, step, i + 1) for i, (ms, step) in enumerate(pairs)]

    def test_no_stalls_passes(self):
        ok, why = SG.verdict(self.mk())
        self.assertTrue(ok)
        self.assertIn("never stalled", why)

    def test_under_gate_passes(self):
        ok, why = SG.verdict(self.mk((1500.0, "turn save tick"), (1900.0, "park tick")))
        self.assertTrue(ok)
        self.assertIn("1900", why)

    def test_over_gate_fails_and_names_the_worst(self):
        stalls = self.mk((1600.0, "turn save tick"), (6200.0, "turn save capture"), (2500.0, "park tick"))
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertFalse(ok)
        self.assertIn("6200", why)
        self.assertIn("turn save capture", why)
        self.assertIn("2 all-slot gap", why)   # 6200 and 2500 are over 2000; 1600 is not

    def test_gate_bar_is_exclusive(self):
        # a gap exactly at the gate passes (the gate fails a gap OVER 2 s)
        ok, _ = SG.verdict(self.mk((2000.0, "park tick")), 2000.0)
        self.assertTrue(ok)
        ok, _ = SG.verdict(self.mk((2000.1, "park tick")), 2000.0)
        self.assertFalse(ok)

    def test_worst(self):
        stalls = self.mk((1500.0, "a"), (6200.0, "b"), (2500.0, "c"))
        self.assertEqual(SG.worst(stalls).ms, 6200.0)
        self.assertIsNone(SG.worst([]))


class TestReport(unittest.TestCase):
    def test_report_carries_lines_and_verdict(self):
        stalls = [SG.Stall(6200.0, "turn save capture", 3), SG.Stall(1600.0, "park tick", 9)]
        rep = SG.report(stalls, 2000.0)
        self.assertIn("FAIL", rep)
        self.assertIn("6200", rep)
        self.assertIn("turn save capture", rep)
        self.assertIn("park tick", rep)   # the under-gate line is still reported

    def test_report_no_stalls(self):
        rep = SG.report([], 2000.0)
        self.assertIn("PASS", rep)
        self.assertIn("said nothing", rep)


class TestRunVerdict(unittest.TestCase):
    """The card run's whole verdict (REVIEW-RESULT finding 2): the stall verdict weighed with the workload's own
    health - a run that did not run clean must not PASS on a detector that said nothing because no work ran."""

    def test_clean_run_passes(self):
        ok, why = SG.run_verdict([], 48, [], 2000.0)
        self.assertTrue(ok)
        self.assertIn("never stalled", why)

    def test_stall_over_gate_fails(self):
        ok, why = SG.run_verdict([], 48, [SG.Stall(6200.0, "turn save capture", 3)], 2000.0)
        self.assertFalse(ok)
        self.assertIn("6200", why)

    def test_under_gate_stalls_pass_when_the_workload_ran(self):
        ok, _ = SG.run_verdict([], 48, [SG.Stall(1600.0, "park tick", 3)], 2000.0)
        self.assertTrue(ok)

    def test_agent_errors_fail_a_run_that_would_otherwise_pass(self):
        ok, why = SG.run_verdict(["agent 3: HTTP 400 from the server: context too long"], 47, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("workload error", why)

    def test_no_completed_turn_fails(self):
        ok, why = SG.run_verdict([], 0, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("no turn completed", why)

    def test_restart_error_fails(self):
        ok, why = SG.run_verdict(["restart: the server died while loading"], 48, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("restart", why)

    def test_degenerate_run_is_void_not_a_pass(self):
        # the shape finding 2 names: every agent fails instantly, zero detector lines - the old verdict PASSed this
        ok, _ = SG.run_verdict([f"agent {i}: connection refused" for i in range(16)], 0, [], 2000.0)
        self.assertFalse(ok)


class TestAskCarriesStatus(unittest.TestCase):
    """CR.ask's HTTP error carries the status (REVIEW-RESULT finding 1): the restart retry must tell the
    server's own 503 "the model is loading" from a 400, and the message text is not a contract.  Pinned against a
    real local HTTP answer (CPU-only, an ephemeral 127.0.0.1 port - no card, no engine)."""

    def test_http_error_carries_status_and_body(self):
        codes = iter([503, 200])

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                code = next(codes)
                body = json.dumps({"error": "the model is loading"} if code == 503 else {"ok": True}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            port = httpd.server_address[1]
            with self.assertRaises(CR.AnswerError) as cm:
                CR.ask(port, {"messages": []}, timeout=10)
            self.assertEqual(cm.exception.status, 503)
            self.assertIn("HTTP 503 from the server", str(cm.exception))
            self.assertIn("the model is loading", str(cm.exception))
            self.assertIsInstance(cm.exception, RuntimeError)   # the shape every caller already catches
            self.assertEqual(CR.ask(port, {"messages": []}, timeout=10), {"ok": True})
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestRestartRetry(unittest.TestCase):
    """The mid-run restart's retry classification (REVIEW-RESULT finding 1): the server's OWN transient answers -
    the restart's loading wall answers 503 "the model is loading" (Retry-After: 5) for the whole model load -
    retry like the no-answer failures; a 4xx is a real workload failure, said once; a timeout is the stall the
    gate is about, not the restart."""

    def setUp(self):
        self._ask, self._retry_s = SGR.ask_turn, SGR._RESTART_RETRY_S
        SGR._RESTART_RETRY_S = 0.0            # the classification is what these pin, not the sleep
        self.calls = 0
        self.stop = threading.Event()

    def tearDown(self):
        SGR.ask_turn, SGR._RESTART_RETRY_S = self._ask, self._retry_s

    def script(self, *outcomes):
        """A stand-in for ask_turn: raises or returns `outcomes` in order (the last one repeats)."""
        def fake(port, msgs, max_tokens, timeout):
            self.calls += 1
            o = outcomes[min(self.calls - 1, len(outcomes) - 1)]
            if isinstance(o, BaseException):
                raise o
            return o
        return fake

    def test_loading_wall_503_then_200_survives(self):
        msgs = [{"role": "user", "content": "hi"}]
        wall = CR.AnswerError(503, '{"error": "the model is loading"}')
        SGR.ask_turn = self.script(wall, wall, msgs)
        self.assertEqual(SGR.ask_turn_across_restart(1, msgs, 64, 10, self.stop), msgs)
        self.assertEqual(self.calls, 3)

    def test_a_500_is_retried_like_the_503_wall(self):
        msgs = [{"role": "user", "content": "hi"}]
        SGR.ask_turn = self.script(CR.AnswerError(500, "boom"), msgs)
        SGR.ask_turn_across_restart(1, msgs, 64, 10, self.stop)
        self.assertEqual(self.calls, 2)

    def test_a_400_fails_once_and_is_not_retried(self):
        SGR.ask_turn = self.script(CR.AnswerError(400, "context too long"))
        with self.assertRaises(CR.AnswerError):
            SGR.ask_turn_across_restart(1, [{"role": "user", "content": "hi"}], 64, 10, self.stop)
        self.assertEqual(self.calls, 1)

    def test_the_wall_until_the_budget_runs_out_fails(self):
        SGR.ask_turn = self.script(CR.AnswerError(503, '{"error": "the model is loading"}'))
        with self.assertRaises(CR.AnswerError):
            SGR.ask_turn_across_restart(1, [], 64, 10, self.stop)
        self.assertEqual(self.calls, SGR._RESTART_RETRIES + 1)

    def test_a_503_stops_at_once_when_stop_is_set(self):
        self.stop.set()
        SGR.ask_turn = self.script(CR.AnswerError(503, "loading"))
        with self.assertRaises(CR.AnswerError):
            SGR.ask_turn_across_restart(1, [], 64, 10, self.stop)
        self.assertEqual(self.calls, 1)

    def test_no_answer_failures_still_retry(self):
        msgs = [{"role": "user", "content": "hi"}]
        SGR.ask_turn = self.script(ConnectionRefusedError("down"), msgs)
        SGR.ask_turn_across_restart(1, msgs, 64, 10, self.stop)
        self.assertEqual(self.calls, 2)

    def test_a_timeout_is_not_retried(self):
        SGR.ask_turn = self.script(TimeoutError())
        with self.assertRaises(TimeoutError):
            SGR.ask_turn_across_restart(1, [], 64, 10, self.stop)
        self.assertEqual(self.calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)