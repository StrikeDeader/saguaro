#!/usr/bin/env python3
"""tools/card_tests/test_park_beside.py - park_beside's parsing on fake inputs, no card and no GPU (T4b).

The card run (tools/card_tests/park_beside.sh) needs a loaded ds4/mm3 model; its parsing half does not.  This
feeds park_beside_stream.py fake SSE lines, fake token timings, fake engine logs and two fake arms, and pins
what the manager will read off the card:

  parse_sse  - what counts as a token of the streamed answer (delta.content only), comments, [DONE], garbage;
  stats      - the gap split at the park window (a gap belongs to the window its ARRIVAL lands in), max/p99,
               and (with the prompt-read windows marked from the engine's request lines) the during-window
               gaps that do NOT overlap a prompt read - the park's own effect, C's read aside;
  scan_logs  - the S8 lines (a park still landing, conversations set aside with their card reads queued, the
               park NOTE, took back ... new tokens to read) and the S7 lines (the START-UP pool NOTE with
               (SAGUARO_MM3_PARK_MB), saved / read back a conversation of N tokens), the slice start line
               honoured, reused tokens counted from the NOTEs AND from the last "prompt T = R reused" line,
               the timestamped lines' read windows and park times;
  collect    - C1..Ck all fired at the trigger-th token from their own threads, all concurrent;
  verdict    - PASS needs A restored, park_inside AND the on arm well below the off one on the outside-read
               gaps; INCONCLUSIVE without a park confirmed beside the stream; FAIL without a restore once
               both arms streamed; a dead arm CHECKs;
  park_midstream - ds4 stamps its park NOTE where it lands; MiniMax prints the background park's NOTE at the
               next request (S7), so there the park's time is C's arrival.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_beside.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_beside_stream as PB  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch" / "test_park_beside"


def fake_timings(step=0.05, n=200, stall_at=50, stall=2.0, c=True):
    """200 tokens a steady step apart, one stall between token stall_at-1 and stall_at; the park window
    (c_sent) opens exactly when the stalled token arrives (c="stall") or one step earlier (c="before")."""
    t0 = 1000.0
    times = [t0 + i * step for i in range(stall_at)]
    prev = times[-1] + stall
    times.append(prev)
    times += [prev + i * step for i in range(1, n - stall_at)]
    sent = {"stall": times[stall_at] + 1e-6, "before": times[stall_at] - step / 2, None: None}[c]
    return {"token_times": times, "c_sent": sent, "b_start": t0, "b_end": times[-1]}


def fmt_ts(t: float) -> str:
    """The launcher's stamp for an epoch time, the exact form parse_ts reads back."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{int(round((t % 1) * 1000)) % 1000:03d}"


class ParseSSE(unittest.TestCase):
    def test_answer_text_is_the_token(self):
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"content":"hel"}}]}'), "hel")

    def test_role_usage_and_garbage_carry_no_token(self):
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"role":"assistant"}}]}'), "")
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}'), "")
        self.assertEqual(PB.parse_sse('data: {"choices":[],"usage":{"total_tokens":7}}'), "")
        self.assertIsNone(PB.parse_sse(": keep-alive"))
        self.assertIsNone(PB.parse_sse(""))
        self.assertIsNone(PB.parse_sse("data: {not json"))

    def test_done(self):
        self.assertEqual(PB.parse_sse("data: [DONE]"), "done")


class Stats(unittest.TestCase):
    def test_window_opens_after_the_stall_landed(self):
        s = PB.stats(fake_timings(c="stall"))            # c_sent just after the stalled gap's arrival
        self.assertEqual(s["n_tokens"], 200)
        self.assertEqual(s["before"]["n"], 50)
        self.assertAlmostEqual(s["before"]["max"], 2.0)   # the stall arrived before c_sent: it is a "before" gap
        self.assertEqual(s["during"]["n"], 149)
        self.assertAlmostEqual(s["during"]["max"], 0.05)

    def test_window_opens_before_the_stall(self):
        s = PB.stats(fake_timings(c="before"))           # c_sent a half step before the stalled token arrives
        self.assertEqual(s["before"]["n"], 49)
        self.assertAlmostEqual(s["before"]["max"], 0.05)
        self.assertEqual(s["during"]["n"], 150)
        self.assertAlmostEqual(s["during"]["max"], 2.0)   # the gap belongs to the window its arrival lands in
        self.assertAlmostEqual(s["during"]["p99"], 0.05)  # p99 of 150 gaps: the stall is the 1-in-150 outlier

    def test_no_c_sent_means_no_window(self):
        s = PB.stats(fake_timings(c=None))
        self.assertEqual(s["during"]["n"], 0)
        self.assertEqual(s["before"]["n"], 199)
        self.assertIsNone(s["during"]["max"])

    def test_empty_and_single(self):
        for timings in ({}, {"token_times": [5.0]}):
            s = PB.stats(timings)
            self.assertEqual(s["all"]["n"], 0)
            self.assertIsNone(s["all"]["max"])
            self.assertIsNone(s["all"]["p99"])

    def test_p99_is_nearest_rank(self):
        self.assertAlmostEqual(PB.p99([0.05] * 99 + [9.0]), 0.05)    # one stall in 100: rank 99 is no stall
        self.assertAlmostEqual(PB.p99([0.05] * 98 + [9.0] * 2), 9.0)  # two: the 99th of 100 is one
        self.assertAlmostEqual(PB.p99([float(i) for i in range(200)]), 197.0)
        self.assertIsNone(PB.p99([]))

    def test_gaps_that_overlap_a_prompt_read_are_set_aside(self):
        # a 3.0 s stall that ran inside a marked read window is C's read, not the park: "outside" keeps the rest
        t = fake_timings(step=1.0, n=8, stall_at=5, stall=3.0, c="before")   # stall gap: 1004 -> 1007
        s = PB.stats(t, windows=[(1004.5, 1006.9)])
        self.assertEqual(s["during"]["n"], 3)
        self.assertAlmostEqual(s["during"]["max"], 3.0)
        self.assertEqual(s["during_outside"]["n"], 2)         # the two 1.0 s gaps after the read are the park's
        self.assertAlmostEqual(s["during_outside"]["max"], 1.0)

    def test_no_windows_asked_means_no_outside_column(self):
        t = fake_timings(step=1.0, n=8, stall_at=5, stall=3.0, c="before")
        self.assertIsNone(PB.stats(t)["during_outside"])
        s = PB.stats(t, windows=[])                            # asked, and the log marked nothing: all outside
        self.assertEqual(s["during_outside"]["n"], 3)

    def test_stats_lines_are_key_value(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        out = SCRATCH / "arm.stats"
        st = PB.stats(fake_timings(c="before"))
        rc = PB.main(["stats", "--timings", str(_write_timings("t1.json")), "--out", str(out)])
        self.assertEqual(rc, 0)
        kv = PB.read_kv(str(out))
        self.assertEqual(kv["n_tokens"], "200")
        self.assertAlmostEqual(float(kv["max_gap"]), 2.0, places=3)
        self.assertAlmostEqual(float(kv["during_max_gap"]), 2.0, places=3)
        self.assertEqual(kv["during_n"], "150")
        self.assertNotIn("outside_max_gap", kv)                # no engine log given: no outside/park columns
        self.assertNotIn("park_inside", kv)


def _write_timings(name: str, timings=None) -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / name
    p.write_text(json.dumps(timings if timings is not None else fake_timings(c="before")), encoding="utf-8")
    return p


DS4_LOG = """saguaro ds4 serve: GEN 16 [ids]
[saguaro] NOTE saved a 16000-token conversation (2.31 GB in RAM in 0.4 s); 1 in RAM, 0 in sessions-A
saguaro ds4 serve: prompt read: 200 tokens in 1.2 s; slots: 1
saguaro ds4 serve: waited 812 ms for a park still landing
[saguaro] NOTE took back a 16012-token conversation from RAM (0.9 s); 14 new tokens to read
saguaro ds4 serve: parks: 2 conversations set aside with their card reads queued
noise line
"""

MM3_LOG = """saguaro mm3: loaded in 41.0 s
[saguaro] NOTE sessions: conversations are set aside off the serve thread, into 4.0 GB of pooled RAM (SAGUARO_MM3_PARK_MB)
[saguaro] NOTE sessions: saved a conversation of 16000 tokens (2.40 GB) in 0.0 s
[saguaro] NOTE sessions: read back a saved conversation of 15991 tokens in 1.2 s
mm3: some other word
"""


class Evidence(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.ds4 = SCRATCH / "ds4.log"
        self.ds4.write_text(DS4_LOG, encoding="utf-8")
        self.mm3 = SCRATCH / "mm3.log"
        self.mm3.write_text(MM3_LOG, encoding="utf-8")

    def test_ds4_lines(self):
        scan = PB.scan_logs([str(self.ds4)], "ds4")
        self.assertTrue(scan["hits"]["offthread"])
        self.assertTrue(any("park still landing" in l for l in scan["hits"]["offthread"]))
        self.assertTrue(any("card reads queued" in l for l in scan["hits"]["offthread"]))
        self.assertEqual(len(scan["hits"]["park_note"]), 1)
        self.assertEqual(len(scan["hits"]["restore"]), 1)
        self.assertEqual(scan["restore_reused_max"], 16012 - 14)
        self.assertEqual(PB.evidence_lines("ds4", scan),
                         ["offthread=1", "park_note=1", "restore=1", "restore_reused=15998"])

    def test_mm3_start_up_pool_line_is_the_offthread_evidence(self):
        # ref/mm3-run1.out printed the real NOTE at start-up; evidence must find it (the arm's log is fresh,
        # so park_beside.sh hands the whole file and the pre-request lines stay in the slice)
        scan = PB.scan_logs([str(self.mm3)], "mm3")
        self.assertTrue(any("off the serve thread" in l for l in scan["hits"]["offthread"]))
        self.assertTrue(any("SAGUARO_MM3_PARK_MB" in l for l in scan["hits"]["offthread"]))
        self.assertEqual(scan["restore_reused_max"], 15991)
        self.assertEqual(PB.evidence_lines("mm3", scan),
                         ["offthread=1", "park_note=1", "restore=1", "restore_reused=15991"])

    def test_from_line_slices_the_log(self):
        scan = PB.scan_logs([str(self.mm3)], "mm3", [4])      # only the read-back line and the noise remain
        self.assertEqual(scan["hits"]["offthread"], [])
        self.assertEqual(scan["hits"]["park_note"], [])
        self.assertEqual(len(scan["hits"]["restore"]), 1)

    def test_nothing_there_is_reported_as_nothing(self):
        empty = SCRATCH / "empty.log"
        empty.write_text("saguaro ds4 serve: GEN 16 [ids]\n", encoding="utf-8")
        scan = PB.scan_logs([str(empty)], "ds4")
        self.assertEqual(PB.evidence_lines("ds4", scan),
                         ["offthread=0", "park_note=0", "restore=0", "restore_reused=0"])

    def test_missing_log_and_dedup(self):
        both = SCRATCH / "both.log"                          # the same NOTE reaching both files
        both.write_text(DS4_LOG + DS4_LOG, encoding="utf-8")
        scan = PB.scan_logs([str(both), str(SCRATCH / "nope.log")], "ds4")
        self.assertEqual(len(scan["hits"]["park_note"]), 1)  # a line printed twice is still one line
        self.assertEqual(len(scan["hits"]["restore"]), 1)

    def test_a_restore_without_reuse_is_no_restore(self):
        log = SCRATCH / "noreuse.log"
        log.write_text("[saguaro] NOTE read back a saved conversation of 0 tokens in 0.1 s\n", encoding="utf-8")
        scan = PB.scan_logs([str(log)], "mm3")
        self.assertTrue(scan["hits"]["restore"])             # the line is there...
        self.assertEqual(PB.evidence_lines("mm3", scan)[2], "restore=0")   # ...but it reused nothing

    def test_the_last_request_line_decides_the_restore_even_without_a_note(self):
        # ref/ds4-run1.out: A's re-send read everything again - "request 4: prompt 16009 tokens = 0 reused"
        run1 = SCRATCH / "run1.log"
        run1.write_text(
            "2026-11-30 07:45:10.000 [saguaro] saguaro ds4 serve: request 1: prompt 16008 tokens = 0 reused "
            "+ 16008 read in 9000 ms (1778.7 tok/s), 2 generated in 300 ms\n"
            "2026-11-30 07:46:05.000 [saguaro] saguaro ds4 serve: request 4: prompt 16009 tokens = 0 reused "
            "+ 16009 read in 8900 ms (1800.0 tok/s), 1 generated in 200 ms\n", encoding="utf-8")
        scan = PB.scan_logs([str(run1)], "ds4")
        self.assertEqual(scan["prompt_reused_last"], 0)
        self.assertEqual(PB.evidence_lines("ds4", scan)[2], "restore=0")
        fixed = SCRATCH / "fixed.log"                        # T4b's a2: the same prompt, reused
        fixed.write_text(
            "2026-11-30 07:45:10.000 [saguaro] saguaro ds4 serve: request 1: prompt 16008 tokens = 0 reused "
            "+ 16008 read in 9000 ms (1778.7 tok/s), 2 generated in 300 ms\n"
            "2026-11-30 07:46:05.000 [saguaro] saguaro ds4 serve: request 5: prompt 16035 tokens = 16023 reused "
            "+ 12 read in 55 ms (218.2 tok/s), 1 generated in 200 ms\n", encoding="utf-8")
        scan = PB.scan_logs([str(fixed)], "ds4")
        self.assertEqual(scan["prompt_reused_last"], 16023)
        self.assertEqual(PB.evidence_lines("ds4", scan)[2], "restore=1")
        self.assertEqual(PB.evidence_lines("ds4", scan)[3], "restore_reused=16023")

    def test_read_windows_and_park_times_come_off_the_stamped_lines(self):
        log = SCRATCH / "timed.log"
        log.write_text(
            "saguaro ds4 serve: 4 conversations at once (--parallel): GEN needs rid=<id>; STOP <rid>\n"
            "saguaro ds4 serve: request 3: prompt 200 tokens = 0 reused + 200 read in 3100 ms, 1 generated\n"
            "2026-11-30 07:45:50.000 [saguaro] saguaro ds4 serve: request 3: prompt 200 tokens = 0 reused "
            "+ 200 read in 3100 ms, 1 generated\n"
            "2026-11-30 07:45:52.000 [saguaro] saguaro ds4 slots: saved a 16023-token conversation "
            "(0.03 GB in RAM in 0.0 s); 1 in RAM\n", encoding="utf-8")
        scan = PB.scan_logs([str(log)], "ds4")
        t_end = PB.parse_ts("2026-11-30 07:45:50.000 x")
        self.assertEqual([round(w[0] - t_end, 3) for w in scan["windows"]], [-3.1])   # the read's own 3100 ms
        self.assertEqual([round(w[1] - t_end, 3) for w in scan["windows"]], [0.0])
        self.assertEqual(len(scan["park_times"]), 1)
        self.assertAlmostEqual(scan["park_times"][0] - PB.parse_ts("2026-11-30 07:45:52.000 x"), 0.0, places=2)
        self.assertIsNone(PB.parse_ts("saguaro ds4 serve: no stamp here"))


class ParkMidstream(unittest.TestCase):
    """The park-inside-the-stream confirmation, from timings + the log's park NOTE stamps."""

    def t(self, **over):
        d = {"token_times": [1000.0 + i for i in range(11)], "b_start": 1000.0, "b_end": 1010.0,
             "c_sent": 1002.0, "c_list": [{"sent": 1002.0}]}
        d.update(over)
        return d

    def test_ds4_stamp_inside_the_stream(self):
        self.assertEqual(PB.park_midstream("ds4", self.t(), [1005.0])[0], 1)

    def test_ds4_stamp_only_after_it_is_no_park_beside(self):
        # ref/ds4-run1.out: the NOTE landed after B ended - A was set aside at the switch, not beside B
        self.assertEqual(PB.park_midstream("ds4", self.t(), [1012.0, 1020.0])[0], 0)
        self.assertEqual(PB.park_midstream("ds4", self.t(), [])[0], 0)

    def test_mm3_deferred_note_is_parked_at_c_arrival(self):
        # S7: the background park's NOTE prints at the NEXT request, so its stamp is not the park time -
        # C's arrival is, and two NOTEs (the deferred print + the end-of-run save) with C inside prove it
        self.assertEqual(PB.park_midstream("mm3", self.t(), [1012.0, 1020.0])[0], 1)

    def test_mm3_inline_note_inside_the_stream(self):
        self.assertEqual(PB.park_midstream("mm3", self.t(), [1005.0])[0], 1)

    def test_mm3_one_note_after_the_stream_is_only_the_end_save(self):
        self.assertEqual(PB.park_midstream("mm3", self.t(), [1020.0])[0], 0)

    def test_no_stream_no_window(self):
        self.assertEqual(PB.park_midstream("ds4", {}, [1005.0])[0], 0)


class Verdict(unittest.TestCase):
    ON = {"n_tokens": "200", "max_gap": "3.700", "p99_gap": "0.060", "during_max_gap": "3.700",
          "during_n": "150", "outside_n": "150", "outside_max_gap": "0.080", "outside_p99_gap": "0.060"}
    OFF = {"n_tokens": "200", "max_gap": "3.750", "p99_gap": "1.100", "during_max_gap": "3.750",
           "during_n": "150", "outside_n": "150", "outside_max_gap": "2.400", "outside_p99_gap": "1.100"}

    def test_pass_needs_every_half(self):
        kind, lines = PB.verdict(self.ON, self.OFF, 1, 0.6, "1")
        self.assertEqual(kind, "PASS")
        self.assertTrue(any("2.400" in l and "0.080" in l for l in lines))   # both arms' outside numbers printed

    def test_the_outside_read_gap_is_the_one_compared(self):
        # the overall max (3.7 s both arms, ref/*-run1.out) is C's own prompt read; the verdict reads outside
        self.assertEqual(PB.verdict({**self.ON, "outside_max_gap": "3.700"}, self.OFF, 1, 0.6, "1")[0], "CHECK")

    def test_no_park_beside_the_stream_is_inconclusive(self):
        kind, lines = PB.verdict(self.ON, self.OFF, 1, 0.6, "0")
        self.assertEqual(kind, "INCONCLUSIVE")
        self.assertTrue(any("INCONCLUSIVE" in l for l in lines))
        self.assertEqual(PB.verdict(self.ON, self.OFF, 1, 0.6)[0], "INCONCLUSIVE")   # not measured either

    def test_not_much_better_is_a_check(self):
        self.assertEqual(PB.verdict({**self.ON, "outside_max_gap": "1.800"}, self.OFF, 1, 0.6, "1")[0], "CHECK")

    def test_no_restore_fails(self):
        self.assertEqual(PB.verdict(self.ON, self.OFF, 0, 0.6, "1")[0], "FAIL")

    def test_a_dead_arm_checks(self):
        self.assertEqual(PB.verdict({"max_gap": ""}, self.OFF, 1, 0.6, "1")[0], "CHECK")
        self.assertEqual(PB.verdict({}, {}, 1, 0.6, "1")[0], "CHECK")
        self.assertEqual(PB.verdict({"max_gap": ""}, self.OFF, 0, 0.6, "1")[0], "CHECK")   # dead, not FAIL

    def test_gap_ratio_moves_the_line(self):
        self.assertEqual(PB.verdict({**self.ON, "outside_max_gap": "1.800"}, self.OFF, 1, 0.9, "1")[0], "PASS")

    def test_an_old_stats_file_falls_back_to_the_overall_max(self):
        on = {"max_gap": "0.080"}
        off = {"max_gap": "2.400"}
        self.assertEqual(PB.verdict(on, off, 1, 0.6, "1")[0], "PASS")


class StreamAgainstAFakeServer(unittest.TestCase):
    """collect() end to end: a fake /v1/chat/completions streaming N tokens and answering C after a pause."""

    N = 12

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(StreamAgainstAFakeServer.N):
                    chunk = {"choices": [{"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.02)
                    if i == 2:
                        self.wfile.write(b": keep-alive\n\n")   # a comment mid-stream: not a token
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                time.sleep(0.05)
                StreamAgainstAFakeServer.owner.c_seen = StreamAgainstAFakeServer.owner.now()
                out = json.dumps({"choices": [{"message": {"content": "here"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        def log_message(self, *a):
            pass

    def setUp(self):
        type(self).owner = self
        self.c_seen = None
        self.now = time.monotonic
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), StreamAgainstAFakeServer.H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _b(self):
        return {"model": "m", "messages": [{"role": "user", "content": "go"}], "max_tokens": 600,
                "temperature": 0}

    def test_collect_records_times_and_fires_c_at_the_trigger(self):
        t = PB.collect(self.port, self._b(), [{"model": "m", "messages": [], "max_tokens": 1}], 3, 60)
        self.assertEqual(len(t["token_times"]), self.N)      # every content chunk counted, comments not
        self.assertEqual(t["content_chars"], sum(len(f"w{i} ") for i in range(self.N)))
        self.assertTrue(t["c_fired"] and t["c_ok"])
        self.assertGreaterEqual(t["c_sent"], t["token_times"][2])   # fired only once token 3 had landed
        self.assertGreater(t["c_done"], t["c_sent"])
        self.assertLess(t["c_done"], t["b_end"])             # C was answered while B was still streaming
        s = PB.stats(t)
        self.assertEqual(s["during"]["n"] + s["before"]["n"], self.N - 1)

    def test_every_c_fires_at_once_and_all_are_answered(self):
        # k = conversations-at-once minus 1: the slots overflow beside the stream, not one C at a time
        bodies = [{"model": "m", "messages": [], "max_tokens": 1} for _ in range(3)]
        t = PB.collect(self.port, self._b(), bodies, 3, 60)
        self.assertEqual(t["n_c"], 3)
        self.assertTrue(t["c_fired"] and t["c_ok"])          # c_ok: every C got its 200
        self.assertEqual(len(t["c_list"]), 3)
        self.assertTrue(all(r["ok"] and r["sent"] is not None for r in t["c_list"]))
        self.assertEqual(t["c_sent"], min(r["sent"] for r in t["c_list"]))
        self.assertEqual(t["c_done"], max(r["done"] for r in t["c_list"]))

    def test_no_third_conversation_needs_no_third_body(self):
        t = PB.collect(self.port, self._b(), [], 3, 60)
        self.assertEqual(len(t["token_times"]), self.N)
        self.assertFalse(t["c_fired"])
        self.assertIsNone(t["c_sent"])

    def test_main_stream_writes_the_timings_file(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        body = SCRATCH / "b.json"
        body.write_text(json.dumps(self._b()), encoding="utf-8")
        out = SCRATCH / "cli-timings.json"
        rc = PB.main(["stream", "--body-b", str(body), "--out", str(out), "--port", str(self.port),
                      "--trigger", "500", "--max-tokens", "42"])
        self.assertEqual(rc, 0)                              # tokens arrived: 0 is the only failing answer
        t = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(t["token_times"]), self.N)
        self.assertFalse(t["c_fired"])                       # trigger 500 never came


class CLISmoke(unittest.TestCase):
    def test_stats_with_the_engine_log_marks_reads_and_parks(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        t = fake_timings(c="before")                         # the 2.0 s stall lands inside the park window
        timings = _write_timings("cli-win.json", t)
        stall_t = t["token_times"][50]
        log = SCRATCH / "cli-win.log"
        log.write_text(
            f"{fmt_ts(stall_t - 0.01)} [saguaro] saguaro mm3 serve: request 3 (sequence 1): prompt 205 tokens "
            "= 0 reused + 205 read in 1890 ms, 1 generated in 200 ms - stop\n"
            f"{fmt_ts(t['token_times'][100])} [saguaro] sessions: saved a conversation of 16000 tokens (1.26 GB) "
            "in 0.7 s\n"
            f"{fmt_ts(t['b_end'] + 30.0)} [saguaro] sessions: saved a conversation of 16010 tokens (1.26 GB) "
            "in 0.8 s\n", encoding="utf-8")
        out = SCRATCH / "cli-win.stats"
        self.assertEqual(PB.main(["stats", "--timings", str(timings), "--engine", "mm3",
                                  "--engine-log", str(log), "--out", str(out)]), 0)
        kv = PB.read_kv(str(out))
        self.assertEqual(kv["park_inside"], "1")             # an inline NOTE inside the window (mm3 also two)
        self.assertAlmostEqual(float(kv["during_max_gap"]), 2.0, places=3)
        self.assertLess(float(kv["outside_max_gap"]), 0.1)   # the 2.0 s stall overlapped C's marked read
        self.assertEqual(int(kv["outside_n"]), int(kv["during_n"]) - 1)

    def test_evidence_and_verdict_modes_end_to_end(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        log = SCRATCH / "cli.log"
        log.write_text(MM3_LOG, encoding="utf-8")
        evid = SCRATCH / "arm.evid"
        self.assertEqual(PB.main(["evidence", "--engine", "mm3", "--logs", str(log), "--out", str(evid)]), 0)
        kv = PB.read_kv(str(evid))
        self.assertEqual((kv["offthread"], kv["restore"]), ("1", "1"))
        on, off = SCRATCH / "on.stats", SCRATCH / "off.stats"
        _write_timings("cli-on.json", fake_timings(step=0.05, stall=0.06, c="before"))
        _write_timings("cli-off.json", fake_timings(step=0.05, stall=2.5, c="before"))
        PB.main(["stats", "--timings", str(SCRATCH / "cli-on.json"), "--out", str(on)])
        PB.main(["stats", "--timings", str(SCRATCH / "cli-off.json"), "--out", str(off)])
        self.assertEqual(PB.main(["verdict", "--on", str(on), "--off", str(off), "--restored", "1",
                                  "--park-inside", "1"]), 0)   # no engine log: max_gap compared, park given


if __name__ == "__main__":
    unittest.main(verbosity=2)
