#!/usr/bin/env python3
"""tools/card_tests/test_interactive_beside.py - interactive_beside's logic on a fake Saguaro, no card and no GPU.

The card run (the manager's, on a real model) needs a loaded model and traffic; the tool's logic does not.  This
drives tools/card_tests/interactive_beside.py against a fake HTTP server that speaks the routes the tool uses
(/health, /v1/models, /metrics, /v1/chat/completions with stream=True) and answers from scripts, not a model:

  * KNOWN DELAYS: a first-token delay and a token interval the tool must measure back - ttft, tok/s and total
    come out at the scripted figures within tolerance, and median / p90 / worst are the pinned percentile values;
  * ERRORS AND 503s: an HTTP error answer and an error envelope mid-stream are both COUNTED in the report and in
    the run's JSON (status carried), never hidden, and the run exits 1;
  * the priority field, the --picture file, the fixed prompt set's sizes and determinism, the --every cadence,
    and the key never being printed.

Run:  python3 tools/card_tests/test_interactive_beside.py   (or: python -m unittest tools.card_tests.test_interactive_beside)

CPU only, under a minute: no GPU, no engine, no network beyond 127.0.0.1.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interactive_beside as IB   # noqa: E402
import picture_beside as PB       # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch" / "test_interactive_beside"


# --------------------------------------------------------------------------------------------- the fake server

class FakeState:
    """What one fake server is configured to be, for one test."""

    def __init__(self, **kw):
        self.health_status = kw.get("health_status", "ok")
        self.model = kw.get("model", "fake-9b")
        self.max_context = kw.get("max_context", 32768)
        self.version = kw.get("version", "1.4.1-test")
        self.metrics_engine = kw.get("metrics_engine", None)      # None: the defaults below
        self.require_key = kw.get("require_key", False)
        self.key = kw.get("key", "secret-key-abc")
        self.first_delay = kw.get("first_delay", 0.05)            # s before the first token
        self.interval = kw.get("interval", 0.02)                  # s between tokens
        self.token_cap = kw.get("token_cap", 64)                  # the most tokens one answer carries
        self.read_tok_s = kw.get("read_tok_s", 1000.0)            # the read speed the timings report
        self.error_status = kw.get("error_status", None)          # e.g. 503: the first error_count answers
        self.error_count = kw.get("error_count", 0)               # ... fail with that status
        self.error_mid = kw.get("error_mid", False)               # an error envelope after two tokens instead
        self.error_mid_why = kw.get("error_mid_why", "the engine stopped: no progress for 60 s")
        self.parallel = kw.get("parallel", 2)                     # /health capabilities: conversations at once
        self.prompt_trap = kw.get("prompt_trap", "SECRET-OTHER-PROMPT")   # text planted in /metrics' request history
        self.health_probes = 0                                    # how many /health probes the server has seen
        self.lock = threading.Lock()
        self.requests = []                                        # (time.time(), body), in arrival order
        self.n_chats = 0


class FakeHandler(BaseHTTPRequestHandler):
    server_version = "FakeSaguaro/1.0"
    protocol_version = "HTTP/1.0"        # every answer ends at the connection's close: the SSE shape urllib reads

    def log_message(self, *a):                                        # silence the request log
        pass

    @property
    def st(self):
        return self.server.st

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if not self.st.require_key:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        return given == self.st.key

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            with self.st.lock:
                self.st.health_probes += 1
            if self.st.health_status != "ok":
                return self._send(503, {"status": self.st.health_status})
            return self._send(200, {"status": "ok", "model": self.st.model, "max_context": self.st.max_context,
                                    "version": self.st.version, "images": False, "api_key": self.st.require_key,
                                    "capabilities": {"parallel": self.st.parallel, "engine": "fake",
                                                     "max_context": self.st.max_context}})
        if path == "/v1/models":
            return self._send(200, {"data": [{"id": self.st.model}]})
        if path == "/metrics":
            if not self._authorized():
                return self._send(401, {"error": {"message": "missing key"}})
            eng = self.st.metrics_engine if self.st.metrics_engine is not None else {
                "model": self.st.model, "max_context": self.st.max_context, "saguaro_version": self.st.version,
                "vram_slots": 2, "ram_slots": 4, "expert_slots": 8}
            # a request history carrying someone else's prompt: record_server_settings must never keep it
            return self._send(200, {"engine": eng, "live": {"state": "idle", "active": 0, "queued": 0},
                                    "requests": [{"prompt": self.st.prompt_trap, "completion": "x"}]})
        if path == "/status":
            return self._send(200, {"busy": False, "queued": 0})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "not found"}})
        if not self._authorized():
            return self._send(401, {"error": {"message": "missing or wrong API key"}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
        except (ValueError, TypeError):
            return self._send(400, {"error": {"message": "bad body"}})
        with self.st.lock:
            self.st.requests.append((time.time(), body))
            n = self.st.n_chats
            self.st.n_chats += 1
        if self.st.error_status is not None and n < self.st.error_count:
            return self._send(self.st.error_status,
                              {"error": {"message": "the model is loading, retry after 5 s"}})
        return self._stream(body)

    def _prompt_tokens(self, body):
        """The fake prompt-token count: ~4 characters a token over the text of every message."""
        n = 0
        for m in body.get("messages") or []:
            content = m.get("content")
            if isinstance(content, str):
                n += len(content) // 4 + 1
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        n += len(part.get("text", "")) // 4 + 1
                    elif part.get("type") == "image_url":
                        n += 200
        return n

    def _chunk(self, delta, finish=None, extra=None):
        c = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": int(time.time()),
             "model": self.st.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if extra:
            c.update(extra)
        return c

    def _write(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
        self.wfile.flush()

    def _stream(self, body):
        st = self.st
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        prompt = self._prompt_tokens(body)
        n_tok = min(int(body.get("max_tokens") or 0), st.token_cap)
        if st.error_mid:
            if st.first_delay:
                time.sleep(st.first_delay)
            self._write(self._chunk({"role": "assistant", "content": ""}))
            for _ in range(2):
                time.sleep(st.interval)
                self._write(self._chunk({"content": "tok "}))
            self._write({"error": {"message": st.error_mid_why, "type": "engine_fault"}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        if st.first_delay:
            time.sleep(st.first_delay)
        self._write(self._chunk({"role": "assistant", "content": ""}))
        for _ in range(n_tok):
            time.sleep(st.interval)
            self._write(self._chunk({"content": "tok "}))
        self._write(self._chunk({}, "stop", extra={
            "usage": {"prompt_tokens": prompt, "completion_tokens": n_tok, "total_tokens": prompt + n_tok,
                      "prompt_tokens_details": {"cached_tokens": 0}},
            "timings": {"cache_n": 0, "prompt_n": prompt, "prompt_ms": round(prompt / st.read_tok_s * 1000, 1),
                        "prompt_per_second": st.read_tok_s, "predicted_n": n_tok,
                        "predicted_ms": round(n_tok * st.interval * 1000, 1),
                        "predicted_per_second": round(1 / st.interval, 1) if st.interval else None}}))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeServer:
    """A fake Saguaro on an ephemeral port, configured by a FakeState."""

    def __init__(self, **kw):
        self.st = FakeState(**kw)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        self.httpd.st = self.st
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        return False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def run_script(args):
    """Run interactive_beside.main(argv) with stdout/stderr captured; return (rc, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = IB.main(args)
    return rc, out.getvalue(), err.getvalue()


_counter = [0]


def run_json(srv_args, **extra):
    """Run the tool (each run with its own --out); return (rc, out, err, json).  The base keeps the phases short
    (0.5 s each) so the suite stays fast - a test that needs longer passes its own --phase-seconds / --*-seconds
    (the last one on the command line wins)."""
    _counter[0] += 1
    out_path = SCRATCH / f"run{_counter[0]}.json"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    args = ["--ready-timeout", "0", "--request-timeout", "20", "--phase-seconds", "1.5",
            "--out", str(out_path), *srv_args, *extra]
    rc, out, err = run_script(args)
    data = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    return rc, out, err, data


def phase(data, name):
    """One phase of a run's JSON by name."""
    return next(p for p in data["phases"] if p["name"] == name)


# --------------------------------------------------------------------------------------------- the tests

class TestNumbers(unittest.TestCase):
    def test_ttft_toks_and_total_match_the_scripted_delays(self):
        # scripted: first token at 0.2 s, one token every 0.05 s, 10 tokens -> tok/s ~ 1/(0.05) = 20
        with FakeServer(first_delay=0.2, interval=0.05) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "10"])
        self.assertEqual(rc, 0, out + err)
        st = phase(data, "interactive")["interactive"]
        self.assertEqual(st["requests"], 1)
        self.assertEqual(st["errors"], 0)
        ttft = st["ttft_s"]["median"]
        self.assertGreaterEqual(ttft, 0.18, out)          # 0.2 scripted, minus scheduling luck
        self.assertLessEqual(ttft, 0.45, out)
        rate = st["tok_s"]["median"]
        self.assertGreaterEqual(rate, 14.0, out)          # 20 scripted
        self.assertLessEqual(rate, 26.0, out)
        total = st["total_s"]["median"]
        self.assertGreaterEqual(total, 0.2 + 10 * 0.05 * 0.7, out)
        self.assertLessEqual(total, 0.2 + 10 * 0.05 + 0.3, out)
        self.assertEqual(st["records"][0]["tokens"], 10)

    def test_a_one_token_answer_has_no_rate_rather_than_a_zero_one(self):
        # one token carries no rate: the record's tok_s is None so the summaries skip it instead of folding a
        # fabricated 0.0 into their worst (min) - the review's N2.
        with FakeServer(first_delay=0.02, interval=0.02) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "1"])
        self.assertEqual(rc, 0, out + err)
        st = phase(data, "interactive")["interactive"]
        self.assertEqual(st["requests"], 1)
        self.assertEqual(st["errors"], 0)
        rec = st["records"][0]
        self.assertEqual(rec["tokens"], 1, out)
        self.assertIsNone(rec["tok_s"], out)
        self.assertIsNotNone(rec["ttft"], out)               # the first token still measured
        self.assertEqual(st["tok_s"]["n"], 0, out)           # and the summary says so, instead of a 0.0 worst

    def test_percentile_is_nearest_rank(self):
        xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.assertEqual(IB.percentile(xs, 0.5), 5)          # ceil(5) - 1
        self.assertEqual(IB.percentile(xs, 0.9), 9)          # ceil(9) - 1
        self.assertIsNone(IB.percentile([], 0.9))

    def test_summarise_takes_median_p90_and_the_right_worst(self):
        s = IB.summarise([1.0, 2.0, 3.0, 4.0])
        # nearest rank: median = s[ceil(0.5*4)-1] = s[1] = 2, p90 = s[ceil(0.9*4)-1] = s[3] = 4
        self.assertEqual((s["median"], s["p90"], s["worst"], s["n"]), (2.0, 4.0, 4.0, 4))
        s = IB.summarise([1.0, 2.0, 3.0, 4.0], worst="min")
        self.assertEqual(s["worst"], 1.0)
        empty = IB.summarise([])
        self.assertEqual((empty["median"], empty["p90"], empty["worst"], empty["n"]), (None, None, None, 0))

    def test_side_stats_counts_errors_and_cuts_without_hiding_them(self):
        ok = {"ttft": 0.1, "tok_s": 10.0, "total": 1.0, "error": None, "cut": False, "status": None, "kind": None}
        err = {"ttft": None, "tok_s": None, "total": 0.0, "error": "HTTP 503: loading", "cut": False,
               "status": 503, "kind": None}
        cut = {"ttft": 0.1, "tok_s": 5.0, "total": 2.0, "error": "cut by this tool", "cut": True,
               "status": None, "kind": None}
        st = IB.side_stats([ok, err, cut])
        self.assertEqual((st["requests"], st["errors"], st["cut"]), (3, 1, 1))
        self.assertEqual(st["error_list"], [{"status": 503, "why": "HTTP 503: loading"}])
        self.assertEqual(st["ttft_s"]["n"], 1)               # only the answered request is measured
        self.assertEqual(st["tok_s"]["worst"], 10.0)


def _chunk(delta, finish=None):
    """One SSE chunk line, the shape the fake server and a real server both send."""
    return "data: " + json.dumps({"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0,
                                  "model": "fake-9b",
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


class _StubStreamClient:
    """A PB.Client stand-in for measure_stream: yields canned lines, then ends the way the test says - either the
    stream closed on a set stop (cut=True, what the shared client does when it drops the connection) or a plain
    end.  No socket, no sleep, so the two endings are pinned deterministically."""

    def __init__(self, lines: list, cut: bool = False):
        self.lines = lines
        self.cut = cut

    def post_stream(self, path: str, body: dict, timeout: float | None = None, stop=None):
        for line in self.lines:
            yield line
        if self.cut:
            raise PB.StreamClosed()


class TestErrors(unittest.TestCase):
    def test_a_finished_stream_that_meets_a_stop_is_not_called_a_cut(self):
        # the review's N4: a phase ending as the last answer lands makes the shared client raise StreamClosed on a
        # stream that had already completed.  Only a stream with no finish_reason really was cut.
        finished = [_chunk({"content": "tok "}), _chunk({}, "stop")]
        rec = IB.measure_stream(_StubStreamClient(finished, cut=True), IB.interactive_body("fake-9b", 0, None, None, 4))
        self.assertEqual(rec["finish"], "stop")
        self.assertFalse(rec["cut"])
        self.assertIsNone(rec["error"])
        self.assertEqual(rec["tokens"], 1)
        st = IB.side_stats([rec])
        self.assertEqual((st["requests"], st["errors"], st["cut"]), (1, 0, 0))
        self.assertEqual(st["tok_s"]["n"], 0)                 # one token: no rate, but still an answer

        cut = [_chunk({"content": "tok "})]
        rec2 = IB.measure_stream(_StubStreamClient(cut, cut=True), IB.interactive_body("fake-9b", 0, None, None, 4))
        self.assertIsNone(rec2["finish"])
        self.assertTrue(rec2["cut"])
        self.assertEqual(rec2["error"], "cut by this tool")
        st2 = IB.side_stats([rec2])
        self.assertEqual((st2["requests"], st2["errors"], st2["cut"]), (1, 0, 1))

    def test_http_errors_are_counted_not_hidden(self):
        with FakeServer(error_status=503, error_count=9) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "2", "--every", "0.05",
                                           "--interactive-max-tokens", "4"])
        self.assertEqual(rc, 1, out + err)                   # errors make the run exit 1
        st = phase(data, "interactive")["interactive"]
        self.assertEqual((st["requests"], st["errors"]), (2, 2))
        self.assertEqual([e["status"] for e in st["error_list"]], [503, 503])
        self.assertIn("2 errors", out)
        self.assertIn("error x2: HTTP 503", out)             # grouped, said in the text too

    def test_a_mid_stream_error_is_counted(self):
        with FakeServer(error_mid=True) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "8"])
        self.assertEqual(rc, 1, out + err)
        st = phase(data, "interactive")["interactive"]
        self.assertEqual((st["requests"], st["errors"]), (1, 1))
        self.assertIn("no progress", st["error_list"][0]["why"])
        self.assertEqual(st["ttft_s"]["n"], 0)               # the two tokens are no answer

    def test_a_cut_request_is_counted_as_cut_not_error(self):
        # first_delay long enough that the run's own stop cuts the request mid-stream
        with FakeServer(first_delay=5.0) as srv:
            stop = threading.Event()
            body = IB.interactive_body("fake-9b", 0, None, "high", 8)
            client = PB.Client(srv.url, "", 10.0)

            def stopper():
                time.sleep(0.3)
                stop.set()

            threading.Thread(target=stopper, daemon=True).start()
            t0 = time.monotonic()
            rec = IB.measure_stream(client, body, stop=stop)
            self.assertLess(time.monotonic() - t0, 3.0)      # the close ended it at once, not at 5 s
        self.assertTrue(rec["cut"])
        self.assertEqual(rec["status"], None)
        self.assertIn("cut", rec["error"])


class TestAgents(unittest.TestCase):
    def test_the_answer_tok_s_and_the_read_speed_come_back(self):
        # scripted: tokens every 0.05 s -> answer tok/s ~ 20; the server reports a 500 tok/s read.  The
        # interactive load is kept to one tiny prompt so the agents phase carries the measurement.
        with FakeServer(first_delay=0.02, interval=0.05, read_tok_s=500.0) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--agents", "1",
                                           "--agent-answer-tokens", "8", "--read-answer-tokens", "4",
                                           "--read-tokens", "800"])
        self.assertEqual(rc, 0, out + err)
        ast = phase(data, "agents")["agents"]
        self.assertGreaterEqual(ast["answer"]["tok_s"]["n"], 1, out)
        rate = ast["answer"]["tok_s"]["median"]
        self.assertGreaterEqual(rate, 14.0, out)          # 20 scripted
        self.assertLessEqual(rate, 26.0, out)
        self.assertEqual(ast["read"]["read_tok_s"]["median"], 500.0)   # the server's own figure
        self.assertGreaterEqual(ast["read"]["ttft_s"]["n"], 1, out)
        self.assertIn("agents:", out)
        self.assertIn("read_tok_s", out)

    def test_every_read_is_a_new_prompt(self):
        # the interactive prompt carries a different max_tokens (6) than the agent read (4), so the filter below
        # isolates the agent reads; across the run's phases every read must be a distinct prompt (no cache reuse).
        with FakeServer(first_delay=0.0, interval=0.005) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "6", "--agents", "1",
                                           "--agent-answer-tokens", "8", "--read-answer-tokens", "4",
                                           "--read-tokens", "400"])
        self.assertEqual(rc, 0, out + err)
        reads = [b for _t, b in srv.st.requests if b.get("max_tokens") == 4]
        self.assertGreaterEqual(len(reads), 2)
        texts = [b["messages"][0]["content"][0]["text"] for b in reads]
        self.assertEqual(len(set(texts)), len(texts), out)      # a new prompt every time

    def test_the_agent_priority_rides_and_differs_from_the_interactive_one(self):
        with FakeServer() as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--agents", "1",
                                           "--agent-answer-tokens", "8", "--read-answer-tokens", "4",
                                           "--read-tokens", "400", "--priority", "normal",
                                           "--agent-priority", "low"])
        self.assertEqual(rc, 0, out + err)
        prios = {b.get("priority") for _t, b in srv.st.requests}
        self.assertEqual(prios, {"normal", "low"})

    def test_agents_zero_sends_no_agent_requests(self):
        with FakeServer() as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "2", "--every", "0.05",
                                           "--interactive-max-tokens", "16", "--agents", "0"])
        self.assertEqual(rc, 0, out + err)
        # with no agents, only the interactive phase runs and carries no agent figures
        self.assertEqual([p["name"] for p in data["phases"]], ["interactive"])
        self.assertIsNone(phase(data, "interactive")["agents"])
        self.assertTrue(all(b.get("max_tokens") == 16 for _t, b in srv.st.requests))

    def test_read_speed_of_the_three_spellings(self):
        self.assertEqual(IB.read_speed_of({"timings": {"prompt_per_second": 812.5}}), 812.5)
        self.assertEqual(IB.read_speed_of({"usage": {"prompt_tokens": 600}, "ttft": 2.0}), 300.0)
        self.assertIsNone(IB.read_speed_of({"error": "HTTP 503: loading"}))
        self.assertIsNone(IB.read_speed_of({}))

    def test_agent_stats_counts_each_workload(self):
        def rec(kind, **kw):
            r = {"ttft": 0.1, "tok_s": 10.0, "total": 1.0, "error": None, "cut": False, "status": None,
                 "usage": {}, "timings": {"prompt_per_second": 500.0}, "kind": kind}
            r.update(kw)
            return r

        recs = [rec("answer"), rec("read"), rec("answer", error="HTTP 400: bad", status=400),
                rec("read", cut=True, error="cut by this tool")]
        st = IB.agent_stats(recs)
        self.assertEqual((st["requests"], st["errors"], st["cut"]), (4, 1, 1))
        self.assertEqual(st["answer"]["requests"], 2)
        self.assertEqual(st["answer"]["errors"], 1)
        self.assertEqual(st["read"]["requests"], 2)
        self.assertEqual(st["read"]["cut"], 1)
        self.assertEqual(st["read"]["read_tok_s"]["median"], 500.0)   # only the answered read counts


class TestRequests(unittest.TestCase):
    def test_the_priority_rides_in_the_body(self):
        with FakeServer() as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--priority", "low"])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(srv.st.requests[0][1]["priority"], "low")
        with FakeServer() as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4"])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(srv.st.requests[0][1]["priority"], "high")     # the default
        self.assertTrue(srv.st.requests[0][1]["stream"])

    def test_thinking_is_off_by_default_and_on_only_when_asked(self):
        # the shared client's own convention (picture_beside.py:96, :292): the tool sends THINK_OFF_KWARGS unless
        # --thinking says on, so the run never rides the server's run-config default by accident.
        import types
        off = IB.interactive_body("fake-9b", 0, None, "high", 8)
        self.assertEqual(off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(off["reasoning_effort"], "off")
        on = IB.interactive_body("fake-9b", 0, None, "high", 8, thinking_on=True)
        self.assertNotIn("chat_template_kwargs", on)
        self.assertNotIn("reasoning_effort", on)

        opts = types.SimpleNamespace(agent_answer_tokens=8, read_tokens=40, read_answer_tokens=4, thinking="off")
        for kind in ("answer", "read"):
            body = IB.agent_body("fake-9b", kind, "seed", opts, None)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False}, kind)
            self.assertEqual(body["reasoning_effort"], "off", kind)
        opts.thinking = "on"
        for kind in ("answer", "read"):
            body = IB.agent_body("fake-9b", kind, "seed", opts, None)
            self.assertNotIn("chat_template_kwargs", body, kind)
            self.assertNotIn("reasoning_effort", body, kind)

        with FakeServer() as srv:      # and both sides on the wire, interactive and agent alike
            rc, out, err, _data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                            "--interactive-max-tokens", "16", "--agents", "1",
                                            "--agent-answer-tokens", "8", "--read-answer-tokens", "4",
                                            "--read-tokens", "400", "--thinking", "on"])
        self.assertEqual(rc, 0, out + err)
        bodies = [b for _t, b in srv.st.requests]
        self.assertTrue(bodies, out)
        for b in bodies:
            self.assertNotIn("chat_template_kwargs", b, str(b)[:200])
            self.assertNotIn("reasoning_effort", b, str(b)[:200])

    def test_the_picture_file_rides_as_a_data_url(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        png = SCRATCH / "pic.png"
        png.write_bytes(PB.solid_png(8, 8, (10, 20, 30)))
        with FakeServer() as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--picture", str(png)])
        self.assertEqual(rc, 0, out + err)
        content = srv.st.requests[0][1]["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        import base64
        self.assertEqual(base64.b64decode(content[0]["image_url"]["url"].split(",", 1)[1]), png.read_bytes())
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_a_missing_picture_file_is_a_refusal(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, "--picture", "no/such/pic.png", "--ready-timeout", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing", err)

    def test_the_prompt_set_is_fixed_sized_and_deterministic(self):
        for question, target in IB.SHORT_PROMPTS:
            self.assertGreaterEqual(target, 200)             # the plan: ~200-800 tokens
            self.assertLessEqual(target, 800)
            self.assertTrue(question.endswith("."))
        a = IB.interactive_body("m", 2, None, "high", 64)
        b = IB.interactive_body("m", 2, None, "high", 64)
        self.assertEqual(a, b)                               # the same i gives the same prompt
        c = IB.interactive_body("m", 3, None, "high", 64)
        self.assertNotEqual(a["messages"][0]["content"][0]["text"], c["messages"][0]["content"][0]["text"])
        text = a["messages"][0]["content"][0]["text"]
        self.assertGreaterEqual(len(text) // 4, 200)         # ~4 characters a token, as the set assumes

    def test_the_cadence_honours_every(self):
        with FakeServer(first_delay=0.0, interval=0.005) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "3", "--every", "0.25",
                                           "--interactive-max-tokens", "2"])
        self.assertEqual(rc, 0, out + err)
        times = [t for t, _ in srv.st.requests]
        self.assertEqual(len(times), 3)
        self.assertGreaterEqual(times[1] - times[0], 0.2)    # one every --every s ...
        self.assertGreaterEqual(times[2] - times[0], 0.45)   # ... not bunched up

    def test_the_key_is_sent_and_never_printed(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        key_file = SCRATCH / "key"
        key_file.write_text("secret-key-abc\n", encoding="utf-8")
        with FakeServer(require_key=True, key="secret-key-abc") as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--key-file", str(key_file)])
        self.assertEqual(rc, 0, out + err)
        self.assertNotIn("secret-key-abc", out)
        self.assertNotIn("secret-key-abc", err)
        self.assertTrue(srv.st.requests)

    def test_a_missing_key_file_is_a_refusal(self):
        with FakeServer() as srv:
            rc, out, err = run_script(["--url", srv.url, "--key-file", "no/such/key", "--ready-timeout", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("key-file", err)

    def test_nobody_listening_is_a_refusal(self):
        with self.assertRaises(PB.Refused):
            PB.Client("http://127.0.0.1:9", request_timeout=3).health()


class TestPhases(unittest.TestCase):
    def test_the_three_phases_run_in_order_with_agents(self):
        with FakeServer(first_delay=0.0, interval=0.005) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--agents", "1", "--phase-seconds", "0.3",
                                           "--every", "0.05", "--interactive-max-tokens", "2",
                                           "--agent-answer-tokens", "2", "--read-answer-tokens", "2",
                                           "--read-tokens", "100"])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual([p["name"] for p in data["phases"]], ["interactive", "agents", "both"])
        # the interactive-only phase has no agent figures; the agents-only phase none interactive; both have both
        self.assertIsNotNone(phase(data, "interactive")["interactive"])
        self.assertIsNone(phase(data, "interactive")["agents"])
        self.assertIsNone(phase(data, "agents")["interactive"])
        self.assertIsNotNone(phase(data, "agents")["agents"])
        self.assertIsNotNone(phase(data, "both")["interactive"])
        self.assertIsNotNone(phase(data, "both")["agents"])

    def test_a_phase_length_option_overrides_the_shared_one(self):
        with FakeServer(first_delay=0.0, interval=0.005) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--agents", "1", "--phase-seconds", "0.3",
                                           "--both-seconds", "0.6", "--every", "0.05",
                                           "--interactive-max-tokens", "2", "--agent-answer-tokens", "2",
                                           "--read-answer-tokens", "2", "--read-tokens", "100"])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(phase(data, "interactive")["budget_s"], 0.3)
        self.assertEqual(phase(data, "both")["budget_s"], 0.6)

    def test_ctrl_c_stops_cleanly_and_cuts_its_own_requests(self):
        # a server that holds the first token 30 s: the interactive request is in flight when SIGINT lands, so the
        # tool must cut it (its own request), stop cleanly and still write the run's JSON - exit 130.
        SCRATCH.mkdir(parents=True, exist_ok=True)
        out_path = SCRATCH / "interrupted.json"
        if out_path.exists():
            out_path.unlink()
        with FakeServer(first_delay=30.0) as srv:
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "tools" / "card_tests" / "interactive_beside.py"),
                 "--url", srv.url, "--ready-timeout", "0", "--request-timeout", "60",
                 "--n", "5", "--every", "0.2", "--interactive-seconds", "60", "--out", str(out_path)],
                cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(0.05)
            # the signal only means something once the first request is really in flight: a fixed sleep let SIGINT
            # land while the subprocess was still importing under load, which tests nothing (the review's N3)
            deadline = time.monotonic() + 20.0
            while not srv.st.requests and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(srv.st.requests, "the tool never sent its first request")
            proc.send_signal(signal.SIGINT)
            try:
                out, err = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
                self.fail("the tool did not stop on SIGINT")
        self.assertEqual(proc.returncode, 130, out + err)
        self.assertTrue(out_path.is_file(), "the interrupted run wrote no JSON")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertTrue(data["interrupted"])
        recs = phase(data, "interactive")["interactive"]["records"]
        self.assertTrue(any(r["cut"] for r in recs), out)   # its own in-flight request was cut, not left running

    def test_ctrl_c_while_the_server_is_still_starting_leaves_cleanly(self):
        # the review's N3: a Ctrl-C before the tool's own handler goes in used to be an unhandled
        # KeyboardInterrupt - a traceback and exit 1.  No request is in flight there, so the clean 130 says so.
        with FakeServer(health_status="loading") as srv:
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "tools" / "card_tests" / "interactive_beside.py"),
                 "--url", srv.url, "--ready-timeout", "30", "--request-timeout", "5", "--n", "1"],
                cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            deadline = time.monotonic() + 20.0
            while srv.st.health_probes < 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertGreaterEqual(srv.st.health_probes, 1, "the tool never looked at /health")
            proc.send_signal(signal.SIGINT)
            try:
                out, err = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
                self.fail("the tool did not stop on SIGINT")
        self.assertEqual(proc.returncode, 130, out + err)
        self.assertNotIn("Traceback", out + err, out + err)
        self.assertIn("nothing to cancel", out + err, out + err)
        self.assertEqual(srv.st.requests, [], "the tool sent a request before the server was ready")


def _stat(median, p90, worst, n):
    return {"median": median, "p90": p90, "worst": worst, "n": n}


def _side(requests, errors, cut, ttft, tok, total, n):
    return {"requests": requests, "errors": errors, "cut": cut, "error_list": [],
            "ttft_s": _stat(*ttft), "tok_s": _stat(*tok), "total_s": _stat(*total), "records": []}


def _agents(requests, ans_tok, read_speed):
    return {"requests": requests, "errors": 0, "cut": 0, "error_list": [],
            "answer": _side(requests // 2, 0, 0, (0.1, 0.1, 0.2, requests // 2),
                            (ans_tok, ans_tok, ans_tok * 0.8, requests // 2),
                            (5.0, 6.0, 8.0, requests // 2), requests // 2),
            "read": {"requests": requests // 2, "errors": 0, "cut": 0, "error_list": [],
                     "ttft_s": _stat(1.0, 1.2, 1.5, requests // 2),
                     "tok_s": _stat(0, 0, 0, 0), "total_s": _stat(0, 0, 0, 0),
                     "read_tok_s": _stat(read_speed, read_speed, read_speed * 0.9, requests // 2),
                     "records": []}}


def make_run(model, ttft_med, ans_tok, read_speed):
    """A minimal but schema-valid run document, for the --compare tests."""
    return {"tool": "interactive_beside", "schema": 2, "model": model, "url": f"http://{model}",
            "phases": [
                {"name": "interactive", "budget_s": 70, "wall_s": 70, "interrupted": False,
                 "interactive": _side(8, 0, 0, (ttft_med, ttft_med * 1.5, ttft_med * 2, 8),
                                      (30.0, 30.0, 25.0, 8), (1.0, 1.5, 2.0, 8), 8),
                 "agents": None},
                {"name": "agents", "budget_s": 70, "wall_s": 70, "interrupted": False,
                 "interactive": None, "agents": _agents(10, ans_tok, read_speed)},
                {"name": "both", "budget_s": 70, "wall_s": 70, "interrupted": False,
                 "interactive": _side(8, 0, 0, (ttft_med * 1.2, ttft_med * 1.8, ttft_med * 2.4, 8),
                                      (28.0, 28.0, 22.0, 8), (1.2, 1.8, 2.4, 8), 8),
                 "agents": _agents(10, ans_tok * 0.9, read_speed * 0.9)}]}


class TestCompare(unittest.TestCase):
    def test_compare_prints_both_runs_and_writes_the_json(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        a_path, b_path = SCRATCH / "cmp_a.json", SCRATCH / "cmp_b.json"
        out_path = SCRATCH / "cmp_out.json"
        a_path.write_text(json.dumps(make_run("9b-today", 0.4, 30.0, 500.0)), encoding="utf-8")
        b_path.write_text(json.dumps(make_run("shared-model", 0.5, 27.0, 600.0)), encoding="utf-8")
        rc, out, err = run_script(["--compare", str(a_path), str(b_path), "--compare-out", str(out_path)])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("phase interactive:", out)
        self.assertIn("interactive.ttft_s.median", out)
        self.assertIn("0.4", out)                       # A's ttft
        self.assertIn("0.5", out)                       # B's ttft
        self.assertIn("+0.1", out)                      # the difference B - A
        self.assertTrue(out_path.is_file())
        result = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(result["tool"], "interactive_beside_compare")
        cmp_i = result["compare"]["interactive"]
        self.assertEqual(cmp_i["interactive.ttft_s.median"]["a"], 0.4)
        self.assertEqual(cmp_i["interactive.ttft_s.median"]["b"], 0.5)
        self.assertEqual(cmp_i["interactive.ttft_s.median"]["diff"], 0.1)
        cmp_a = result["compare"]["agents"]
        self.assertEqual(cmp_a["agents.read.read_tok_s.median"]["a"], 500.0)
        self.assertEqual(cmp_a["agents.read.read_tok_s.median"]["b"], 600.0)
        self.assertEqual(cmp_a["agents.read.read_tok_s.median"]["diff"], 100.0)

    def test_compare_of_a_missing_file_is_a_refusal(self):
        rc, out, err = run_script(["--compare", "no/such/a.json", "no/such/b.json"])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", err)

    def test_compare_of_a_non_run_is_a_refusal(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        p = SCRATCH / "not_a_run.json"
        p.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
        rc, out, err = run_script(["--compare", str(p), str(p)])
        self.assertEqual(rc, 2)
        self.assertIn("not an interactive_beside run", err)

    def test_compare_needs_no_server(self):
        # --compare must not contact a server: no --url, and it still works (the runs above were hand-made)
        rc, out, err = run_script(["--compare", "no/such/a.json", "no/such/b.json"])
        self.assertEqual(rc, 2)                        # it got as far as reading the files, not connecting
        self.assertNotIn("--url is required", err)

    def test_compare_over_two_real_runs(self):
        # two real runs (different first-token delays) compared for real: phase_metrics must read the tool's own
        # run output, not a hand-made document.  B's first token is later, so B's ttft median is above A's.
        SCRATCH.mkdir(parents=True, exist_ok=True)
        a_path, b_path = SCRATCH / "real_a.json", SCRATCH / "real_b.json"
        base = ["--ready-timeout", "0", "--request-timeout", "20", "--phase-seconds", "1.0",
                "--n", "2", "--every", "0.05", "--interactive-max-tokens", "4"]
        with FakeServer(first_delay=0.1, interval=0.02) as srv_a:
            rc, out, err = run_script([*base, "--url", srv_a.url, "--out", str(a_path)])
        self.assertEqual(rc, 0, out + err)
        with FakeServer(first_delay=0.3, interval=0.02) as srv_b:
            rc, out, err = run_script([*base, "--url", srv_b.url, "--out", str(b_path)])
        self.assertEqual(rc, 0, out + err)
        out_path = SCRATCH / "real_cmp.json"
        rc, out, err = run_script(["--compare", str(a_path), str(b_path), "--compare-out", str(out_path)])
        self.assertEqual(rc, 0, out + err)
        result = json.loads(out_path.read_text(encoding="utf-8"))
        cmp_i = result["compare"]["interactive"]
        self.assertGreater(cmp_i["interactive.ttft_s.median"]["b"], cmp_i["interactive.ttft_s.median"]["a"], out)
        self.assertEqual(cmp_i["interactive.requests"]["a"], 2)
        self.assertEqual(cmp_i["interactive.requests"]["b"], 2)


class TestServerSettings(unittest.TestCase):
    def test_the_settings_that_matter_are_recorded(self):
        with FakeServer(parallel=3) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4"])
        self.assertEqual(rc, 0, out + err)
        server = data["server"]
        self.assertEqual(server["model"], "fake-9b")
        self.assertEqual(server["version"], "1.4.1-test")
        self.assertEqual(server["slots"], 3)                 # /health capabilities.parallel
        self.assertEqual(server["max_context"], 32768)
        self.assertEqual(server["engine"], "fake")
        self.assertIn("slots 3", out)                         # said up front in the report too

    def test_never_records_keys_or_other_peoples_prompts(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        key_file = SCRATCH / "settings_key"
        key_file.write_text("secret-key-abc\n", encoding="utf-8")
        trap = "SECRET-OTHER-PROMPT-xyz"
        with FakeServer(require_key=True, key="secret-key-abc", prompt_trap=trap) as srv:
            rc, out, err, data = run_json(["--url", srv.url, "--n", "1", "--every", "0.05",
                                           "--interactive-max-tokens", "4", "--key-file", str(key_file)])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(data["server"]["slots"], 2)          # the settings still came through (with the key)
        blob = json.dumps(data)
        self.assertNotIn("secret-key-abc", blob)               # the key is never in the run's JSON
        self.assertNotIn("secret-key-abc", out)
        self.assertNotIn("secret-key-abc", err)
        self.assertNotIn(trap, blob)                           # /metrics' request history is not kept
        self.assertNotIn(trap, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)