"""serve/test_rank_serve.py - P5 item 4 end to end at the serve level (PLAN-p5-ranks step 3): one request
through a fake engine - the rank the server computed (the body's "rank" under the principal's ceiling) rides
the request's sampling to the engine's call, and the per-rank expert counters (SCHED-7, p5-rank-counters)
count the finished request under THAT rank (the request with no rank under the default 5).  CPU only: no
engine, no GPU - MockEngine's scripted completion with the engine's per-request report (the DONE hit fields
the drivers parse into engine.last).

    python -m unittest serve.test_rank_serve -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate                                   # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, PRIORITY_HIGH, PRIORITY_LOW,   # noqa: E402
                          Service)
from serve.test_fair import ROOT                                          # noqa: E402

MIB = 1024 * 1024


class RankEngine(MockEngine):
    """MockEngine that records each request's sampling and reports the engine's per-request figures - the DONE /
    BDONE hit fields the drivers parse into engine.last (hits, lookups, file_mb) - as a fresh dict per request,
    the identity the server's counting reads."""

    def __init__(self, tokenizer, script: str = "ok"):
        super().__init__(tokenizer, script)
        self.calls: list[dict] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(dict(sampling or {}))
        # the report goes in BEFORE the tokens: the server stops at the last one (MockEngine's tok_s path does
        # the same - "its DONE, before the last token: the server stops there"), so code after the yields would
        # never run
        self.last = {"generated": max_new, "decode_ms": 10.0, "prompt_ms": 5.0, "reused": 0,
                     "hits": 3, "lookups": 5, "file_mb": 2.0}
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class RankEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = RankEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def ask(self, req, conv=None):
        """One request through the server (the test_priority harness): checked, run, and its text collected."""
        self.svc.check_request(req)
        ids, thinking, max_new = self.svc.prepare([{"role": "user", "content": "hi"}], None,
                                                  {"enable_thinking": False}, 8)
        if conv is not None:
            opened = self.svc._conv_open

            def _conv_open(*a, **kw):
                c = opened(*a, **kw)
                c.priority = conv
                return c
            self.svc._conv_open = _conv_open
            self.addCleanup(setattr, self.svc, "_conv_open", opened)
        text = ""
        gen = self.svc.run(ids, thinking, None, max_new, req, threading.Event())
        for kind, val in gen:
            if kind == "event" and val.kind == "content":
                text += val.text
        return text

    def test_the_rank_rides_to_the_engine_and_the_counters_count_under_it(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            # (the agent being polite: rank 2, under the default ceiling 5 - kept as asked)
            self.assertEqual(self.ask({"rank": 2}), "ok")
            # (a request that names no rank: the default 5)
            self.assertEqual(self.ask({}), "ok")
        # the rank reached the engine's call - the wire-3 request frame's field, in the sampling the driver reads
        self.assertEqual(self.engine.calls[0]["_rank"], 2)
        self.assertEqual(self.engine.calls[1]["_rank"], 5)
        # and the per-rank expert ledger counted each finished request under ITS rank (SCHED-7):
        # hits 3, misses 5 - 3 = 2, bytes 2 MiB from the file_mb report
        snap = self.svc.expert_counters.snapshot()
        self.assertEqual(snap[2], {"hits": 3, "misses": 2, "bytes": 2 * MIB})
        self.assertEqual(snap[5], {"hits": 3, "misses": 2, "bytes": 2 * MIB})
        totals = self.svc.expert_counters.totals()
        self.assertEqual((totals["hits"], totals["misses"], totals["bytes"]),
                         (6, 4, 4 * MIB))          # the two requests' figures, each under its own rank

    def test_a_conversations_own_level_names_the_rank(self):
        """The Monitor's control: its level names the turn's rank too, under the ceiling; a rank the client named
        stays."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.ask({}, conv=PRIORITY_LOW)
            self.ask({"rank": 4}, conv=PRIORITY_LOW)
            self.ask({"priority": "low"}, conv=PRIORITY_HIGH)       # (8, held at the default ceiling 5)
            self.svc.rank_ceiling = 9
            self.ask({}, conv=PRIORITY_HIGH)
        self.assertEqual([c["_rank"] for c in self.engine.calls], [2, 4, 5, 8])

    def test_a_queued_turn_takes_the_new_level(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.svc.rank_ceiling = 9
            self.svc.fifo.set_capacity(1)
            hold, first, done = threading.Event(), threading.Event(), []
            real = self.engine.generate

            def generate(ids, max_new, sampling, cancel, embeddings=None):
                first.set()
                hold.wait(10)
                yield from real(ids, max_new, sampling, cancel, embeddings)
            self.engine.generate = generate
            a = threading.Thread(target=lambda: done.append(self.ask({"rank": 5, "priority": "high"})))
            a.start()
            self.assertTrue(first.wait(10))
            b = threading.Thread(target=lambda: done.append(self.ask({})))
            b.start()
            end = time.monotonic() + 10
            while not self.svc.waiting and time.monotonic() < end:
                time.sleep(0.005)
            queued = next(iter(self.svc.waiting))
            self.svc.set_conv_priority(queued.conv.id, "high")
            hold.set()
            a.join(10)
            b.join(10)
        self.assertEqual(done, ["ok", "ok"])
        self.assertEqual(sorted(c["_rank"] for c in self.engine.calls), [5, 8])


if __name__ == "__main__":
    unittest.main()