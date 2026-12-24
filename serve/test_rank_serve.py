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
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate                                   # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service               # noqa: E402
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

    def ask(self, req):
        """One request through the server (the test_priority harness): checked, run, and its text collected."""
        self.svc.check_request(req)
        ids, thinking, max_new = self.svc.prepare([{"role": "user", "content": "hi"}], None,
                                                  {"enable_thinking": False}, 8)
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


if __name__ == "__main__":
    unittest.main()