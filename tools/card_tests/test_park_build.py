#!/usr/bin/env python3
"""tools/card_tests/test_park_build.py - park_build's size math, no server and no card (T1).

The bug this guards: park.sh asked for N tokens but its builder cut the filler at N*5 characters, and with the
model's real tokenizer the "150000 token" conversation came to more than the whole 262144-token context - the
server's prepare() answered 400 before its engine read anything.  So what is tested is the SIZE: build() must
land the measured count within ~5% of the asked N, and never over the context cap the server would reject.

The counts come from a stand-in measure() - the arithmetic (count = overhead + chars/3) always runs; a second
suite counts with the repo's own tokenizer (engines/qfn/tools/strata_tokenizer.py, needs its `regex`) over a
byte-vocabulary that carries the ten filler words as USER_DEFINED single tokens, which reproduces the real
word-splitting shape (a word is more than a byte, truncation splits the last one).  When `regex` is not
installed those cases skip and the arithmetic ones still run.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_build  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch"


def arith_measure(msgs, overhead=60, max_model_len=100000):
    """count ~= overhead + filler chars / 3: the ratio the old builder missed (it assumed 5 chars a token)."""
    chars = sum(len(m["content"]) for m in msgs)
    return int(overhead + chars / 3), max_model_len


class Arithmetic(unittest.TestCase):
    def test_filler_length_is_exact(self):
        self.assertEqual(park_build.filler(0), "")
        for n in (5, 61, 62, 63, 1000, 750000):
            self.assertEqual(len(park_build.filler(n)), n)

    def test_solve_length_secant(self):
        # (chars, count) two points: b = (1800-900)/(5000-2500) = 0.36 a char -> 1000 tokens needs ~2778
        self.assertEqual(park_build.solve_length([(5000, 1800), (2500, 900)], 1000), 2778)
        # one point only: scale to the target
        self.assertEqual(park_build.solve_length([(4000, 1000)], 2000), 8000)

    def test_build_lands_within_five_percent(self):
        big = lambda msgs: arith_measure(msgs, max_model_len=400000)
        for n in (1000, 30000, 100000, 150000):
            with self.subTest(n=n):
                msgs, count = park_build.build(n, "conv-A", "What does this reference say?", "", big)
                self.assertLessEqual(abs(count - n), 0.05 * n, f"{count} is not within 5% of {n}")

    def test_build_stays_under_the_context_cap(self):
        # the 150000-on-a-262144-context case missed by: cap = 262144 - 16 - 40; aim over it, expect under it
        cap_tokens = 50000
        mml = cap_tokens + park_build.MAX_TOKENS + park_build.MARGIN
        msgs, count = park_build.build(150000, "conv-A", "q?", "",
                                       lambda msgs: arith_measure(msgs, max_model_len=mml))
        self.assertLessEqual(count, mml - park_build.MAX_TOKENS - park_build.MARGIN)

    def test_build_carries_the_reply_turn(self):
        msgs, _ = park_build.build(500, "s", "q?", "pong", arith_measure)
        self.assertEqual([m["role"] for m in msgs], ["system", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], "pong")

    def test_overhead_over_the_cap_says_so(self):
        mml = park_build.MAX_TOKENS + park_build.MARGIN          # cap 0: not even an empty filler fits
        msgs, count = park_build.build(500, "s", "q?", "",
                                       lambda msgs: arith_measure(msgs, max_model_len=mml))
        self.assertLess(count, 100)                              # the empty-filler body, flagged by build()


class Tokenizer(unittest.TestCase):
    """The same over the repo's tokenizer (engines/qfn/tools/strata_tokenizer.py, the pack tokenizer's reference
    implementation) with two stand-in vocabularies, so the ratios measure() sees differ from the old builder's
    five-characters-a-token in both directions - one token a byte (the pack's BPE splitting a NATO word into
    subwords) and roughly one token a word (a vocabulary that carries the whole words): build() must land
    within ~5% of the asked N either way.  A real vocab.json is not in the repo (it ships in the model pack),
    so these two bracket the real ratio; the counts are the tokenizer's own, not arithmetic."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "engines" / "qfn" / "tools"))
        try:
            import strata_tokenizer as ST
        except ImportError as e:                          # regex missing: the arithmetic suite already covered it
            raise unittest.SkipTest(f"strata_tokenizer unavailable: {e}")
        b2u = ST.bytes_to_unicode()
        words = [" " + w for w in park_build.WORDS]
        cls.bytes = ST.Tokenizer([b2u[b] for b in range(256)], [], [1] * 256)
        cls.words = ST.Tokenizer([b2u[b] for b in range(256)] + words, [], [1] * 256 + [4] * len(words))
        cls.template_overhead = 12                          # the chat template's own tokens, stand-in

    def measure(self, msgs, tok, max_model_len=300000):
        text = "".join(m["content"] for m in msgs)
        return len(tok.encode(text, parse_special=False)) + self.template_overhead, max_model_len

    def test_the_two_vocabularies_split_the_filler_differently(self):
        f = park_build.filler(620)
        n_bytes, n_words = len(self.bytes.encode(f)), len(self.words.encode(f, parse_special=False))
        self.assertEqual(n_bytes, 620)                       # no merges: one token a byte, above the old guess
        self.assertLess(n_words, 620 // 5)                   # whole-word tokens: below it
        self.assertEqual(len(self.words.encode(" bravo", parse_special=False)), 1)

    def test_build_lands_within_five_percent(self):
        for tok in (self.bytes, self.words):
            for n in (1000, 20000, 150000):
                with self.subTest(tokens=len(tok.tokens), n=n):
                    msgs, count = park_build.build(
                        n, "conv-A-150000-1",
                        "What does this reference say about the weather? Answer in one word.",
                        "", lambda msgs: self.measure(msgs, tok))
                    self.assertLessEqual(abs(count - n), 0.05 * n)

    def test_build_never_exceeds_the_context(self):
        mml = 262144                                        # the mortar-batch-13 setting the 150000 case met
        msgs, count = park_build.build(150000, "conv-A-150000-1", "q?", "yes",
                                       lambda msgs: self.measure(msgs, self.bytes, max_model_len=mml))
        self.assertLessEqual(count + park_build.MAX_TOKENS + 8, mml,
                             "prompt + max_tokens + CTX_SLACK must fit prepare()'s room check")


class CountingServer(unittest.TestCase):
    """measure_with_server against a loopback /tokenize - the helper's HTTP half (no engine anywhere)."""

    def test_tokenize_round_trip(self):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                chars = sum(len(m["content"]) for m in body["messages"])
                out = json.dumps({"tokens": [], "count": 60 + chars // 3, "max_model_len": 300000}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            os.environ["PORT"] = str(srv.server_address[1])
            SCRATCH.mkdir(parents=True, exist_ok=True)
            out = SCRATCH / "test_park_build_body.json"
            self.assertEqual(park_build.main(["park_build.py", str(out), "12000", "conv-A", "What now?"]), 0)
            body = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(body["max_tokens"], park_build.MAX_TOKENS)
            count, _ = arith_measure(body["messages"], max_model_len=300000)
            self.assertLessEqual(abs(count - 12000), 0.05 * 12000)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
