"""serve/test_ik2_streaming.py - PLAN-f5-ik2-streaming: an ik2 engine prints each token the moment it is generated
(std::printf("T %d\\n", tok); std::fflush(stdout) - src/ik2/metal/ik2_metal_main.cpp:204-205 and the CUDA serve loop),
and the driver reads its stdout line by line (StrataEngine._pump -> a queue -> generate()'s `for line` loop), so a
streamed request's chunks must arrive spread over the decode, one per engine step - not collected to the end.

A fake engine (serve/fake_ik2_stream_engine.py) prints ik2-shaped lines with a real delay between them; these tests
drive the server's real reader (StrataEngine.generate) and answer pipeline (Service.run) over it and measure when each
piece lands.  If the server buffered the lines, every chunk would arrive at the end; spread-out arrival is the pass.

    python -m unittest serve.test_ik2_streaming

Offline, no GPU: the engine is the fake, the tokenizer serve/test_inkling2_frontend's InkTok, the template its public()
copy of tools/ik2/chat_template.jinja.
"""
from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path

from serve.server import Service, StrataEngine
from serve.test_inkling2_frontend import InkTok, public

ROOT = Path(__file__).resolve().parents[1]
ENGINE = str(ROOT / "serve" / "fake_ik2_stream_engine.py")
DELAY = 0.1          # seconds between the fake engine's lines: the decode's own clock the chunks must track


class ReadPath(unittest.TestCase):
    """The driver does not buffer the engine's token lines: raw tokens come out of StrataEngine.generate as the engine
    writes them, one per engine step, over the whole decode."""

    def setUp(self):
        self.eng = StrataEngine(ENGINE, ["--delay", str(DELAY)])

    def tearDown(self):
        self.eng.close()

    def test_raw_tokens_arrive_spread(self):
        t0 = time.monotonic()
        times = [time.monotonic() - t0
                 for t in self.eng.generate(list(range(30)), 1000, {}, threading.Event()) if t is not None]
        self.assertGreaterEqual(len(times), 20)                       # the fake's whole answer (27 tokens)
        # 27 steps of 0.1 s span ~2.6 s when they stream; a server that collected them to the end would span ~0
        self.assertGreater(times[-1] - times[0], 1.5)


class AnswerChunks(unittest.TestCase):
    """The client's content chunks arrive spread over the answer, not all at its end (thinking on: the default)."""

    def setUp(self):
        self.eng = StrataEngine(ENGINE, ["--delay", str(DELAY)])
        self.tok = InkTok()
        self.svc = Service(self.eng, self.tok, public(), model_name="inkling-2-mini")

    def tearDown(self):
        self.eng.close()

    def _run(self, sampling):
        msgs = [{"role": "user", "content": "Say something."}]
        ids, thinking, max_new = self.svc.prepare(msgs, None, {}, 300)
        self.assertTrue(thinking)                                     # (the default request thinks: no note-hold)
        t0, content, reasoning = time.monotonic(), [], []
        for kind, x in self.svc.run(ids, thinking, None, max_new, sampling, threading.Event()):
            if kind == "event" and x.text:
                (content if x.kind == "content" else reasoning if x.kind == "reasoning" else []).append(
                    time.monotonic() - t0)
        return content, reasoning

    def test_content_chunks_arrive_spread(self):
        content, _ = self._run({})
        self.assertGreaterEqual(len(content), 5)                      # the answer's words go out piece by piece
        # one chunk per 0.1 s step over the answer's text; collected to the end they would share one instant
        self.assertGreater(content[-1] - content[0], 0.5)

    def test_reasoning_chunks_arrive_spread(self):
        _, reasoning = self._run({})
        self.assertGreaterEqual(len(reasoning), 5)
        self.assertGreater(reasoning[-1] - reasoning[0], 0.5)


if __name__ == "__main__":
    unittest.main()