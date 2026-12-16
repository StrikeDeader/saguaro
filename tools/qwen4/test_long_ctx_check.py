#!/usr/bin/env python3
"""tools/qwen4/test_long_ctx_check.py - the gate's long-ctx step's two harness bugs (PLAN-gate-longctx-fixes,
seen in the v1.3.10-rc1 gate: ./ref/mangonel.out, ./ref/mortar.out), on a FAKE SERVER THAT COUNTS TOKENS -
the plan's own test instrument for bug 1:

  1. grow-ctx overshoot: the growth loop's old stop checked only the post-answer prompt against the goal
     minus 816 and then appended a full ~8192-token filler anyway, so the next request went over the
     context (1048782 prompt tokens + 48 to a 1048576 config) and the server rightly refused it.  The
     fix sizes every filler from the server's own usage.prompt_tokens (final_filler_tokens): the final
     turn lands at the goal minus the answer budgets and FINAL_MARGIN, never above.
  2. the needle turn's answer budget (256) runs out on a thinking model (finish=length): the needle turn
     is sent with thinking off (chat_template_kwargs {"enable_thinking": false} - the field
     /v1/chat/completions reads, serve/frontend.py's openai_to_messages); a finish=length on the needle
     turn still FAILS.

The fake server counts tokens its own way (the corpus's ~1.33-tokens-per-word rule plus a message's
framing - a count the harness's filler estimate is checked against, never its own estimate), refuses a
request whose prompt + max_tokens exceeds its context the way the real server does (400, "maximum context
length is N tokens; prompt (P tokens) + max tokens (M) exceeds the context; requests are never truncated"),
and records every request it got, so the tests assert the step's invariant directly: NO request the harness
sends ever exceeds the context - growth turns, the needle turn, and the restore item's continuation of the
needle turn (the restore re-sends the question over the saved history) - and the conversation still grows
to near the context (the fix must not stop growth early).  The needle's recall is answered by the fake
(the planted fact is in the first turn); the finish=length shapes are simulated per test.

CPU only: no engine, no GPU, no nvidia-smi, nothing written outside the process (the server is a thread on
localhost, port 0).

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_long_ctx_check -v
"""
from __future__ import annotations

import argparse
import json
import pathlib
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tools.qwen4 import long_ctx_check as L

CTX = 8192            # the fake server's context for the growth tests (a 1M host's shape, small enough to run)
# A full turn's filler, shrunk from the default 8192.  2048 (not 1024) on purpose: with CTX=8192 and a
# 1024 filler the OLD stop logic happens to stay under the context, so a test at that size would pass
# even with the bug present.  At 2048 the old logic (append a FULL filler whenever the post-answer prompt
# is under the goal minus 816) sends a request over the context - prompt 8550 + 48 > 8192 at turn 5, per
# scratch/find_old_overshoot.py - so these tests are a real regression guard for the v1.3.10-rc1 overshoot.
TURN_TOKENS = 2048
# Logs only ever stats its two files (grow_and_check reads sizes() for the mark); a path that does not
# exist reads as (0, 0) and nothing is written.
LOGS = L.Logs(pathlib.Path("scratch/longctx-check-no-logs-here"))


def count_tokens(text: str) -> int:
    """The fake server's own count: the corpus's ~1.33-tokens-per-word rule (ckpt_reuse_bench.filler's)
    plus a message's framing - deliberately the harness's estimate's rival, not its own estimate."""
    return max(1, len((text or "").split()) * 4 // 3) + 8


def args_for(**over) -> argparse.Namespace:
    a = argparse.Namespace(grow_tokens=48, needle_tokens=256, turn_tokens=TURN_TOKENS, seed=11, timeout=60.0)
    for k, v in over.items():
        setattr(a, k, v)
    return a


class FakeServer:
    """A localhost /v1/chat/completions that counts tokens, refuses an over-context request the way the real
    server does, and records every request it got: (body, prompt_tokens, max_tokens).

    needle_mode: "recall" (the default - the needle question is answered with the planted fact, finish=stop),
    "length" (the needle turn's answer runs to its budget: finish=length, completion_tokens == max_tokens -
    the shape the v1.3.10-rc1 gate hit on a thinking model), "short_length" (finish=length with the tokens
    below the budget - the 1.3.4 bug's shape, a refusal in disguise).
    grow_finish: a growth turn's finish_reason ("stop" the default; "length" with the answer's budget used
    up and empty content - a thinking model whose thinking eats the 48-token cap, the gate hosts' shape:
    the usage says grow_tokens, the history grows by the empty turn's framing only)."""

    def __init__(self, ctx: int = CTX, needle_mode: str = "recall", grow_finish: str = "stop"):
        self.ctx = ctx
        self.needle_mode = needle_mode
        self.grow_finish = grow_finish
        self.requests: list = []
        self.rejections: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                msgs = body.get("messages") or []
                prompt = sum(count_tokens((m.get("content") or "") if isinstance(m.get("content"), str) else "")
                             for m in msgs)
                max_tokens = body.get("max_tokens") or 0
                outer.requests.append((body, prompt, max_tokens))
                if prompt + max_tokens > outer.ctx:
                    outer.rejections.append((prompt, max_tokens))
                    err = {"error": {"type": "invalid_request_error",
                                     "message": (f"maximum context length is {outer.ctx} tokens; prompt "
                                                 f"({prompt} tokens) + max tokens ({max_tokens}) exceeds the "
                                                 f"context; requests are never truncated")}}
                    raw = json.dumps(err).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                needle_asked = bool(msgs) and msgs[-1].get("content") == L.NEEDLE_QUESTION
                if needle_asked and outer.needle_mode == "length":
                    # (the v1.3.10-rc1 gate's shape: the budget ran out - finish=length, the tokens at the budget)
                    answer, finish, ct = "The vault code is", "length", max_tokens
                elif needle_asked and outer.needle_mode == "short_length":
                    # (the 1.3.4 bug's shape: finish=length with the tokens below the budget)
                    answer, finish, ct = "The vault code is", "length", max(1, max_tokens // 2)
                elif needle_asked:
                    answer, finish, ct = f"Vault code {L.NEEDLE}.", "stop", None
                elif outer.grow_finish == "length":
                    answer, finish, ct = "", "length", max_tokens
                else:
                    answer, finish, ct = "DONE", "stop", None
                if ct is None:
                    ct = count_tokens(answer)
                resp = {"id": "chatcmpl-fake", "object": "chat.completion", "model": "qwen4-fake",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                     "finish_reason": finish}],
                        "usage": {"prompt_tokens": prompt, "completion_tokens": ct}}
                raw = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def needle_requests(self) -> list:
        """The recorded needle-turn requests: the ones whose last message is the needle question."""
        return [(b, p, m) for (b, p, m) in self.requests
                if (b.get("messages") or [{}])[-1].get("content") == L.NEEDLE_QUESTION]


class TestGrowCtxSizing(unittest.TestCase):
    """Bug 1 (PLAN-gate-longctx-fixes): the final turn sized from usage.prompt_tokens, never above the
    context - growth turns, the needle turn, and the restore item's continuation alike."""

    def test_growth_never_exceeds_the_context(self):
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, expected, _mark = L.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [], f"the server refused {len(srv.rejections)} request(s)")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX,
                                 f"a request went over the context: prompt {prompt} + max_tokens {max_tokens}")
        # the conversation still GREW to near the context: the fix must not stop growth early.  The sizing
        # reserves the answer budgets + FINAL_MARGIN under the goal, so the needle's request footprint lands
        # just under that; allow one more filler of slack and assert it is still most of the way up.
        needles = srv.needle_requests()
        self.assertEqual(len(needles), 1)
        reserve = L.FINAL_MARGIN + a.grow_tokens + 2 * (a.needle_tokens + L.NEEDLE_QUESTION_TOKENS)
        self.assertGreaterEqual(needles[0][1] + needles[0][2], CTX - reserve - TURN_TOKENS,
                                f"the needle turn's prompt ({needles[0][1]}) stopped far below the context")

    def test_restore_continuation_never_exceeds_the_context(self):
        """The restore item continues each saved conversation with needle_turn over the history that now
        ends with the needle question and its answer - that request must fit the context too."""
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, _expected, _mark = L.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        n_before = len(srv.requests)
        nwhy, _text, nerr, _pt, _ct = L.needle_turn(srv.port, "qwen4-fake", hist, a)
        self.assertIsNone(nerr)
        self.assertIsNone(nwhy)
        self.assertEqual(len(srv.requests), n_before + 1)
        self.assertEqual(srv.rejections, [], f"the restore continuation was refused: {srv.rejections}")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX)

    def test_a_thinking_model_eating_the_growth_budget_never_exceeds(self):
        """The gate hosts' shape: a growth turn's thinking eats its 48-token cap (finish=length, the usage
        says grow_tokens, the content stays empty) - the sizing reads the usage, so it still never exceeds."""
        srv = FakeServer(grow_finish="length")
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, _expected, _mark = L.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [], f"the server refused {len(srv.rejections)} request(s)")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX)

    def test_no_room_for_a_final_filler_still_never_exceeds(self):
        """A goal too small for even one sized final filler: the loop grows no more (the needle turn runs
        on the history it has) - the requests stay under the context and the needle is still recalled."""
        srv = FakeServer(ctx=1024)
        self.addCleanup(srv.stop)
        a = args_for()
        ok, _hist, why, _expected, _mark = L.grow_and_check(srv.port, "qwen4-fake", 1, 1024, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [])
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, 1024)

    def test_final_filler_tokens_is_the_room_left_after_the_answer_budgets(self):
        a = args_for()
        # goal - prompt_n - used - grow_tokens - 2 * (needle_tokens + question) - FINAL_MARGIN
        self.assertEqual(L.final_filler_tokens(10000, 5000, 48, a),
                         10000 - 5000 - 48 - 48 - 2 * (256 + L.NEEDLE_QUESTION_TOKENS) - L.FINAL_MARGIN)
        self.assertLess(L.final_filler_tokens(1000, 900, 10, a), 0)   # (no room: the loop grows no more)


class TestNeedleThinkingOff(unittest.TestCase):
    """Bug 2 (PLAN-gate-longctx-fixes): the needle turn's 256-token budget ran out on a thinking model
    (finish=length - the rc1 gate's mortar pair, Paul pair, the Mac's grow-200k).  The needle turn is sent
    with thinking OFF (chat_template_kwargs {"enable_thinking": false}); a finish=length on it still FAILS."""

    MIN_HIST = [{"role": "system", "content": L.SYSTEM_PROMPT},
                {"role": "user", "content": L.PLANT}]

    def test_the_needle_turn_sends_thinking_off(self):
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, _hist, why, _expected, _mark = L.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        needles = srv.needle_requests()
        self.assertEqual(len(needles), 1)
        body = needles[0][0]
        self.assertEqual(body.get("chat_template_kwargs"), {"enable_thinking": False},
                         "the needle turn must ask for thinking off")
        # the growth turns keep the default (thinking on): only the one-line recall probe closes it
        grows = [b for b, _p, _m in srv.requests
                 if (b.get("messages") or [{}])[-1].get("content") != L.NEEDLE_QUESTION]
        self.assertTrue(grows, "the test should have run growth turns")
        self.assertTrue(all("chat_template_kwargs" not in b for b in grows),
                        "thinking-off is the needle turn's, not the growth turns'")

    def test_the_field_the_needle_turn_sends_is_the_one_the_server_reads(self):
        """Pin the harness<->server contract on the ACTUAL recorded request: serve/frontend.py's
        openai_to_messages (the /v1/chat/completions path) must turn the needle turn's
        chat_template_kwargs {"enable_thinking": false} into the template kwarg {"enable_thinking": False}
        the Qwen4 template renders as a closed think block (serve/test_qwen4_frontend.py)."""
        from serve.frontend import openai_to_messages
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        L.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        body = srv.needle_requests()[0][0]
        _msgs, _tools, kw = openai_to_messages(body)
        self.assertEqual(kw, {"enable_thinking": False})

    def test_a_finish_length_on_the_needle_turn_still_fails(self):
        """The plan's hard requirement: thinking off or not, a finish=length on the needle turn FAILS.
        Two shapes - the budget ran out (the rc1 one: finish=length, the tokens at the budget) and the
        1.3.4 refusal-in-disguise (finish=length below the budget)."""
        a = args_for()
        for mode, want in (("length", "truncated"), ("short_length", "refusal in disguise")):
            with self.subTest(needle_mode=mode):
                srv = FakeServer(needle_mode=mode)
                self.addCleanup(srv.stop)
                nwhy, _text, nerr, _pt, _ct = L.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, a)
                self.assertIsNone(nerr)
                self.assertIsNotNone(nwhy, f"finish=length ({mode}) on the needle turn must FAIL")
                self.assertIn(want, nwhy)

    def test_the_needle_turn_still_recalls_with_thinking_off(self):
        """Thinking off must not cost the recall: the planted fact is still answered (finish=stop)."""
        srv = FakeServer()   # the default "recall" mode answers the needle question with the fact
        self.addCleanup(srv.stop)
        a = args_for()
        nwhy, text, nerr, _pt, _ct = L.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, a)
        self.assertIsNone(nerr)
        self.assertIsNone(nwhy)
        self.assertIn(L.NEEDLE, text)


if __name__ == "__main__":
    unittest.main()