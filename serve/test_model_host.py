"""serve/test_model_host.py - the model host end to end on CPU: `saguaro-model-toy` (the host over the toy family,
app/model_host/tests) driven by serve/model_host.py, then the whole server (serve/server.py) in front of it.

MODEL_HOST_TEST_TOY names the binary (ctest sets it: host_e2e_py); without it the tests skip.
Checked: greedy equals the toy's reference (toy_greedy, mirrored below), with drafting too; two requests at once;
a cancel ends its request and the host goes on; a continuation reuses the history; park + restore (resident 1);
the session dir across a restart; the server's chat completions, streaming and not, equal, two at once, and an
early-closed stream.
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import math
import queue
import os
import socket
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")
try:
    import jinja2  # noqa: F401  (the server's templates: the server half skips in a Python without it)
    HAVE_SERVER = True
except ImportError:
    HAVE_SERVER = False
M64 = (1 << 64) - 1


def mix(h: int, tok: int) -> int:
    h ^= (tok + 0x9E3779B97F4A7C15 + ((h << 6) & M64) + (h >> 2)) & M64
    h = (h * 0xff51afd7ed558ccd) & M64
    return h ^ (h >> 33)


def toy_greedy(prompt, n, stop=()):
    h = 0
    for t in prompt:
        h = mix(h, t)
    out = []
    for _ in range(n):
        t = (h >> 17) % 256
        out.append(t)
        if t in stop:
            break
        h = mix(h, t)
    return out


def run(engine, ids, n, sampling=None, cancel=None):
    ev = cancel or threading.Event()
    return [t for t in engine.generate(ids, n, sampling or {}, ev) if t is not None]


class HostArgsTest(unittest.TestCase):
    def test_test_switches(self):
        base = {"exe": "saguaro-model", "pack": "p.gguf"}
        self.assertNotIn("--draft-fixed", model_host.host_args({**base, "draft_fixed": False}))
        args = model_host.host_args({**base, "draft_fixed": True, "pick": "check"})
        self.assertIn("--draft-fixed", args)
        self.assertEqual(args[args.index("--pick") + 1], "check")
        self.assertNotIn("--root-doc", model_host.host_args({**base, "root_doc": False}))
        self.assertIn("--root-doc", model_host.host_args({**base, "root_doc": True}))


@unittest.skipIf(sys.platform == "win32", "a shell script as the host")
class OlderHostTest(unittest.TestCase):
    """--update kept 1.4.0's engine: the server starts it without the flags it does not know."""

    def host(self, usage):
        p = Path(tempfile.mkdtemp()) / "saguaro-model"
        p.write_text(f"#!/bin/sh\necho '{usage}' >&2\nexit 2\n")
        p.chmod(0o755)
        return str(p)

    def test_new_flags_only_to_a_host_that_knows_them(self):
        old = self.host("usage: saguaro-model --pack <gguf> [--turn-token N] [--draft D]")
        new = self.host("usage: saguaro-model --pack <gguf> " + " ".join(f"[{f}]" for f in model_host.NEW_FLAGS))
        rest = ["--serve", "--turn-token", "7"]
        extra = ["--root-token", "7", "--decode-share", "0.5", "--draft-fixed"]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(model_host.known_args([old] + extra + rest), [old] + rest)
        self.assertIn("--root-token, --decode-share, --draft-fixed", said.getvalue())
        self.assertEqual(model_host.known_args([new] + extra + rest), [new] + extra + rest)
        gone = "/nowhere/saguaro-model"
        self.assertEqual(model_host.known_args([gone] + extra), [gone] + extra)

    def test_the_143_flags_come_off_an_older_host(self):
        # gl-pictures-141's --vision-exe and shared-openings-gl-142's --root-doc are newer than 1.4.2's host:
        # a host that does not name them is started without them, --vision-exe's path off with it (a host ends
        # at an argument it does not know - hunt-serve-143)
        old = self.host("usage: saguaro-model --pack <gguf> [--mmproj <gguf>] [--draft-fixed] [--serve]")
        args = model_host.host_args({"exe": old, "pack": "p.gguf", "vision_exe": "/nowhere/vision-glimmer",
                                     "root_doc": True})
        self.assertIn("--vision-exe", args)
        self.assertIn("--root-doc", args)
        with contextlib.redirect_stdout(io.StringIO()):
            kept = model_host.known_args(args)
        self.assertNotIn("--vision-exe", kept)
        self.assertNotIn("/nowhere/vision-glimmer", kept)
        self.assertNotIn("--root-doc", kept)
        self.assertIn("--serve", kept)
        # and a host that knows them keeps both
        new = self.host("usage: saguaro-model --pack <gguf> [--vision-exe <path>] [--root-doc] [--serve]")
        args2 = model_host.host_args({"exe": new, "pack": "p.gguf", "vision_exe": "/nowhere/vision-glimmer",
                                      "root_doc": True})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(model_host.known_args(args2), args2)

    def test_the_real_host_names_every_new_flag(self):
        text = (Path(__file__).resolve().parents[1] / "app" / "model_host" / "host_main.cpp").read_text(encoding="utf-8")
        usage = text[text.index("usage: saguaro-model"):text.index("return 2;")]
        for flag in model_host.NEW_FLAGS:
            self.assertIn(flag, usage)


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostEngineTest(unittest.TestCase):
    def engine(self, turn_token=None, root_token=None, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 3}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), turn_token=turn_token,
                                       root_token=root_token)
        self.addCleanup(e.close)
        return e

    def test_greedy_drafting_two_cancel_continue(self):
        e = self.engine()
        self.assertEqual(e.multi, 2)
        self.assertEqual(e.family, "toy")
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        self.assertEqual(run(e, p1, 40), toy_greedy(p1, 40))
        self.assertEqual(e.last["finish"], "length")
        self.assertGreater(e.last["drafts_accepted"], 0)
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 60)), args=(k, p))
              for k, p in ((0, p1 + [7]), (1, p2))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out[0], toy_greedy(p1 + [7], 60))
        self.assertEqual(out[1], toy_greedy(p2, 60))
        # a cancel: the request ends early, the host goes on
        cancel = threading.Event()
        got = []
        for t in e.generate(p2 + [1], 100000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 5:
                cancel.set()
        self.assertLess(len(got), 100000)
        self.assertEqual(got, toy_greedy(p2 + [1], len(got)))
        # a generator left early: the slot drains, the next request is clean
        g = e.generate(p1, 50, {}, threading.Event())
        next(t for t in g if t is not None)
        g.close()
        # the continuation: the history is reused
        reply = run(e, p1, 12)
        nxt = p1 + reply + [3, 4, 5]
        self.assertEqual(run(e, nxt, 9), toy_greedy(nxt, 9))
        self.assertEqual(e.last["reused"], len(p1) + len(reply) - 1)
        self.assertEqual(e.last["mode"], "continue")
        # a regenerate (the same prompt again): the reply-start checkpoint serves all but its last token
        run(e, nxt, 9, {"temperature": 0.7, "seed": 5})
        self.assertEqual(e.last["reused"], len(nxt) - 1)
        # sampled + seeded: repeats
        s = {"temperature": 0.8, "seed": 42}
        self.assertEqual(run(e, p2, 20, s), run(e, p2, 20, s))

    def test_logprobs_of_every_written_token(self):
        # host-logprobs-142, end to end on the real host: every written token - drafted ones included - comes
        # with its row: its logprob and the alternatives over the toy's known logits at the state after every
        # token before it (the same oracle as the C++ host_loop_test's lp_cases), and an answer that does not
        # ask stays plain
        e = self.engine()
        p = list(range(10, 30))
        got = run(e, p, 12, {"logprobs": True, "top_logprobs": 3})
        self.assertEqual([int(t) for t in got], toy_greedy(p, 12))
        h = 0
        for t in p:
            h = mix(h, t)
        for t in got:
            row = [((h >> (v % 48)) & 7) * 0.125 for v in range(256)]
            row[(h >> 17) % 256] = 10.0
            mx = max(row)
            lse = mx + math.log(sum(math.exp(x - mx) for x in row))
            self.assertIsInstance(t, model_host.LpToken)
            self.assertAlmostEqual(t.lp[0], row[int(t)] - lse, places=5)
            order = sorted(range(256), key=lambda v: (-row[v], v))[:3]
            self.assertEqual([i for i, _ in t.lp[1]], order)
            for (_, v), expect in zip(t.lp[1], order):
                self.assertAlmostEqual(v, row[expect] - lse, places=5)
            h = mix(h, int(t))
        plain = run(e, p, 12)
        self.assertEqual(plain, toy_greedy(p, 12))
        for t in plain:
            self.assertIs(type(t), int)

    def test_park_restore_and_session_dir(self):
        d = tempfile.mkdtemp()
        e = self.engine(parallel=1, resident=1, session_dir=d)
        h = [list(range(1, 20)), list(range(50, 81))]
        for turn in range(3):
            for c in range(2):
                r = run(e, h[c], 8)
                self.assertEqual(r, toy_greedy(h[c], 8))
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [9, 9]
        e.close()
        log = self.log.read_text()
        self.assertRegex(log, r"[1-9]\d* parked, [1-9]\d* restored")
        self.assertTrue(any(Path(d).glob("*.sgcv")))
        # a restart: the conversations come back from the session dir
        e2 = self.engine(parallel=1, resident=1, session_dir=d)
        self.assertEqual(run(e2, h[0], 6), toy_greedy(h[0], 6))
        self.assertEqual(e2.last["reused"], len(h[0]) - 3)


    def test_stop_signal_and_turn_save_keep_conversations(self):
        # F8: a SIGTERM ends the host cleanly (its exit save runs); a turn is saved once idle (--save-delay), so
        # even a kill -9 after it keeps the conversation
        import signal
        for how in ("term", "kill"):
            d = tempfile.mkdtemp()
            e = self.engine(parallel=1, session_dir=d, save_delay=(0 if how == "kill" else 600))
            p1 = list(range(3, 40))
            reply = run(e, p1, 8)
            if how == "term":
                e.proc.send_signal(signal.SIGTERM)
                self.assertEqual(e.proc.wait(timeout=30), 0)
            else:
                end = time.monotonic() + 10
                while not any(Path(d).glob("*.sgcv")) and time.monotonic() < end:
                    time.sleep(0.05)
                e.proc.kill()
                e.proc.wait(timeout=30)
            self.assertTrue(any(Path(d).glob("*.sgcv")), how)
            e2 = self.engine(parallel=1, session_dir=d)
            nxt = p1 + reply + [5, 6]
            self.assertEqual(run(e2, nxt, 4), toy_greedy(nxt, 4))
            self.assertEqual(e2.last["reused"], len(p1) + len(reply) - 1, how)

    def test_exit_save_says_its_time(self):
        d = tempfile.mkdtemp()
        e = self.engine(parallel=1, session_dir=d, session_keep_free_gb=0)
        self.assertIn("--session-keep-free-gb", e.args)
        run(e, list(range(3, 40)), 8)
        e.QUIT_S = 5.0
        e.close()
        self.assertGreaterEqual(e.exit_save[1], 10)
        self.assertEqual(e.proc.returncode, 0)
        self.assertTrue(any(Path(d).glob("*.sgcv")))

    def test_a_long_exit_save_is_waited_for(self):
        # the host's word (exit_save_s) stretches the quit's grace; without it the grace alone ends the wait
        import subprocess
        import sys
        for said, ends in ((None, False), (10.0, True)):
            e = model_host.ModelHostEngine.__new__(model_host.ModelHostEngine)
            e.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
            self.addCleanup(e.proc.wait)
            e.exit_save = said and (time.monotonic(), said)
            if ends:
                e._wait_exit(0.2)
                self.assertEqual(e.proc.returncode, 0)
            else:
                self.assertRaises(subprocess.TimeoutExpired, e._wait_exit, 0.2)

    def test_a_memory_end_is_said_in_the_answer(self):
        inner = model_host.ModelHostEngine._on_message

        def as_memory(eng, name, f):
            return inner(eng, name, dict(f, finish="memory") if name == "bdone" else f)
        with mock.patch.object(model_host.ModelHostEngine, "_on_message", as_memory):
            e = self.engine(parallel=1)
        p1 = list(range(3, 40))
        self.assertEqual(run(e, p1, 8), toy_greedy(p1, 8))
        self.assertEqual(e.last["finish"], "memory")
        self.assertIn("no memory", e.last["memory_end"])

    def test_placement_timeout_stops_cleanly(self):
        # F14: a placement that times out ends the host by quit (its exit save runs, exit 0), never SIGKILL first
        class Died(RuntimeError):
            pass
        d = tempfile.mkdtemp()
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 1, "session_dir": d}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), died=Died)
        self.addCleanup(e.close)
        p1 = list(range(3, 40))
        run(e, p1, 8)
        class Late(queue.Queue):             # (the bplace never in time, however busy the PC: a tiny PLACE_S lost that race)
            def get(self, *a, **kw):
                raise queue.Empty
        e._placed = Late()
        e.PLACE_S = 0.1
        with self.assertRaises(Died):
            run(e, p1 + [1, 2], 4)
        self.assertEqual(e.proc.returncode, 0)
        self.assertTrue(any(Path(d).glob("*.sgcv")))

    def test_slow_consumer_keeps_its_own_tokens(self):
        # F1: the host frees a handle at its bdone; a consumer that has not read its tail yet must not share a queue
        # with the next request placed there (QE's per-placement queue)
        e = self.engine()
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        g = e.generate(p1, 6, {}, threading.Event())
        first = next(t for t in g if t is not None)
        time.sleep(0.5)                      # the host ends p1 and frees its handle; its tail waits unread
        out2 = run(e, p2, 30)
        rest = [t for t in g if t is not None]
        self.assertEqual([first] + rest, toy_greedy(p1, 6))
        self.assertEqual(out2, toy_greedy(p2, 30))

    def test_slow_consumer_across_a_handle_wrap(self):
        # F1 / F2 with the handles coming round: a consumer holds its reply while 300 other requests pass (all 256
        # handles placed again) - its tail and bdone stay its own, and nobody else reads them
        e = self.engine(draft=0)
        p1 = list(range(10, 40))
        g = e.generate(p1, 6, {}, threading.Event())
        first = next(t for t in g if t is not None)
        time.sleep(0.3)
        bad = 0
        for i in range(300):
            p = [(i + j) % 200 for j in range(5)]
            bad += run(e, p, 3) != toy_greedy(p, 3)
        rest = [t for t in g if t is not None]
        self.assertEqual(bad, 0)
        self.assertEqual([first] + rest, toy_greedy(p1, 6))

    def test_turn_token_rerendered_turn(self):
        # F5 with a turn token: the previous turn re-rendered without the generation prompt's <think> reuses the
        # history up to its last turn start; a regenerate reuses up to the prompt's last turn start
        e = self.engine(parallel=1, turn_token=248)
        u = [248, 1] + list(range(10, 60)) + [249, 10]
        p1 = u + [248, 2, 3, 4]                              # the assistant header + <think>
        r = run(e, p1, 8)
        p2 = u + [248, 2] + r + [249, 10] + [248, 1, 7, 7, 249, 10] + [248, 2, 3, 4]
        self.assertEqual(run(e, p2, 6), toy_greedy(p2, 6))
        self.assertEqual(e.last["reused"], len(u))
        self.assertEqual(run(e, p2, 6), toy_greedy(p2, 6))
        self.assertEqual(e.last["reused"], len(p2) - 4)

    def test_new_chat_takes_the_shared_opening(self):
        # two chats with one system prompt: the second reads only its own part; root_token alone finds the opening
        for kw in ({"turn_token": 248}, {"root_token": 248}):
            with self.subTest(**kw):
                e = self.engine(prompt_cache_root=32, **kw)
                sys_ = [248, 1] + [(i * 7) % 200 for i in range(60)] + [249, 10]
                a, b = (sys_ + [248, 2] + [(i * k) % 200 for i in range(20)] + [249, 10, 248, 3] for k in (3, 5))
                self.assertEqual(run(e, a, 8), toy_greedy(a, 8))
                self.assertEqual(e.last["reused"], 0)
                self.assertEqual(run(e, b, 8), toy_greedy(b, 8))
                self.assertEqual(e.last["reused"], len(sys_))

    def test_figures_of_an_answer_left_at_its_stop_token(self):
        # the server closes the generator at the stop token, before the bdone: its figures are the request's all
        # the same (they were lost: every answer that ended by itself reported 0 cached tokens)
        e = self.engine()
        p = list(range(10, 60))
        r = run(e, p, 6)
        p2 = p + r + [1, 2]
        before = e.last
        g = e.generate(p2, 40, {}, threading.Event())
        got = [t for t, _ in zip((t for t in g if t is not None), range(3))]
        self.assertIs(e.last, before)
        g.close()
        self.assertIsNot(e.last, before)
        self.assertEqual((e.last["prompt_tokens"], e.last["reused"]), (len(p2), len(p) + len(r) - 1))
        self.assertEqual(got, toy_greedy(p2, 3))

    def test_a_cut_answer_hands_over_its_tail(self):
        # QFN's collect_tail / take_spill: what the host wrote past the consumer's last token, so the next pass goes
        # on from the kept state
        e = self.engine()
        p = list(range(10, 60))
        g = e.generate(p, 40, {}, threading.Event())
        got = [next(t for t in g if t is not None)]
        e.collect_tail()
        g.close()
        spill = e.take_spill()
        self.assertIsNone(e.take_spill())
        got += spill
        self.assertEqual(got, toy_greedy(p, len(got)))
        p2 = p + got + [1, 2]
        self.assertEqual(run(e, p2, 4), toy_greedy(p2, 4))
        self.assertGreaterEqual(e.last["reused"], len(p) + len(got) - 1)

    def test_a_read_reports_its_progress(self):
        e = self.engine(chunk=8)
        seen, p = [], [(i * 3) % 200 for i in range(50)]
        e._tls.on_read = lambda n, rate=None, exact=False, prov=False, ms=None: seen.append((n, exact))
        run(e, p, 4)
        self.assertTrue(e._tls.own_pp and e._tls.own_pp[0][1] == len(p), e._tls.own_pp)
        self.assertEqual(seen[-1], (len(p), True))
        steps = [n for n, exact in seen if not exact]
        self.assertGreater(len(steps), 2)
        self.assertEqual(steps, sorted(steps))

    def test_late_stop_spares_the_next_request(self):
        # F2: a request that leaves after its bdone is out (before reading it) sends no bstop the host would apply
        # to the next request on that handle
        e = self.engine(pack="toy-slow")
        p1, p2 = list(range(10, 40)), list(range(100, 117))
        g = e.generate(p1, 4, {}, threading.Event())
        next(t for t in g if t is not None)
        time.sleep(0.5)                      # p1 is done on the host; its consumer has not read the bdone
        res = {}

        def second():
            res["out"] = run(e, p2, 150)
            res["finish"] = e.last["finish"]
        th = threading.Thread(target=second)
        th.start()
        time.sleep(0.15)                     # p2 placed and decoding
        g.close()                            # p1 leaves early
        th.join(60)
        self.assertEqual(res.get("finish"), "length")
        self.assertEqual(res.get("out"), toy_greedy(p2, 150))

    def test_refusals_carry_their_kind(self):
        # F7 / F11: the host's context refusal is the server's ContextOverflow kind; a banned token does not come
        class Died(RuntimeError):
            pass

        class Overflow(ValueError):
            pass
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 1}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), died=Died, overflow=Overflow)
        self.addCleanup(e.close)
        with self.assertRaises(Overflow) as cm:
            run(e, [5] * (e.max_context + 4), 4)
        self.assertIn(f"maximum context length is {e.max_context}", str(cm.exception))
        want = toy_greedy([5, 6], 4)
        self.assertEqual(run(e, [5, 6], 4), want)
        self.assertNotEqual(run(e, [5, 6], 4, {"logit_bias": {want[0]: -100.0}})[0], want[0])   # (a ban holds)
        self.assertTrue(e.alive())
        e.proc.kill()
        e.proc.wait()
        with self.assertRaises(Died):
            run(e, [5, 6], 4)
        self.assertFalse(e.alive())
        e.restart()                          # the Service's restart of a dead host
        self.assertEqual(run(e, [5, 6], 4), toy_greedy([5, 6], 4))


# The model host's stand-in (host-logprobs-142): a script speaking wire-3 that answers one bgen with four
# tokens.  MODE says what its blps do - "ok": each asked token its row, as a correct host writes them;
# "missing": none at all; "wrong": another token's - the pairing every asked token's logprob rides on, broken
# on purpose.  A blp goes only to a request that asked (the bgen's sampling carrying logprobs), as the host's.
FAKE_HOST = r'''#!@PY@
import struct
import sys

sys.path.insert(0, "@ROOT@")
from serve import wire
from serve.wire import handshake

MODE = "@MODE@"


def read_frame():
    head = sys.stdin.buffer.read(4)
    if len(head) < 4:
        raise EOFError
    (n,) = struct.unpack("<I", head)
    data = sys.stdin.buffer.read(n)
    if len(data) < n:
        raise EOFError
    return head + data                        # (the whole frame, as decode_frame takes it)


out = sys.stdout.buffer
out.write(handshake.engine_hello("toy", "0", "fake"))
out.flush()
read_frame()                                    # (the hello_ack)
out.write(wire.encode("info", {"entries": {"family": "toy", "multi": 1, "logprobs": 20}}))
out.write(wire.encode("ready", {"max_context": 8192, "stop": True}))
out.flush()
while True:
    try:
        name, f = wire.decode_frame(read_frame())
    except EOFError:
        break
    if name == "quit":
        break
    if name != "bgen":
        continue
    asked = "logprobs" in (f.get("sampling") or {})
    out.write(wire.encode("bplace", {"slot": 0, "mode": "new", "tier": "none"}))
    for i in range(4):
        tok = 100 + i
        if asked and MODE == "ok":
            out.write(wire.encode("blp", {"slot": 0, "lp": "%d -0.25 %d:-0.25 7:-1.5" % (tok, tok)}))
        elif asked and MODE == "wrong":
            out.write(wire.encode("blp", {"slot": 0, "lp": "%d -0.25" % (900 + i)}))
        out.write(wire.encode("batch_token", {"req": 0, "tokens": [tok], "flags": 0}))
    out.write(wire.encode("bdone", {"slot": 0, "produced": 4, "finish": "length", "ms": 1.0}))
    out.flush()
'''


class FakeHostTest(unittest.TestCase):
    """The blp pairing at the driver (host-logprobs-142 step 3): an asked token comes with its row, an unasked
    answer stays plain, and a host that writes a token without its row - or another token's - is refused with a
    clear sentence, never answered with a missing entry."""

    def engine(self, mode):
        d = Path(tempfile.mkdtemp())
        script = d / "fake_host"
        script.write_text(FAKE_HOST.replace("@PY@", sys.executable).replace("@ROOT@", str(ROOT)).replace("@MODE@", mode))
        script.chmod(0o755)
        cfg = {"engine": "model-host", "exe": str(script), "pack": "toy", "family": "toy"}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        self.addCleanup(e.close)
        return e

    def test_an_asked_token_comes_with_its_row(self):
        e = self.engine("ok")
        got = run(e, [5, 6], 4, {"logprobs": True, "top_logprobs": 2})
        self.assertEqual([int(t) for t in got], [100, 101, 102, 103])
        for t in got:
            self.assertIsInstance(t, model_host.LpToken)
            self.assertEqual(t.lp, (-0.25, [(int(t), -0.25), (7, -1.5)]))

    def test_an_unasked_answer_stays_plain(self):
        e = self.engine("ok")
        got = run(e, [5, 6], 4)
        self.assertEqual(got, [100, 101, 102, 103])
        for t in got:
            self.assertIs(type(t), int)

    def test_a_token_without_its_row_is_refused(self):
        e = self.engine("missing")
        with self.assertRaises(ValueError) as cm:
            run(e, [5, 6], 4, {"logprobs": True})
        self.assertIn("did not write the logprobs", str(cm.exception))
        self.assertTrue(e.alive())               # (the refusal is this request's: the host goes on)

    def test_another_token_s_row_is_refused(self):
        e = self.engine("wrong")
        with self.assertRaises(ValueError) as cm:
            run(e, [5, 6], 4, {"logprobs": True})
        self.assertIn("did not write the logprobs", str(cm.exception))
        self.assertTrue(e.alive())


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class HostPicturesTest(unittest.TestCase):
    """host-pictures-141 step 1, the driver's half: a picture request is the wire's bgeni - bgen's form
    with the IMG1 blob's path - and the host's picture step answers it like any request's.  The toy family
    with "pic" in its pack name carries the synthetic tower (app/model_host/tests/toy_family.hpp): the
    rows the tower answers change no token the toy mixes, so the greedy answer is toy_greedy() over the
    whole prompt - which is what makes the driver's half checkable on CPU."""

    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy-pic", "mmproj": "toy-mmproj", "family": "toy",
               "parallel": 2, "draft": 0}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    @staticmethod
    def write_img1(path, pics):
        """An IMG1 blob (serve/img1.py's layout): pics is [(start, w, h, rgb), ...]."""
        import struct
        with open(path, "wb") as f:
            f.write(struct.pack("<4si", b"IMG1", len(pics)))
            for start, w, h, rgb in pics:
                f.write(struct.pack("<qii", start, w, h))
                f.write(rgb)

    def test_picture_request_and_text_right_behind_it(self):
        e = self.engine()
        self.assertTrue(e.images, "the host did not announce its pictures (caps images)")
        d = Path(tempfile.mkdtemp())
        blob = d / "pic.img1"
        self.write_img1(blob, [(10, 2, 2, bytes([77]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))   # the picture's span at 10..13
        out = [t for t in e.generate(prompt, 6, {}, threading.Event(), embeddings=str(blob))
               if t is not None]
        self.assertEqual(out, toy_greedy(prompt, 6))
        self.assertEqual(e.last["finish"], "length")
        # a text request right behind it: it answers, the picture's rows changed nothing of it
        p2 = list(range(60, 80))
        self.assertEqual(run(e, p2, 5), toy_greedy(p2, 5))
        # the same picture again: the same answer (the tower is deterministic)
        out2 = [t for t in e.generate(prompt, 6, {}, threading.Event(), embeddings=str(blob))
                if t is not None]
        self.assertEqual(out2, out)
        # and a text request still answers after both
        self.assertEqual(run(e, p2, 5), toy_greedy(p2, 5))

    def test_two_picture_requests_at_once(self):
        e = self.engine()
        d = Path(tempfile.mkdtemp())
        b1, b2 = d / "a.img1", d / "b.img1"
        self.write_img1(b1, [(10, 2, 2, bytes([11]) * 12)])
        self.write_img1(b2, [(10, 2, 2, bytes([22]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))
        outs = {}

        def go(name, blob):
            outs[name] = [t for t in e.generate(prompt, 5, {}, threading.Event(), embeddings=str(blob))
                          if t is not None]

        th = [threading.Thread(target=go, args=(n, b)) for n, b in (("a", b1), ("b", b2))]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(outs["a"], toy_greedy(prompt, 5))
        self.assertEqual(outs["b"], toy_greedy(prompt, 5))

    def test_a_picture_without_a_tower_is_refused(self):
        e = self.engine(pack="toy")
        self.assertFalse(e.images, "a family without a tower announced pictures")
        d = Path(tempfile.mkdtemp())
        blob = d / "pic.img1"
        self.write_img1(blob, [(2, 2, 2, bytes([9]) * 12)])
        with self.assertRaises(ValueError) as cm:
            [t for t in e.generate(list(range(3, 11)), 4, {}, threading.Event(), embeddings=str(blob))
             if t is not None]
        self.assertIn("serves no pictures", str(cm.exception))
        # the host goes on: a text request answers after the refusal
        self.assertEqual(run(e, list(range(3, 11)), 4), toy_greedy(list(range(3, 11)), 4))

    def test_the_picture_keys_decide_the_continuation(self):
        # (host-pictures-141 step 4) the request's picture keys ride as the sampling's strata_img_keys
        # (the driver sends them as the host's img_keys) and are the conversation's identity: the same
        # history with the same keys continues (the host reuses the state), and with another keys it is
        # another chat (the host reads the whole prompt anew) - either way the answer is the toy's greedy
        # one over the whole prompt (its rows change no token it mixes)
        e = self.engine()
        d = Path(tempfile.mkdtemp())
        blob = d / "pic.img1"
        self.write_img1(blob, [(10, 2, 2, bytes([77]) * 12)])
        prompt = list(range(10, 20)) + [250] * 4 + list(range(30, 35))   # the picture's span at 10..13
        first = [t for t in e.generate(prompt, 6, {"strata_img_keys": ["a" * 16]},
                                       threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(first, toy_greedy(prompt, 6))
        # the same history, the same keys: the host continues the conversation - it reuses the state
        cont = prompt + first + list(range(40, 45))
        out = [t for t in e.generate(cont, 6, {"strata_img_keys": ["a" * 16]},
                                     threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(out, toy_greedy(cont, 6))
        self.assertGreater(e.last["reused"], 0)
        # the same history, another keys: another chat - the host reads anew, no reuse
        out2 = [t for t in e.generate(cont, 6, {"strata_img_keys": ["b" * 16]},
                                      threading.Event(), embeddings=str(blob)) if t is not None]
        self.assertEqual(out2, toy_greedy(cont, 6))
        self.assertEqual(e.last["reused"], 0)

    def test_a_tower_the_config_does_not_name_is_not_announced(self):
        self.assertFalse(self.engine(mmproj="").images)

    def test_the_towers_loan_is_booked_in_the_plan(self):
        # (host-pictures-141 step 3: the loan is booked in the plan - D-031.  The toy family's "pic" spec
        # declares its tower (1 MiB at its maximum input, app/model_host/tests/toy_family.cpp), and the
        # host's --plan carries it in the pools; a pack without the tower books none)
        def plan(pack, *more):
            out = subprocess.run([TOY, "--pack", pack, "--family", "toy", "--plan", *more],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            return json.loads(out.stdout)

        mm = ("--mmproj", "toy-mmproj")
        self.assertEqual(plan("toy-pic-card", *mm)["pools"]["vision_loan_bytes"], 1 << 20)
        self.assertEqual(plan("toy-pic", *mm)["pools"]["vision_loan_bytes"], 0)      # the tower runs on the CPU
        self.assertEqual(plan("toy-pic-card")["pools"]["vision_loan_bytes"], 0)      # the config names no mmproj
        self.assertEqual(plan("toy")["pools"]["vision_loan_bytes"], 0)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@unittest.skipUnless(TOY and Path(TOY).exists() and HAVE_SERVER,
                     "MODEL_HOST_TEST_TOY names no built saguaro-model-toy, or this Python has no jinja2")
class HostServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 2,
               "tokenizer": "bytes", "model_name": "toy-64", "max_context": 8192,
               "log": str(cls.dir / "engine.log")}
        (cls.dir / "cfg.json").write_text(json.dumps(cfg))
        cls.port = free_port()
        env = dict(os.environ, SAGUARO_SERVER_LOG="0")
        cls.log_f = open(cls.dir / "server.log", "wb")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(cls.dir / "cfg.json"),
                                     "--port", str(cls.port)], stdout=cls.log_f,
                                    stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        end = time.time() + 60
        while time.time() < end:
            try:
                c = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=2)
                c.request("GET", "/health")
                body = json.loads(c.getresponse().read() or b"{}")
                if body.get("status") == "ok":
                    return
                if body.get("status") == "failed":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        cls.tearDownClass()
        raise RuntimeError("the server did not come up: " + (cls.dir / "server.log").read_text()[-3000:])

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        cls.log_f.close()

    def test_pack_without_tokenizer_refused(self):
        # F16: a host config that does not say "tokenizer": "bytes" needs the pack's tokenizer (vocab.json) - never
        # a silent fall back to bytes
        d = Path(tempfile.mkdtemp())
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "model_name": "toy-64",
               "tokenizer": str(d / "no-tokenizer"), "log": str(d / "engine.log")}
        (d / "cfg.json").write_text(json.dumps(cfg))
        p = subprocess.run([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                            "--port", str(free_port())], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, SAGUARO_SERVER_LOG="0"), cwd=str(ROOT))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("tokenizer is missing", p.stderr + p.stdout)

    def chat(self, text, stream=False, n=24, early=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        body = {"model": "toy-64", "messages": [{"role": "user", "content": text}], "max_tokens": n,
                "temperature": 0, "stream": stream}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        if not stream:
            m = json.loads(r.read())["choices"][0]["message"]   # (the default template opens a thinking block:
            return (m.get("reasoning_content") or "") + (m.get("content") or "")   #  the toy writes into it)
        out = ""
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            for ch in d.get("choices") or ():
                dl = ch.get("delta") or {}
                out += (dl.get("reasoning_content") or "") + (dl.get("content") or "")
            if early and len(out) >= 3:
                c.close()
                return out
        return out

    def test_cached_tokens_of_an_answer_ended_by_a_stop(self):
        def ask(**kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": [{"role": "user", "content": "the cached figure"}], "max_tokens": 24,
                 "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = json.loads(c.getresponse().read())
            m = r["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or ""), r["usage"]
        text, _ = ask()
        out, usage = ask(stop=[text[4:7]])
        self.assertLess(len(out), len(text))
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_a_streamed_two_turn_chat_with_tools_reports_its_reused_tokens(self):
        # the drain-path book (serve/model_host.py, 37f9e9e0bd): the server leaves at the stop token before the
        # bdone, so an answer that ends by itself is still booked from the bdone the drain reads - without that book
        # every streamed two-turn chat with tools reported 0 cached tokens for the turn that ended at a stop.
        def ask(messages, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": messages, "max_tokens": 24, "temperature": 0, "stream": True,
                 "tools": [{"type": "function", "function": {"name": "t", "description": "",
                                                            "parameters": {"type": "object", "properties": {}}}}],
                 "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            text, finish, usage = "", None, None
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                for ch in d.get("choices") or ():
                    dl = ch.get("delta") or {}
                    text += (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if d.get("usage"):
                    usage = d["usage"]
            return text, finish, usage
        first, _, _ = ask([{"role": "user", "content": "the cached figure"}])
        second = [{"role": "user", "content": "the cached figure"},
                  {"role": "assistant", "content": first},
                  {"role": "user", "content": "and again"}]
        probe, _, _ = ask(second)                       # the same turn, left to run to its max_tokens
        out, finish, usage = ask(second, stop=[probe[4:7]])   # the turn ended at a stop, as the drain path sees it
        self.assertLess(len(out), len(probe))
        self.assertEqual(finish, "stop")
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_a_non_streamed_two_turn_chat_with_tools_reports_its_reused_tokens(self):
        # the non-streamed twin of the streamed one above (opencode's shape: tools in the request, the answer
        # collected whole): the same drain-path book (serve/model_host.py, 37f9e9e0bd) - without it the turn
        # that ended at a stop reported the previous request's figures, 0 cached tokens.
        def ask(messages, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "toy-64", "messages": messages, "max_tokens": 24, "temperature": 0,
                 "tools": [{"type": "function", "function": {"name": "t", "description": "",
                                                            "parameters": {"type": "object", "properties": {}}}}],
                 "chat_template_kwargs": {"enable_thinking": False}, **kw}),
                {"Content-Type": "application/json"})
            r = json.loads(c.getresponse().read())
            m = r["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or ""), r["choices"][0]["finish_reason"], r["usage"]
        first, _, _ = ask([{"role": "user", "content": "the cached figure"}])
        second = [{"role": "user", "content": "the cached figure"},
                  {"role": "assistant", "content": first},
                  {"role": "user", "content": "and again"}]
        probe, _, _ = ask(second)                       # the same turn, left to run to its max_tokens
        out, finish, usage = ask(second, stop=[probe[4:7]])   # the turn ended at a stop, as the drain path sees it
        self.assertLess(len(out), len(probe))
        self.assertEqual(finish, "stop")
        self.assertGreater((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, 0, usage)

    def test_chat(self):
        a = self.chat("hello there")
        self.assertTrue(a)
        self.assertEqual(self.chat("hello there", stream=True), a)
        out = {}
        th = [threading.Thread(target=lambda k: out.__setitem__(k, self.chat(k)), args=(k,))
              for k in ("first chat", "second chat")]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
        self.assertEqual(out["first chat"], self.chat("first chat"))
        self.assertEqual(out["second chat"], self.chat("second chat"))
        self.chat("a long one", stream=True, n=700, early=True)
        self.assertEqual(self.chat("hello there"), a)

    def test_logprobs_over_a_real_host(self):
        # host-logprobs-142 end to end at the server: the toy host's blp frames become the answer's entries -
        # streamed and whole alike - and a chat that does not ask carries none (the server's own plumbing is
        # serve/test_logprobs.py's, over its fake engine)
        def ask(stream, **kw):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            body = {"model": "toy-64", "messages": [{"role": "user", "content": "hello there"}],
                    "max_tokens": 8, "temperature": 0, "stream": stream,
                    "chat_template_kwargs": {"enable_thinking": False}}
            body.update(kw)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            if not stream:
                resp = json.loads(r.read())
                ch = resp["choices"][0]
                return ch.get("logprobs"), ch.get("finish_reason"), (resp.get("usage") or {}).get("completion_tokens")
            entries = []
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                for c2 in json.loads(line[5:]).get("choices") or ():
                    lp = c2.get("logprobs") or {}
                    entries += lp.get("content") or []
            return entries, None, None

        def check(entries, top):
            self.assertTrue(entries)
            for e in entries:
                self.assertIsInstance(e["logprob"], float)
                self.assertLessEqual(e["logprob"], 0.0)
                self.assertEqual(len(e["top_logprobs"]), top)
                # (greedy: the written token is the row's most likely, its logprob the row's; the list descends)
                self.assertEqual(e["top_logprobs"][0]["token"], e["token"])
                self.assertEqual(e["top_logprobs"][0]["logprob"], e["logprob"])
                self.assertEqual([t["logprob"] for t in e["top_logprobs"]],
                                 sorted((t["logprob"] for t in e["top_logprobs"]), reverse=True))

        whole, _, _ = ask(False, logprobs=True, top_logprobs=3)
        self.assertIsNotNone(whole)
        all_entries = whole["content"] + (whole.get("reasoning_content") or [])
        check(all_entries, 3)
        stream, _, _ = ask(True, logprobs=True, top_logprobs=3)
        check(stream, 3)
        self.assertEqual([e["token"] for e in stream], [e["token"] for e in all_entries])
        zero, _, _ = ask(False, logprobs=True)
        self.assertTrue(all(e["top_logprobs"] == [] for e in zero["content"] + (zero.get("reasoning_content") or [])))
        plain, _, _ = ask(False)
        self.assertIsNone(plain)


# ---- NemoChonk TINY on a card (skips unless MODEL_HOST_TEST_BIN, MODEL_HOST_TEST_NC_PACK and MODEL_HOST_TEST_NC_RUN
# name the built saguaro-model, the tiny pack and nemochonk_model_run; the caller pins the card with
# CUDA_VISIBLE_DEVICES): the host's greedy equals nemochonk_model_run's on the same tokens.
HOST = os.environ.get("MODEL_HOST_TEST_BIN")
NC_PACK = os.environ.get("MODEL_HOST_TEST_NC_PACK")
NC_RUN = os.environ.get("MODEL_HOST_TEST_NC_RUN")


def nc_reference(prompt, n, draft=0):
    """nemochonk_model_run's greedy continuation (one read, then n decode tokens)."""
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", NC_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(HOST and NC_PACK and NC_RUN, "no card run asked (MODEL_HOST_TEST_BIN / _NC_PACK / _NC_RUN)")
class HostNemoChonkTest(unittest.TestCase):
    def engine(self, **kw):
        cfg = {"engine": "model-host", "exe": HOST, "pack": NC_PACK, "devices": [0], "parallel": 2, "draft": 0}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log))
        self.addCleanup(e.close)
        return e

    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def test_greedy_two_draft_cancel(self):
        ref1, ref2 = nc_reference(self.P1, 40), nc_reference(self.P2, 40)
        e = self.engine()
        self.assertEqual(e.family, "nemochonk")
        self.assertEqual(run(e, self.P1, 40), ref1, "solo greedy vs nemochonk_model_run")
        out = {}
        th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 40)), args=(k, p))
              for k, p in ((1, self.P1), (2, self.P2))]
        for t in th:
            t.start()
        for t in th:
            t.join(120)
        self.assertEqual(out[1], ref1, "row 1 of two at once")
        self.assertEqual(out[2], ref2, "row 2 of two at once")
        cancel = threading.Event()
        got = []
        for t in e.generate(self.P2, 3000, {}, cancel):
            if t is not None:
                got.append(t)
            if len(got) == 6:
                cancel.set()
        self.assertEqual(e.last["finish"], "cancel")
        self.assertEqual(got[:6], ref2[:6])
        self.assertEqual(run(e, self.P1, 40), ref1, "after the cancel")
        e.close()
        d = self.engine(draft=3)
        self.assertEqual(run(d, self.P1, 40), nc_reference(self.P1, 40, draft=3), "drafting vs --draft 3")
        self.assertGreater(d.last["drafts_accepted"] or 0, 0)

    def test_continue_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        e = self.engine(parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 12)
                self.assertEqual(r, nc_reference(h[c], 12), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(parallel=1, resident=1, session_dir=sdir)
        r = run(e2, h[0], 12)
        self.assertEqual(r, nc_reference(h[0], 12), "after a restart, from the session dir")
        self.assertEqual(e2.last["reused"], len(h[0]) - 4)


# ---- NemoChonk TINY on gpu::fake's cards (CPU build; ctest's host_fake_cards_py sets MODEL_HOST_TEST_FAKE = the built
# saguaro-model-fake, MODEL_HOST_TEST_FAKE_PACK = the tiny pack, MODEL_HOST_TEST_NC_RUN = nemochonk_model_run): the
# layer split over two and four fake cards through the host and its driver - greedy equals one card's and
# nemochonk_model_run's, two at once, drafting, park / restore, the session dir; a card too small refuses by name.
FAKE = os.environ.get("MODEL_HOST_TEST_FAKE")
FAKE_PACK = os.environ.get("MODEL_HOST_TEST_FAKE_PACK")


def fake_reference(prompt, n, draft=0):
    with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as f:
        f.write(" ".join(str(t) for t in prompt))
    args = [NC_RUN, "--pack", FAKE_PACK, "--tokens", f.name, "--decode", str(n)]
    if draft:
        args += ["--draft", str(draft)]
    out = subprocess.run(args, capture_output=True, text=True, timeout=300)
    os.unlink(f.name)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    line = next(x for x in out.stdout.splitlines() if x.startswith("tokens:"))
    return [int(t) for t in line.split()[1:]]


@unittest.skipUnless(FAKE and FAKE_PACK and NC_RUN and Path(FAKE).exists(),
                     f"saguaro-model-fake is not built: {FAKE}" if FAKE and not Path(FAKE).exists() else
                     "no fake-card run asked (MODEL_HOST_TEST_FAKE / _FAKE_PACK / _NC_RUN)")
class HostFakeCardsTest(unittest.TestCase):
    P1 = [(i * 37 + 11) % 240 for i in range(48)]
    P2 = [(i * 53 + 5) % 240 for i in range(29)]

    def engine(self, cards=2, mib=1024, **kw):
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": list(range(cards)),
               "numa": [d // 2 for d in range(cards)], "p2p": [[0, 1], [2, 3]], "parallel": 2, "draft": 0,
               "max_context": 4096}
        cfg.update(kw)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS=str(max(cards, 1)), MODEL_HOST_TEST_FAKE_MIB=str(mib))
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(e.close)
        return e

    def test_split_greedy_two_draft(self):
        ref1, ref2 = fake_reference(self.P1, 32), fake_reference(self.P2, 32)
        one = self.engine(cards=1)
        self.assertEqual(run(one, self.P1, 32), ref1, "one fake card vs nemochonk_model_run")
        one.close()
        for cards in (2, 4):
            e = self.engine(cards=cards)
            log = self.log.read_text()
            self.assertIn("layer-split", log)
            for c in range(cards):
                self.assertIn(f"card {c} (node {c // 2})", log)
            self.assertEqual(run(e, self.P1, 32), ref1, f"{cards} cards: solo greedy")
            out = {}
            th = [threading.Thread(target=lambda k, p: out.__setitem__(k, run(e, p, 32)), args=(k, p))
                  for k, p in ((1, self.P1), (2, self.P2))]
            for t in th:
                t.start()
            for t in th:
                t.join(240)
            self.assertEqual(out.get(1), ref1, f"{cards} cards: row 1 of two")
            self.assertEqual(out.get(2), ref2, f"{cards} cards: row 2 of two")
            e.close()
        d = self.engine(cards=2, draft=3, draft_fixed=True)   # (else hopeless drafts are not verified)
        self.assertEqual(run(d, self.P1, 32), fake_reference(self.P1, 32, draft=3), "2 cards: drafting vs --draft 3")
        self.assertGreater(d.last["drafts_offered"] or 0, 0)   # the tiny pack's MTP head accepts none (the reference: 0 / 96)

    def test_split_park_restore_save(self):
        sdir = tempfile.mkdtemp()
        e = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(e, h[c], 10)
                self.assertEqual(r, fake_reference(h[c], 10), f"turn {turn} conversation {c}")
                if turn:
                    self.assertGreater(e.last["reused"], 0)
                h[c] = h[c] + r + [7, 8, 9]
        e.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")
        e2 = self.engine(cards=2, parallel=1, resident=1, session_dir=sdir)
        self.assertEqual(run(e2, h[0], 10), fake_reference(h[0], 10), "2 cards, after a restart")

    def test_cards_hold_what_the_plan_booked(self):
        # every card's allocation (the fake cards count it as the card build allocates: the weights, the scratch
        # carve, each MoE layer's activation buffers, the MQA workspace, the state, the logits window) stays within
        # what the plan booked for it - at bind, and after a long read and two answers
        long = [(i * 29 + 3) % 240 for i in range(900)]
        for cards in (2, 4):
            e = self.engine(cards=cards)
            self.assertEqual(run(e, long, 8), fake_reference(long, 8), f"{cards} cards: the long read")
            run(e, self.P2, 8)
            e.close()
            log = self.log.read_text()
            for c in range(cards):
                self.assertRegex(log, rf"card {c}: allocated [0-9.]+ MiB at bind of [0-9.]+ MiB booked \(must")
                self.assertRegex(log, rf"card {c}: allocated [0-9.]+ MiB of [0-9.]+ MiB booked \(must \+")
            self.assertNotIn("PAST THE PLAN", log)

    def fake_json(self, mode, cards, env_extra=None, **flags):
        args = [FAKE, "--pack", FAKE_PACK, "--devices", ",".join(str(c) for c in range(cards)), "--numa",
                ",".join(str(c // 2) for c in range(cards)), "--p2p", "0-1", "--parallel", "2", "--max-context", "4096",
                f"--{mode}"]
        for k, v in flags.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS=str(cards), **(env_extra or {}))
        out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=120)
        return json.loads(out.stdout) if out.stdout.strip() else None, out.stderr

    def test_expert_cache_sized_from_the_room(self):
        # the routed experts are a cache (QFN's --expert-cache auto): the plan books the dense weights, buffers and
        # state, and each card's slots are what it has left; cards sized to hold half their experts answer as the
        # all-on-card reference (the residency's lane computes the rest from host RAM, bit for bit), the slots
        # are named per card, the allocation stays within the booking; below the floor the host refuses by card
        spec, _ = self.fake_json("describe", 2)
        cache = {d["dev"]: d for d in spec["placement"]["devices"]}
        self.assertTrue(all(d["cache_slots"] > 0 and d["cache_min_slots"] > 0 for d in cache.values()))
        plan, _ = self.fake_json("plan", 2)
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        t = max(range(2), key=lambda c: plan["devices"][c]["need_bytes"])   # (the cards are one size: the fuller one)
        def kib(frac):
            exp = cache[t]["cache_slots"] * cache[t]["cache_slot_bytes"]
            return str((margin + plan["devices"][t]["need_bytes"] + cache[t]["cache_stream_bytes"] + int(exp * frac))
                       // 1024 + 1)   # (a short card books its stream stage first)
        _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib(0.5)})
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots", err)
        self.assertTrue(m, err)
        self.assertLess(int(m.group(1)), int(m.group(2)), err)
        self.assertGreaterEqual(int(m.group(1)), cache[t]["cache_min_slots"])
        ref = fake_reference(self.P1, 32)
        env_kib = kib(0.5)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, "max_context": 4096}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=env_kib)
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        self.assertEqual(run(h, self.P1, 32), ref, "half the experts cached: greedy")
        long = [(i * 29 + 3) % 240 for i in range(300)]
        self.assertEqual(run(h, long, 8), fake_reference(long, 8), "half cached: a read past the stream width")
        h.close()
        log = self.log.read_text()
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots", log)
        self.assertTrue(m and int(m.group(1)) < int(m.group(2)), log)   # (the residency ran: the card short of some)
        self.assertNotIn("PAST THE PLAN", log)
        _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib(0.02)})
        self.assertRegex(err, r"card \d holds \d+ expert slots past its need, its floor is \d+")

    def test_stream_stage_only_on_a_short_card(self):
        # a card that holds every one of its experts books no stream stage (the read's misses' stage + its pinned
        # ring): its expert booking is its slots alone; a card short of its experts books the stage beside them
        spec, _ = self.fake_json("describe", 2)
        cache = {d["dev"]: d for d in spec["placement"]["devices"]}
        self.assertTrue(all(d["cache_stream_bytes"] > 0 for d in cache.values()))
        plan, err = self.fake_json("plan", 2)
        for i, d in enumerate(plan["devices"]):
            c = cache[i]
            self.assertEqual(d["expert_vram_bytes"], c["cache_slots"] * c["cache_slot_bytes"], err)
            self.assertRegex(err, rf"card {i}: expert cache .*every expert on the card")
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        t = max(range(2), key=lambda c: plan["devices"][c]["need_bytes"])
        exp = cache[t]["cache_slots"] * cache[t]["cache_slot_bytes"]
        kib = str((margin + plan["devices"][t]["need_bytes"] + cache[t]["cache_stream_bytes"] + exp // 2) // 1024 + 1)
        plan, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": kib})
        m = re.search(rf"card {t}: expert cache (\d+) of (\d+) slots .*a stream stage of [\d.]+ GiB \((\d+) wide\)", err)
        self.assertTrue(m, err)
        # the stage only as wide as the card's shortfall (at least 8, at most the family's width)
        c = cache[t]
        w = int(m.group(3))
        self.assertTrue(8 <= w <= c["cache_stream_width"], err)
        turn = w * c["cache_stream_expert_bytes"]
        stage = c["cache_stream_fixed_bytes"] + c["cache_stream_turns"] * (turn + (-turn) % (2 << 20 if turn >= 1 << 20 else 512))
        self.assertLessEqual(stage, c["cache_stream_bytes"])
        booked = plan["devices"][t]["expert_vram_bytes"]
        slots = int(m.group(1)) * c["cache_slot_bytes"]
        self.assertGreaterEqual(booked, slots + stage, err)
        self.assertLess(booked, slots + stage + c["cache_slot_bytes"], err)

    def test_book_as_used_the_cache_gives_way(self):
        # book as used (QFN's give-way): the conversations start at --cells and grow; cards sized to hold every
        # expert beside the state at load (not at the full context) start with every expert in VRAM, the plan
        # names how many give way at the full context (checked against the floor there), and a read that grows
        # a conversation makes the cache give way - the answer the all-on-card reference's, within the booking
        flags = {"max_context": 1024, "cells": 64}
        def lines(kib):
            _, err = self.fake_json("plan", 2, {"MODEL_HOST_TEST_FAKE_KIB": str(kib)}, **flags)
            return err
        plan, _ = self.fake_json("plan", 2, **flags)
        lo, hi = plan["devices"][1]["need_bytes"] // 1024 - 2048, plan["devices"][1]["need_bytes"] // 1024 + 4096
        margin_kib = ((1024 << 20) - plan["devices"][0]["have_bytes"]) // 1024
        lo, hi = lo + margin_kib, hi + margin_kib
        full = re.compile(r"card 1: expert cache (\d+) of \1 slots at load")
        self.assertTrue(full.search(lines(hi)), lines(hi))
        while hi - lo > 1:   # the least room where card 1 holds every expert at load
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if full.search(lines(mid)) else (mid, hi)
        err = lines(hi)
        m = re.search(r"card 1: expert cache (\d+) of \1 slots at load.*at the full context (\d+) give way \((\d+) left\)",
                      err)
        self.assertTrue(m, err)
        self.assertGreater(int(m.group(2)), 0)
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, **flags}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=str(hi))
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        long = [(i * 31 + 5) % 240 for i in range(900)]
        self.assertEqual(run(h, long, 8), fake_reference(long, 8), "a read that grows the state past the load's")
        self.assertEqual(run(h, self.P1, 16), fake_reference(self.P1, 16), "a second conversation beside it")
        h.close()
        log = self.log.read_text()
        self.assertRegex(log, r"card 1: mem\.give owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=\d+")
        self.assertNotIn("PAST THE PLAN", log)
        # the room back: one conversation kept (the grown one dropped for the next), the quiet point takes it back
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        h = model_host.ModelHostEngine(dict(cfg, keep=1), stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        self.assertEqual(run(h, long, 8), fake_reference(long, 8))
        self.assertEqual(run(h, self.P1, 16), fake_reference(self.P1, 16))
        time.sleep(1.0)
        self.assertEqual(run(h, self.P2, 16), fake_reference(self.P2, 16), "after the cache took the room back")
        h.close()
        log = self.log.read_text()
        self.assertRegex(log, r"card 1: mem\.take_back owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=none", log)
        self.assertNotIn("PAST THE PLAN", log)

    def test_more_residents_than_rows_park_on_a_full_card(self):
        # F5: --resident keeps more idle conversations on the cards than the plan's rows book; on cards sized to
        # the plan a new conversation's state does not fit beside them - the idle ones park (least recent first)
        # and the request answers, as the all-room reference
        flags = {"max_context": 1024}
        plan, _ = self.fake_json("plan", 2, **flags)
        margin = (1024 << 20) - plan["devices"][0]["have_bytes"]
        kib = max(margin + d["need_bytes"] + d["expert_vram_bytes"] for d in plan["devices"]) // 1024 + 1
        self.log = Path(tempfile.mkdtemp()) / "host.log"
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0, 1], "numa": [0, 0],
               "p2p": [[0, 1]], "parallel": 2, "draft": 0, "resident": 12, "keep": 32, **flags}
        env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_KIB=str(kib))
        h = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(self.log), env=env)
        self.addCleanup(h.close)
        for i in range(10):
            p = [(i * 17 + j * 5 + 1) % 240 for j in range(40)]
            self.assertEqual(run(h, p, 6), fake_reference(p, 6), f"conversation {i}")
        h.close()
        log = self.log.read_text()
        m = re.search(r"(\d+) parked on a full card", log)
        self.assertTrue(m and int(m.group(1)) > 0, log)
        self.assertNotIn("PAST THE PLAN", log)

    def test_a_new_chat_over_a_shared_opening_answers_as_a_fresh_read(self):
        # the root holds the recurrent layers' state at its own length
        T = 201
        sys_ = [T, 1] + [(i * 29 + 3) % 200 for i in range(100)]
        a, b = (sys_ + [T, 2] + [(i * k + 7) % 200 for i in range(30)] + [T, 3] for k in (13, 17))
        for kw in ({}, {"kv_window": 48, "cells": 16, "chunk": 16}):
            with self.subTest(**kw):
                kw = {"prompt_cache_root": 32, **kw}
                fresh, both = self.chats([b], T, **kw), self.chats([a, b], T, **kw)
                self.assertEqual(fresh[0][1], 0)
                self.assertEqual(both[1], (fresh[0][0], len(sys_)))

    def chats(self, prompts, root_token, **kw):
        cfg = {"engine": "model-host", "exe": FAKE, "pack": FAKE_PACK, "devices": [0], "parallel": 2,
               "draft": 0, "max_context": 2048, **kw}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(Path(tempfile.mkdtemp()) / "host.log"),
                                       root_token=root_token,
                                       env=dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="1"))
        try:
            return [(run(e, p, 24), e.last["reused"]) for p in prompts]
        finally:
            e.close()

    def test_window_regenerate_and_edit_after_a_slide(self):
        # F1: a reply longer than half the window slides it past the reply-start checkpoint; a regenerate (the
        # same prompt) and an edited reply roll back below the slide - the window comes back from the host tier
        # (Store::unslide) and both answer as a fresh read of the same prompt, reusing what they can
        # (the edit's read resumes at the checkpoint in the window's 10-token chunks: the reference is the same
        # turns with every cell in VRAM and the same chunks - a fresh read cuts its GDP chunks elsewhere, and the
        # tiny model's chunked scan rounds differently at other cuts)
        out = {}
        for name, kw in (("window", {"kv_window": 24, "cells": 8}), ("vram", {"chunk": 10})):
            e = self.engine(cards=2, parallel=1, **kw)
            r = run(e, self.P1, 30)
            self.assertEqual(r, fake_reference(self.P1, 30))
            self.assertEqual(run(e, self.P1, 6), fake_reference(self.P1, 6), f"{name}: regenerate after the slide")
            self.assertGreater(e.last["reused"], 0)
            edited = self.P1 + [(r[0] + 1) % 240] + r[1:] + [7, 8]
            out[name] = run(e, edited, 6)
            self.assertGreater(e.last["reused"], 0, f"{name}: the edit reuses the checkpoint")
            e.close()
        self.assertEqual(out["window"], out["vram"], "an edited reply after the slide")

    def test_kv_window(self):
        # the K/V window (--kv-window, QFN's --kv-resident): 24 cells on the cards, the rest in the host tier - the
        # read chunks shrink to the window's half, the window slides while the prompt and the answer run, and the
        # stream is the reference's; drafting and a park / restore across the slide too
        ref1 = fake_reference(self.P1, 32)
        e = self.engine(cards=2, kv_window=24, cells=8)
        self.assertEqual(run(e, self.P1, 32), ref1, "2 cards, window 24: greedy")
        log = self.log.read_text()
        self.assertIn("K/V window: 24 of", log)
        self.assertIn("a read chunk stays within the K/V window's half", log)
        e.close()
        d = self.engine(cards=2, kv_window=24, cells=8, draft=3)
        self.assertEqual(run(d, self.P1, 32), fake_reference(self.P1, 32, draft=3), "window 24: drafting")
        d.close()
        p = self.engine(cards=2, kv_window=24, cells=8, parallel=1, resident=1)
        h = [list(self.P1), list(self.P2)]
        for turn in range(2):
            for c in range(2):
                r = run(p, h[c], 10)
                self.assertEqual(r, fake_reference(h[c], 10), f"window 24: turn {turn} conversation {c}")
                h[c] = h[c] + r + [7, 8, 9]
        p.close()
        self.assertRegex(self.log.read_text(), r"[1-9]\d* parked, [1-9]\d* restored")

    def test_rocm_pinned_host_tier_past_ttm_refuses(self):
        # F11: on a ROCm seat the windowed conversations' host tier is DMA-pinned (hipHostMalloc), at most TTM's
        # pages_limit: a plan past it refuses by name before any load; the same plan without the limit loads
        cfg = dict(cards=2, kv_window=24, cells=8, max_context=262144)
        os.environ["MODEL_HOST_TEST_FAKE_TTM_MIB"] = "1"
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.engine(**cfg)
        finally:
            del os.environ["MODEL_HOST_TEST_FAKE_TTM_MIB"]
        msg = str(cm.exception)
        self.assertIn("the cards do not hold the model", msg)
        self.assertIn("pinned host memory", msg)
        self.assertIn("TTM pages_limit", msg)
        e = self.engine(**cfg)
        self.assertEqual(len(run(e, self.P1, 4)), 4)

    def test_small_card_refuses(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine(cards=2, mib=40)
        msg = str(cm.exception)
        self.assertIn("the cards do not hold the model", msg)
        self.assertRegex(msg, r"card [01] needs")
        self.assertIn("SHORT", self.log.read_text())

    def test_an_invisible_card_is_named_not_short(self):
        # a card this process cannot see (the config's "devices" names it, the machine has no such card - or
        # CUDA_VISIBLE_DEVICES, which the server's child_env writes from the config's "gpu", hides it): the host
        # says it is not visible, names the number and the setting, and stops - never "0.00 GiB room - SHORT".
        # The visibility settings are held out for the whole test: a box's ambient CUDA_VISIBLE_DEVICES="" (or
        # HIP's - a container that names no card) would otherwise be the setting named for the "no such card"
        # case below, which asks that neither is set, so the test pins them rather than inherit them.
        held = {k: os.environ.pop(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.engine(cards=2, devices=[0, 2])
            msg = str(cm.exception)
            self.assertIn("the model host refused to load", msg)
            self.assertIn("card 2 is not visible", msg)
            self.assertIn("the machine has no such card", msg)
            self.assertNotIn("SHORT", self.log.read_text())
            # the setting that hides it, named: CUDA_VISIBLE_DEVICES=0,1 (the server's own writing from "gpu")
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            try:
                with self.assertRaises(RuntimeError) as cm:
                    self.engine(cards=2, devices=[0, 2])
                msg = str(cm.exception)
                self.assertIn("card 2 is not visible", msg)
                self.assertIn("CUDA_VISIBLE_DEVICES=0,1", msg)
            finally:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            # --plan says the same on its stderr and exits 1: no answer about a card that is not there, so no
            # verdict on stdout - and never the SHORT lines
            env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_MIB="1024")
            for pack in (FAKE_PACK, os.environ.get("MODEL_HOST_TEST_GLM_PACK")):
                if not pack:
                    continue
                args = [FAKE, "--pack", pack, "--devices", "0,2", "--numa", "0,0", "--p2p", "0-1", "--parallel", "2",
                        "--max-context", "4096", "--plan", "--json"]
                out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=120)
                self.assertEqual((out.returncode, out.stdout), (1, ""), out.stderr)
                self.assertEqual(out.stderr, "saguaro-model: card 2 is not visible to this process: the machine has no "
                                             "such card\n")
        finally:
            os.environ.update(held)

    def test_plan_from_a_settings_file(self):
        # PLAN-model-host-plan-141: `--plan --settings-file <config> --json` - the check saguaro.py's
        # plan_verdict runs on the config the setup just wrote (a model host's config: the host's flags are
        # the config's top-level keys, not an args list).  The verdict is the JSON on stdout and --plan exits
        # 0 - its old contract, which the plan never asked to change (review F1 resolution b): the exit code
        # is not the verdict's.  Nothing loads - the device facts are
        # driver queries.  Three verdicts on the tiny pack and the fake cards: it fits; the cards do not
        # hold the model; and the context is too large for the pinned host memory - D-041's over-allocation
        # (every card holds what it must, the context's full depth in host RAM is short): the verdict warns,
        # it never refuses (D-020/D-041).
        def plan_cfg(**over):
            cfg = {"engine": "model-host", "exe": FAKE, "family": "nemochonk",
                   "model_name": "NemoChonk Nano", "pack": FAKE_PACK, "tokenizer": "gguf",
                   "parallel": 2, "max_context": 4096, "devices": [0, 1], "numa": [0, 0],
                   "p2p": [[0, 1]], "installer": {"family": "mistral5"}}
            cfg.update(over)
            p = Path(tempfile.mkdtemp()) / "cfg.json"
            p.write_text(json.dumps(cfg))
            return p

        def run_plan(cfg: Path, env_extra=None):
            env = dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="2", MODEL_HOST_TEST_FAKE_MIB="1024")
            env.update(env_extra or {})
            out = subprocess.run([FAKE, "--settings-file", str(cfg), "--plan", "--json"],
                                 capture_output=True, text=True, env=env, timeout=120)
            return (json.loads(out.stdout) if out.stdout.strip() else None), out.returncode, out.stderr

        # (1) fits: the config's keys are the host's flags - the verdict's guarantee is the config's pair,
        #     rc 0, every card ok.  The server's and the setup's keys (engine, exe, model_name, tokenizer,
        #     installer) are not the host's and are left to their consumers.
        v, rc, err = run_plan(plan_cfg())
        self.assertEqual(rc, 0, err)
        self.assertTrue(v["valid"], err)
        self.assertEqual(v["guarantee"], {"conversations": 2, "context": 4096})
        self.assertTrue(all(d["ok"] for d in v["devices"]), err)
        # (2) does not fit: the same config on 40 MiB cards - the weights alone are past a card, so the
        #     cards' lines are the short ones and the verdict is NOT the over-allocation-only shape (a card
        #     that cannot hold its weights still stops - D-041's other half).  --plan still exits 0 (the
        #     verdict, not the code, says it does not fit - review F1 resolution b).
        v, rc, err = run_plan(plan_cfg(), env_extra={"MODEL_HOST_TEST_FAKE_MIB": "40"})
        self.assertEqual(rc, 0, err)
        self.assertFalse(v["valid"], err)
        self.assertFalse(all(d["ok"] for d in v["devices"]), err)
        self.assertGreater(v["shortfall_bytes"], 0)
        self.assertTrue(v["largest_term"].startswith("device"), err)
        # (3) context too large: the windowed K/V's whole depth in pinned host RAM (a ROCm seat's TTM
        #     pages_limit less its margin) - every card holds what it must and the host line is short:
        #     overallocated with the devices all ok (plan_only_overallocated's shape - the setup's "keep"
        #     and the load's warn-and-go), the suggestions the planner's own.  --plan still exits 0 (the
        #     over-allocation warns and the load goes on - D-020/D-041; review F1 resolution b).
        cfg = plan_cfg(max_context=2097152, kv_window=24)
        v, rc, err = run_plan(cfg, env_extra={"MODEL_HOST_TEST_FAKE_TTM_MIB": "3072"})
        self.assertEqual(rc, 0, err)
        self.assertFalse(v["valid"], err)
        self.assertTrue(v.get("overallocated"), err)
        self.assertTrue(all(d["ok"] for d in v["devices"]), err)
        self.assertTrue(any(s["where"] == "host" and s["bytes"] > 0 for s in v.get("short_by", [])), err)
        self.assertGreater(v["pinned"]["need_bytes"], v["pinned"]["have_bytes"], err)
        self.assertGreater(v["suggestions"]["max_context"], 0, err)
        self.assertLess(v["suggestions"]["max_context"], 2097152, err)


# ---- Glimmer TINY over several (host-seat) cards on the CPU build: MODEL_HOST_TEST_GLM_BIN = the CPU saguaro-model,
# MODEL_HOST_TEST_GLM_PACK = the tiny pack.  The layer split and exec's TP2 x 2 answer as one card does.
GLM_BIN = os.environ.get("MODEL_HOST_TEST_GLM_BIN")
GLM_PACK = os.environ.get("MODEL_HOST_TEST_GLM_PACK")


@unittest.skipUnless(GLM_BIN and GLM_PACK and Path(GLM_BIN).exists(), "no CPU Glimmer run asked (MODEL_HOST_TEST_GLM_*)")
class HostGlimmerCardsTest(unittest.TestCase):
    P = [(i * 37 + 11) % 200 for i in range(40)]

    def answer(self, **kw):
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "parallel": 2, "draft": 0,
               "max_context": 2048, **kw}
        log = Path(tempfile.mkdtemp()) / "host.log"
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(log))
        try:
            return run(e, self.P, 24), log.read_text()
        finally:
            e.close()

    def test_split_and_tp_equal_one_card(self):
        one, _ = self.answer(devices=[0])
        split, log = self.answer(devices=[0, 1], layout="layer-split")
        self.assertEqual(split, one, "layer split over two")
        self.assertIn("layer-split", log)
        tp, log = self.answer(devices=[0, 1, 2, 3], numa=[0, 0, 1, 1], p2p=[[0, 1], [2, 3]])
        self.assertEqual(tp, one, "exec's TP2 x 2 over four")
        self.assertIn("tp-stages", log)

    def test_growth_and_window_equal_one_card(self):
        # kv_global is block-major (a run a (layer, side)): the store grows it run by run - a conversation that
        # outgrows its first cells mid-read answers as one that never grew (it did not, before the runs), and
        # the K/V window slides it into the host tier the same way, on one card and on exec's TP2 x 2
        one, _ = self.answer(devices=[0])
        grown, _ = self.answer(devices=[0], cells=16, chunk=8)
        self.assertEqual(grown, one, "grown from 16 cells in 8-token chunks")
        win, log = self.answer(devices=[0], cells=16, kv_window=32)
        self.assertEqual(win, one, "window 32")
        self.assertIn("K/V window: 32 of ", log)
        tp, _ = self.answer(devices=[0, 1, 2, 3], numa=[0, 0, 1, 1], p2p=[[0, 1], [2, 3]], cells=16, kv_window=32)
        self.assertEqual(tp, one, "TP2 x 2, window 32")

    def test_window_regenerate_after_a_slide(self):
        # F1 on Glimmer's block-major kv_global: a 40-token reply past half a 32-cell window, then the same prompt
        # again - the window comes back over the checkpoint run by run and the answer is the first one's
        for devs in ([0], [0, 1, 2, 3]):
            extra = {"numa": [0, 0, 1, 1], "p2p": [[0, 1], [2, 3]]} if len(devs) == 4 else {}
            cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "parallel": 1, "draft": 0,
                   "max_context": 2048, "devices": devs, "cells": 16, "kv_window": 32, **extra}
            e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(Path(tempfile.mkdtemp()) / "host.log"))
            try:
                first = run(e, self.P, 40)
                again = run(e, self.P, 40)
                self.assertGreater(e.last["reused"], 0)
            finally:
                e.close()
            self.assertEqual(again, first, f"{devs}: the regenerate after the slide")



# ---- Glimmer served through the model host as a config names it (CPU saguaro-model, the tiny pack): the drafter as
# the config's second file ("mtp_pack" -> --mtp, as NemoChonk's MTP GGUF), and the server's start on that config -
# the family's own sampling defaults (its generation_config), the host's line, an answer.
@unittest.skipUnless(GLM_BIN and GLM_PACK and Path(GLM_BIN).exists(), "no CPU Glimmer run asked (MODEL_HOST_TEST_GLM_*)")
class HostGlimmerConfigTest(unittest.TestCase):
    P = [(i * 37 + 11) % 200 for i in range(40)]

    def alone(self) -> Path:
        d = Path(tempfile.mkdtemp())
        shutil.copy(GLM_PACK, d / "tiny-glimmer.gguf")     # (no dflash-* beside it: only the config names one)
        return d / "tiny-glimmer.gguf"

    def test_the_drafter_as_the_second_file(self):
        pack = self.alone()
        drafter = str(Path(GLM_PACK).with_name("tiny-dflash.gguf"))
        got = {}
        for name, extra in (("alone", {}), ("named", {"mtp_pack": drafter})):
            cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": str(pack), "family": "glimmer", "parallel": 1,
                   "draft": 2, "max_context": 2048, **extra}
            e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(Path(tempfile.mkdtemp()) / "host.log"))
            try:
                got[name] = (e.info.get("draft"), run(e, self.P, 16), e.last.get("drafts_accepted") or 0)
            finally:
                e.close()
        self.assertEqual(got["alone"][0], 0, "the pack alone carries no drafter")
        self.assertEqual(got["named"][0], 2, "the config's second file is the drafter")
        self.assertEqual(got["named"][1], got["alone"][1], "drafting answers as the plain decode does")

    def test_a_new_chat_over_a_shared_opening_answers_as_a_fresh_read(self):
        # the root holds the window layers' rings (and the drafter's) beside the global K/V
        T = 201
        sys_ = [T, 1] + [(i * 29 + 3) % 200 for i in range(100)]
        a, b = (sys_ + [T, 2] + [(i * k + 7) % 200 for i in range(30)] + [T, 3] for k in (13, 17))
        for kw in ({}, {"kv_window": 48, "cells": 16, "chunk": 16}, {"draft": 2}):
            with self.subTest(**kw):
                kw = {"prompt_cache_root": 32, **kw}
                fresh, both = self.chats([b], T, **kw), self.chats([a, b], T, **kw)
                self.assertEqual(fresh[0][1], 0)
                self.assertEqual(both[1], (fresh[0][0], len(sys_)))

    def chats(self, prompts, root_token, **kw):
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "family": "glimmer", "parallel": 2,
               "draft": 0, "max_context": 2048, **kw}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(Path(tempfile.mkdtemp()) / "host.log"),
                                       root_token=root_token)
        try:
            return [(run(e, p, 24), e.last["reused"]) for p in prompts]
        finally:
            e.close()

    def test_a_stray_mtp_file_is_not_the_drafter(self):
        # (review NIT) the host's mtp-<pack name> fallback is NemoChonk's rule; Glimmer finds its drafter by its
        # own dflash-* name, so an mtp-<name> beside a Glimmer pack is never handed to it
        pack = self.alone()
        shutil.copy(Path(GLM_PACK).with_name("tiny-dflash.gguf"), pack.with_name("mtp-" + pack.name))
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": str(pack), "family": "glimmer", "parallel": 1,
               "draft": 2, "max_context": 2048}
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(Path(tempfile.mkdtemp()) / "host.log"))
        try:
            self.assertEqual(e.info.get("draft"), 0, "a stray mtp-<name> is not Glimmer's drafter")
        finally:
            e.close()

    def test_the_setup_s_host_config_loads(self):
        # (review F6) the config the setup writes (tools/glimmer/setup.py host_config) for the tiny pack + its
        # drafter: the host plans it, loads it with the drafter as its second file, and answers
        from tools.glimmer import setup as GL
        d = Path(tempfile.mkdtemp())
        shutil.copy(GLM_PACK, d / "tiny-glimmer.gguf")
        shutil.copy(Path(GLM_PACK).with_name("tiny-dflash.gguf"), d / "tiny-dflash.gguf")
        cfg = GL.host_config(d, GLM_BIN, files={"model": "tiny-glimmer.gguf", "drafter": "tiny-dflash.gguf"},
                             parallel=1, max_context=2048)
        self.assertTrue(model_host.is_model_host(cfg))
        plan = subprocess.run([a for a in model_host.host_args(cfg) if a != "--serve"] + ["--plan"],
                              capture_output=True, text=True, timeout=300)
        # (--plan exits 0 - its old contract, which the plan never asked to change (review F1 resolution b):
        #  the verdict is the JSON on stdout, the format the setup's check reads.  On the CPU build the host
        #  seat knows no card's memory (mem_info says 0), so the per-card lines are invalid by construction -
        #  the verdict is still the JSON the check reads, and the note says why.  The device build the setup
        #  runs answers the config's real verdict.)
        verdict = json.loads(plan.stdout)
        self.assertFalse(verdict["valid"], plan.stderr[-2000:])
        self.assertEqual(plan.returncode, 0, plan.stderr[-2000:])
        self.assertIn("knows no card's memory", plan.stderr)
        e = model_host.ModelHostEngine(cfg, stop_ids=(), log_path=str(d / "host.log"))
        try:
            self.assertEqual(e.info.get("family"), "glimmer", e.info)
            self.assertGreater(e.info.get("draft") or 0, 0, "the setup's second file is the drafter")
            self.assertEqual(len(run(e, self.P, 8)), 8)
        finally:
            e.close()

    @unittest.skipUnless(HAVE_SERVER, "this Python has no jinja2")
    def test_the_server_on_a_glimmer_config(self):
        d = Path(tempfile.mkdtemp())
        cfg = {"engine": "model-host", "exe": GLM_BIN, "pack": GLM_PACK, "family": "glimmer", "parallel": 1,
               "draft": 0, "max_context": 2048, "tokenizer": "bytes", "model_name": "glimmer-tiny",
               "log": str(d / "engine.log")}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0"), cwd=str(ROOT))
            try:
                health = {}
                end = time.time() + 120
                while time.time() < end and health.get("status") not in ("ok", "failed"):
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        c.request("GET", "/health")
                        health = json.loads(c.getresponse().read() or b"{}")
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.3)
                self.assertEqual(health.get("status"), "ok", (d / "server.log").read_text()[-3000:])
                self.assertEqual({k: health["defaults"].get(k) for k in ("temperature", "top_p", "top_k")},
                                 {"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "Glimmer's generation_config")
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                body = {"model": "glimmer-tiny", "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 12, "temperature": 0}
                c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                self.assertEqual(r.status, 200)
                self.assertGreater(json.loads(r.read())["usage"]["completion_tokens"], 0)
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
        log = (d / "server.log").read_text()
        self.assertIn("model host: glimmer", log)
        self.assertIn("sampling defaults from the model: temperature=1.0", log)

if __name__ == "__main__":
    unittest.main()
