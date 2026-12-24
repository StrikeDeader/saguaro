"""serve/test_unloaded_wait.py - PLAN-p3-unloaded-wait (P3 item 11, the server half): a request arriving while the
model is unloaded and a foreign process holds the card WAITS (MEM-9's unloaded clause, D-038) - heartbeats carrying
the reason "card in use by another program" - and the load starts by itself when the memory frees; the client's own
deadline (SCHED-11: X-Saguaro-Max-Wait / max_wait_s) ends the wait as wait_expired (ERR-10, 503); no load is
attempted while the foreign process holds the memory (the game wins).  A start failure that is not memory keeps
today's F2 shape, and without a plan need or a free-memory reading the start is today's.

The foreign holder is the telemetry's free-memory figure (a stand-in the test sets and releases - the card cannot
be read on a CPU box, and the check reads exactly that figure); the plan's need is the stand-in engine's
`--plan --json` (models/fake/saguaro_fake.py).  Everything runs against saguaro-fake through the real driver and
the real server - no GPU, no engine build, no mocks of the engine protocol (ARCH-saguaro 15's L2 line).

    python -m unittest serve.test_unloaded_wait -v
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve.frontend import ChatTemplate  # noqa: E402
from serve import qfn_engine as QE
from serve.server import (CARD_IN_USE, ByteTokenizer, CardInUse, EngineDied, Service, WaitExpired,  # noqa: E402
                          serve)
import serve.server as SV  # noqa: E402

SCRIPT = ROOT / "models" / "fake" / "saguaro_fake.py"
KNOBS = ("SAGUARO_FAKE_VRAM_MIB", "SAGUARO_FAKE_ADMIT_FAIL", "SAGUARO_FAKE_ADMIT_WHY",
         "SAGUARO_FAKE_CHUNK", "SAGUARO_FAKE_CHUNK_MS", "SAGUARO_FAKE_PLAN_MIB")
CARD_MIB = 24576          # the stand-in's card (its plan need: the whole of it)


class FakeTelemetry:
    """The server's telemetry stand-in: the card's free-memory figure the check reads - what the foreign process
    leaves free, or None when the card cannot say (no readings: today's start measures nothing).  `touch()` is the
    sampler's wake the wait uses to keep the reading fresh."""

    def __init__(self, free_mib, total_mib=CARD_MIB):
        self.free_mib, self.total_mib = free_mib, total_mib
        self.touchs = 0

    @property
    def now(self):
        if self.free_mib is None:
            return {}
        total = self.total_mib << 20
        return {"gpu_mem_total": total, "gpu_mem_used": total - (self.free_mib << 20)}

    def touch(self):
        self.touchs += 1


class FakeTok(ByteTokenizer):
    """The byte tokenizer that reads the stand-in's vocabulary: the fake model's tokens are ids over the whole
    vocab, past the byte tokenizer's specials - each of those is one byte here.  The answer's text is not what
    these tests pin (that it comes back is); it only must not crash the decode."""

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if 256 <= t < 256 + len(self.SPECIALS) else bytes([t & 0xFF])
        return raw.decode("utf-8", errors=errors)


class UnloadedWait(unittest.TestCase):
    """The server against saguaro-fake: each test starts its own engine (the knobs go in BEFORE the start - the
    stand-in is a child and reads them from the environment at its start) and its own telemetry stand-in."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "requests.log"
        for key in KNOBS + ("SAGUARO_QUEUE_PING_S",):     # every knob restored to what it was, whatever a test sets
            old = os.environ.get(key)

            def restore(key=key, old=old):
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

            self.addCleanup(restore)
        os.environ["SAGUARO_QUEUE_PING_S"] = "0.05"       # the wait's heartbeats come fast in a test
        real = QE.subprocess.Popen
        patcher = mock.patch.object(QE.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(SCRIPT), *cmd[1:]], **kw))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tok = FakeTok()
        self.eng = QE.StrataEngine("saguaro-fake", ["--batch", "2", "--log", str(self.log)], lazy=True)
        self.addCleanup(self.eng.unload)
        self.svc = Service(self.eng, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.unloaded = True                          # the model is unloaded: the request's load is the story
        self.svc.telemetry = FakeTelemetry(CARD_MIB)      # the card free: no wait unless a test holds it

    def hold(self, free_mib=1024):
        """The foreign process holds the card: this much free of the plan's need."""
        self.svc.telemetry = FakeTelemetry(free_mib)

    def run_request(self, ids, max_new=4, sampling=None):
        """A request as its own thread: (items, errors) - the items as they come, the exception if one ended it."""
        items, errors = [], []
        cancel = threading.Event()

        def run():
            try:
                for item in self.svc.run(list(ids), False, None, max_new, sampling if sampling is not None else {},
                                         cancel):
                    items.append(item)
            except BaseException as e:                    # noqa: BLE001 - the test asserts what happened
                errors.append(e)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        return items, errors, th, cancel

    def wait_for(self, pred, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not pred():
            time.sleep(0.02)
        return pred()

    # @rule MEM-9
    # @rule SCHED-11
    # @rule ERR-8
    def test_a_request_waits_with_the_reason_and_the_load_starts_when_the_memory_frees(self):
        # MEM-9 (the unloaded clause) / D-038: the model is unloaded, the card's free memory is below the plan's
        # need - the request WAITS (heartbeats carrying the reason; it is never refused - ERR-8), no load is
        # attempted while the foreign process holds the memory (the game wins), and the load starts by itself when
        # the memory frees.
        self.hold()
        ids = self.tok.encode("hi")
        items, errors, th, cancel = self.run_request(ids)
        self.assertTrue(self.wait_for(lambda: sum(1 for k, _ in items if k == "wait") >= 2),
                        "the request waits: a heartbeat every QUEUE_PING_S")
        waits = [x for k, x in items if k == "wait"]
        self.assertTrue(all(x.get("reason") == CARD_IN_USE for x in waits), waits)
        self.assertFalse(self.eng.alive(), "no load is attempted while the foreign process holds the memory")
        self.assertFalse(self.log.exists(), "the engine was never started while the card is held")
        self.assertTrue(th.is_alive(), "the request is still waiting")
        # the game ends: the memory frees - the load starts by itself and the request is answered
        self.svc.telemetry = FakeTelemetry(CARD_MIB)
        th.join(60)
        self.assertFalse(th.is_alive(), "the request went on once the memory freed")
        self.assertFalse(errors, errors)
        dones = [x for k, x in items if k == "done"]
        self.assertTrue(dones, items)
        self.assertEqual((dones[-1]["finish"], dones[-1]["completion_tokens"]), ("length", 4))
        self.assertTrue(self.eng.alive(), "the load started by itself when the memory freed")
        self.assertTrue(self.wait_for(lambda: self.log.exists() and "BGEN" in self.log.read_text(encoding="utf-8")),
                        "the engine ran (its own log says so)")

    # @rule SCHED-11
    def test_the_clients_deadline_ends_the_wait_as_wait_expired(self):
        # SCHED-11 / ERR-10: the client's own deadline (the body's max_wait_s - check_request reads it, _answer puts
        # it on the cancel) ends the wait as wait_expired, a 503 the client may retry.  No server default: without
        # one the request above waits as long as it must.
        self.hold()
        req = {"max_wait_s": 0.5}
        self.svc.check_request(req)
        self.assertEqual(req["_max_wait_s"], 0.5)
        t0 = time.monotonic()
        with self.assertRaises(WaitExpired) as ctx:
            for _ in self.svc.run(self.tok.encode("hi"), False, None, 4, req, threading.Event()):
                pass
        self.assertEqual(ctx.exception.code, "wait_expired")
        self.assertGreaterEqual(time.monotonic() - t0, 0.4, "it waited its deadline out, not less")
        self.assertFalse(self.log.exists(), "nothing loaded while the card is held")

    def test_the_fifo_wait_ends_on_the_clients_deadline(self):
        # (the same deadline on the FIFO's own wait: _queue_wait ends it as wait_expired too)
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() - 1
        with self.assertRaises(WaitExpired):
            for _ in self.svc._queue_wait([False], cancel):
                pass

    def test_a_bad_max_wait_s_is_the_400(self):
        for bad in ("warm", 0, -1, True):
            with self.assertRaises(ValueError):
                self.svc.check_request({"max_wait_s": bad})
        self.svc.check_request({"max_wait_s": "2.5"})     # (a number as a string is read, as elsewhere)

    def test_a_http_request_gets_the_wait_expired_503(self):
        # (the 503 end to end: the body's max_wait_s, the deadline, the error's code - ERR-10)
        self.hold()
        self.svc.start_telemetry = lambda: None           # (no GPU readings: NVML may hang here)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = json.dumps({"model": "", "messages": [{"role": "user", "content": "hi"}],
                           "max_tokens": 4, "max_wait_s": 0.5}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self.fail(f"the request was answered ({r.status}) while the card is held and no deadline had run")
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b"{}")
            self.assertEqual(e.code, 503)
            self.assertEqual(out["error"].get("code"), "wait_expired")
        self.assertGreaterEqual(time.monotonic() - t0, 0.4)
        self.assertFalse(self.log.exists(), "nothing loaded while the card is held")

    def test_a_request_after_an_idle_unload_waits_too(self):
        # (the story as it happens: the model was loaded and the idle unload ended it - the card held, the next
        #  request waits; the driver's own release wait is not part of this)
        self.eng.restart()                                # (start it: the model is loaded)
        self.assertTrue(self.eng.alive())
        with mock.patch.object(SV, "wait_gpu_release", lambda *a, **k: None):
            self.assertEqual(self.svc.unload(), "unloaded")
        self.hold()
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        self.assertTrue(self.wait_for(lambda: sum(1 for k, _ in items if k == "wait") >= 1))
        self.assertFalse(self.eng.alive())
        self.svc.telemetry = FakeTelemetry(CARD_MIB)
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive(), "the load started by itself when the memory freed")

    def test_the_card_check_refuses_the_load_while_held(self):
        # (the check itself - what the paths that cannot wait with heartbeats (image preparation, a load on
        #  request) get: CardInUse, the 503 with the reason)
        self.hold()
        with self.assertRaises(CardInUse) as ctx:
            self.svc.ensure_engine()
        self.assertIn(CARD_IN_USE, str(ctx.exception))
        self.assertFalse(self.log.exists(), "no load was attempted")

    def test_without_a_plan_need_the_start_is_todays(self):
        # (the engine answers no plan need - a build without --plan: today's start, the card held or not)
        os.environ["SAGUARO_FAKE_PLAN_MIB"] = "0"         # (the stand-in's plan says no need)
        self.hold()
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive(), "today's start loads the engine regardless")
        dones = [x for k, x in items if k == "done"]
        self.assertEqual(dones[-1]["finish"], "length")

    def test_without_a_free_memory_reading_the_start_is_todays(self):
        # (the telemetry cannot say - no readings: nothing to measure against, today's start)
        self.svc.telemetry = FakeTelemetry(None)
        items, errors, th, cancel = self.run_request(self.tok.encode("hi"))
        th.join(60)
        self.assertFalse(th.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(self.eng.alive())

    def test_a_start_failure_that_is_not_memory_keeps_todays_f2(self):
        # (item 3: a crash, a missing file - the F2 shape stands: the failure is remembered for START_RETRY_S and
        #  the request gets the 503 with the reason; no start is tried again inside the back-off)
        calls = []

        def fail(*a, **k):
            calls.append(1)
            raise RuntimeError("the engine did not start: boom")

        self.eng.restart = fail
        with self.assertRaises(EngineDied) as ctx:
            self.svc.ensure_engine()
        self.assertIn("boom", str(ctx.exception))
        with self.assertRaises(EngineDied) as ctx:
            self.svc.ensure_engine()
        self.assertEqual(len(calls), 1, "no start is tried again inside the back-off")
        self.assertIn("boom", str(ctx.exception))
        self.assertIsNotNone(self.svc._start_failure, "the failure is remembered (F2)")


if __name__ == "__main__":
    unittest.main()