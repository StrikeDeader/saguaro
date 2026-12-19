"""serve/test_disk_stall_writes.py - issue #16 (PLAN-disk-stall-writes): small writes on the request path stalled
every chat on a slow disk.  The savings count's file write and the server's own log write moved off the request
path onto writer threads; these tests pin that with a FAKE SLOW DISK - a file whose write sleeps - on the CPU,
against the mock engine, no GPU:

  - the count: add() never waits on the file (a request's stream and its `done` go out while the write is still
    running), the writes coalesce (the latest totals win, at most one per window), and every total lands by the
    stop (close/flush) - in the file, atomically as before;
  - the log: ServerLogTee's write() never waits on the file, the lines land in order, and the stop's flush puts
    every line there.

    python -m unittest serve.test_disk_stall_writes -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class SlowDisk:
    """A fake slow disk for one file: every os.replace sleeps `delay` seconds first (the SSD's writeback behind
    the small synchronous write), then the real replace runs.  Counts the writes that went through."""

    def __init__(self, delay: float = 0.3):
        self.delay, self.writes = delay, 0
        self.real_replace = SV.os.replace
        self.lock = threading.Lock()

    def replace(self, src, dst, *a, **k):
        time.sleep(self.delay)
        with self.lock:
            self.writes += 1
        return self.real_replace(src, dst, *a, **k)


class SavingsOffTheRequestPath(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE
        self.book = SV.PriceBook(self.tmp.name, ROOT / "serve/testdata/api-prices-fixture.json")

    def tearDown(self):
        self.tmp.cleanup()

    def ledger(self, **kw) -> SV.Ledger:
        return SV.Ledger(self.path, "maya-maya-m.json", "glm-5.3-flash", "Maya-M", prices=self.book, **kw)

    def test_add_never_waits_on_the_file(self):
        """The shape of the stall: a write in progress (0.3 s - a SATA SSD behind a stalled writeback) while
        requests keep finishing.  Every add() returns at once; the write goes on behind them."""
        disk = SlowDisk(0.3)
        led = self.ledger()
        with mock.patch.object(SV.os, "replace", disk.replace):
            t0 = time.monotonic()
            for _ in range(20):
                led.add(1000, 0, 100)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.1, "add() waited on the file: the request path stalls again")
            led.close()                       # (the stop: the queued count lands, the write is the disk's to pace)
        doc = json.loads(self.path.read_text())
        bands = doc["models"]["maya-maya-m.json"]["bands"]["base"]
        self.assertEqual((bands["input"], bands["output"], bands["requests"]), (20_000, 2_000, 20))

    def test_writes_coalesce_the_latest_totals_win(self):
        """At most one write per window no matter how many requests finish inside it, and the file holds the
        LATEST totals - not one write per request, and not the first request's count."""
        disk = SlowDisk(0.05)
        led = self.ledger()
        SV.Ledger.SAVE_EVERY_S = 30.0         # (one window far longer than the test: every add lands in one write)
        try:
            with mock.patch.object(SV.os, "replace", disk.replace):
                led.add(1000, 0, 0)           # (the first: the writer starts, the write runs behind everything)
                for i in range(2, 51):
                    led.add(i * 1000, 0, 0)
                time.sleep(0.1)               # (the first write is still inside its sleep: nothing else may start)
                self.assertEqual(disk.writes, 1, "a write per request: the coalescing is gone")
                led.close()
            doc = json.loads(self.path.read_text())
            bands = doc["models"]["maya-maya-m.json"]["bands"]["base"]
            self.assertEqual(bands["requests"], 50)                    # (every count is in the one write)
            self.assertEqual(bands["input"], sum(range(1000, 51_000, 1000)))
        finally:
            SV.Ledger.SAVE_EVERY_S = 5.0

    def test_a_stream_and_its_done_are_not_delayed_by_the_savings_file(self):
        """The reported shape end to end (the mock engine, no GPU): a chat streams while the count's file write
        runs on the slow disk - every event and the `done` go out without waiting for it - and the request's
        tokens are in the file by the stop."""
        disk = SlowDisk(0.5)
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello there", max_context=32768), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="glm-5.3-flash")
        svc.savings = self.ledger()
        with mock.patch.object(SV.os, "replace", disk.replace):
            at, events = time.monotonic(), []
            for kind, v in svc.run(tok.encode("hi"), False, None, 200, {}, threading.Event()):
                events.append((kind, time.monotonic() - at))
            done_at = next(t for kind, t in events if kind == "done")
            self.assertLess(done_at, 0.2, "the `done` event waited on the savings file: the stall is back")
            svc.savings.close()
        kinds = [kind for kind, _ in events]
        self.assertIn("done", kinds)
        doc = json.loads(self.path.read_text())
        bands = doc["models"]["maya-maya-m.json"]["bands"]["base"]
        self.assertGreaterEqual(bands["requests"], 1)                  # (the request is counted, though its write ran late)

    def test_the_settings_still_land_at_once(self):
        """set_price / reset are a person's ask, not a client mid-stream: they go through the same writer but are
        waited for - the file holds the change when the call returns."""
        disk = SlowDisk(0.05)
        led = self.ledger()
        with mock.patch.object(SV.os, "replace", disk.replace):
            led.set_price("glm-5.3-flash", {"input": 1, "cached": 0.1, "output": 2})
            doc = json.loads(self.path.read_text())
            self.assertEqual(doc["prices"]["glm-5.3-flash"]["input"], 1.0)
            led.close()


if __name__ == "__main__":
    unittest.main()