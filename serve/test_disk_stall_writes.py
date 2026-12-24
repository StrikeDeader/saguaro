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

import io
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
from serve.server import ByteTokenizer, MockEngine, ServerLogTee, Service  # noqa: E402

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


    def test_a_flush_that_times_out_does_not_end_the_coalescing(self):
        """flush(timeout) behind a stalled write returns False - and later counts still wait for the window (the
        forced write was the flush's only, not every write after it)."""
        disk = SlowDisk(0.4)
        led = self.ledger()
        SV.Ledger.SAVE_EVERY_S = 30.0
        try:
            with mock.patch.object(SV.os, "replace", disk.replace):
                led.add(1000, 0, 0)
                time.sleep(0.05)                          # (the first write is inside its sleep)
                led.add(1000, 0, 0)
                self.assertFalse(led.flush(timeout=0.1))  # (still behind the slow write)
                time.sleep(1.0)                           # (the first write ends; the forced follow-up may land)
                writes = disk.writes
                for _ in range(5):
                    led.add(1000, 0, 0)
                time.sleep(0.6)
                self.assertEqual(disk.writes, writes, "a timed-out flush left every later count forced")
                led.close()
            doc = json.loads(self.path.read_text())
            self.assertEqual(doc["models"]["maya-maya-m.json"]["bands"]["base"]["requests"], 7)
        finally:
            SV.Ledger.SAVE_EVERY_S = 5.0

    def test_a_restart_lands_the_queued_counts(self):
        """The page's model switch / port change / update end the process with os._exit (no atexit):
        close_for_restart closes the ledger first, so the next start reads every count."""
        led = self.ledger()
        SV.Ledger.SAVE_EVERY_S = 30.0
        try:
            led.add(1000, 0, 0)
            time.sleep(0.1)                               # (the first write landed: the next waits for the window)
            led.add(2000, 0, 0)
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "x", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="glm-5.3-flash")
            svc.savings = led
            svc.close_for_restart()
            doc = json.loads(self.path.read_text())
            self.assertEqual(doc["models"]["maya-maya-m.json"]["bands"]["base"]["requests"], 2)
        finally:
            SV.Ledger.SAVE_EVERY_S = 5.0


class SlowHandle:
    """A fake slow log file: every write sleeps `delay` seconds first (the SSD's writeback behind the server's own
    log line), then records the text.  Counts the writes that went through."""

    def __init__(self, delay: float = 0.2, block: threading.Event | None = None):
        self.delay, self.parts = delay, []
        self.block = block
        self.lock = threading.Lock()

    def write(self, text):
        if self.block is not None:
            self.block.wait(10)
        time.sleep(self.delay)
        with self.lock:
            self.parts.append(text)
        return len(text)

    def flush(self):
        pass


class BufferedStream:
    """A stdout that is block-buffered like a pipe is: write() fills a buffer, the text is visible only after
    flush().  The shape a queued writer must not leave lines in - print(flush=True) returns before the writer
    thread gets to the stream, so the writer's own flush is what puts the line where a reader sees it."""

    def __init__(self):
        self.buffer, self.visible = [], []

    def write(self, text):
        self.buffer.append(text)
        return len(text)

    def flush(self):
        self.visible.extend(self.buffer)
        self.buffer.clear()

    def writable(self):
        return True


class LogOffTheRequestPath(unittest.TestCase):
    def test_a_log_write_never_waits_on_the_file(self):
        """The reported shape: the log file is on the stalled SSD.  The server's lines are queued for the writer
        thread - write() returns at once however slow (or blocked) the file is - and every line lands, in order."""
        handle = SlowHandle(0.2)
        tee = ServerLogTee(io.StringIO(), handle)
        lines = [f"[saguaro] line {i}\n" for i in range(30)]
        t0 = time.monotonic()
        for ln in lines:
            tee.write(ln)
            tee.flush()                       # (print(..., flush=True): the flush must not put the path back on the disk)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.1, "the log write waited on the file: the request path stalls again")
        self.assertTrue(tee.drain(10))
        self.assertEqual(handle.parts, lines)          # (all the lines, in order)

    def test_a_blocked_file_stops_nothing_and_the_order_holds(self):
        """A write that is stuck outright (the disk gone): later lines are still queued at once, and when the file
        comes back every line is there - the per-writer order and the whole set intact, from several threads."""
        block = threading.Event()
        handle = SlowHandle(0.0, block=block)
        stream = io.StringIO()
        tee = ServerLogTee(stream, handle)

        def worker(k):
            for i in range(25):
                tee.write(f"w{k}-{i}\n")

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.assertLess(time.monotonic() - t0, 1.0, "a blocked log file stopped the writers")
        block.set()
        self.assertTrue(tee.drain(10))
        self.assertEqual(len(handle.parts), 100)
        for k in range(4):
            self.assertEqual([p for p in handle.parts if p.startswith(f"w{k}-")],
                             [f"w{k}-{i}\n" for i in range(25)])
        self.assertEqual(stream.getvalue().count("\n"), 100)   # (the terminal got them all too)

    def test_a_queued_line_reaches_a_block_buffered_stream(self):
        """The writer thread flushes the stream after every line: a line queued by print(...) is visible to a
        reader of the stream without anyone flushing again (the buffer-stall shape: the line would otherwise sit
        in the buffer until it filled - the start's lines, and the `ready:` line with them, never arriving)."""
        stream = BufferedStream()
        tee = ServerLogTee(stream, io.StringIO())
        lines = [f"[saguaro] line {i}\n" for i in range(10)]
        for ln in lines:
            print(ln, end="", file=tee, flush=True)   # (the flush here returns before the writer is there)
        self.assertTrue(tee.drain(10))
        self.assertEqual("".join(stream.visible), "".join(lines))   # (every line made it past the buffer, in order)

    def test_a_line_after_the_drain_is_still_written(self):
        """The stop drains, then says more (a later stop line, the second Ctrl+C's, atexit's drain): the writer
        stays up, nothing said after a drain is lost."""
        handle = SlowHandle(0.0)
        tee = ServerLogTee(io.StringIO(), handle)
        tee.write("a\n")
        self.assertTrue(tee.drain(5))
        tee.write("b\n")
        self.assertTrue(tee.drain(5))
        self.assertEqual(handle.parts, ["a\n", "b\n"])

    def test_a_full_queue_drops_and_says_so_never_blocks(self):
        """A disk stuck outright with the server still talking: the queue stops at its ceiling - write() keeps
        returning at once, the memory stays bounded - and once the disk is back the next line says how many
        writes were dropped; the lines before the ceiling are all there, in order."""
        block = threading.Event()
        handle = SlowHandle(0.0, block=block)
        tee = ServerLogTee(io.StringIO(), handle)
        with mock.patch.object(ServerLogTee, "MAX_QUEUED_BYTES", 100):
            t0 = time.monotonic()
            for i in range(50):
                tee.write(f"line {i:03d}\n")             # (9 bytes each: 11 fit, plus the one the writer holds)
            self.assertLess(time.monotonic() - t0, 0.5, "a full log queue blocked the writer")
            self.assertLessEqual(tee._queued, 100)
            block.set()
            self.assertTrue(tee.drain(5))
            tee.write("after\n")
            self.assertTrue(tee.drain(5))
        kept = [p for p in handle.parts if p.startswith("line")]
        self.assertEqual(kept, [f"line {i:03d}\n" for i in range(len(kept))])
        notes = [p for p in handle.parts if "dropped" in p]
        self.assertEqual(len(notes), 1)
        self.assertIn(f"{50 - len(kept)} write(s)", notes[0])
        self.assertEqual(handle.parts[-1], "after\n")


if __name__ == "__main__":
    unittest.main()