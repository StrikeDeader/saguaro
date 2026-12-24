"""serve/test_engine_client.py - EngineClient (PLAN-p5-engine-client; PLAN-migration P5 item 3;
ref/ARCH-saguaro.md section 1's wire 3, D-006): the serve side's one client of an engine over the
wire, driven over a fake engine that speaks wire 3 (serve/fake_wire_engine.py, frames from the
generated codecs serve/wire) - CPU only: no GPU, no engine, no card.

What is pinned, over the real pipe pair the wire runs on:
  * the two-stage handshake (D-006): the engine's hello is checked and answered, and the
    announcement comes back (family, version, build stamp, the codec's own proto and schema hash);
    a proto mismatch and a schema_hash mismatch are each refused with ONE line carrying BOTH
    values (ERR-12, a HandshakeError - the loud family, no resynchronisation);
  * sending a request and the TOKEN frame stream: a `gen`'s token frames ride the control queue
    and its done ends the answer; a `bgen`'s batch_token frames ride their slot's queue (the
    frame's flags), the done/bdone the control queue's;
  * the error frames: an `err` ends the request on the control lines, a `fatal` ends the engine
    (the stream ends, loudly), and a broken frame fails as a WireError - the stream ends as a dead
    one, never resynchronised;
  * the paused/resumed lifecycle (P5 item 10): the `paused` / `bwait` / `resumed` frames (the
    interim line protocol's BPAUSE/BRESUME/BWAIT, ARCH 1.2) and `bidle` ride the by-name dispatch -
    the on_message hook's, else the control queue's;
  * cancel: `stop` / `bstop` frames go out and the engine's answer (done / bdone) ends the request;
  * the keep-alive: quiet_s ages with the silence, heartbeat_due is the request loop's 10 s beat;
  * reconnect/backoff: the ladder retries a dead start (retry_s between, on_retry between), ends
    at once on a non-retryable failure, raises the last one, and start_backoff_s is 2, 4, 8 s;
  * the text mode's handshake (QE's _ready_pump's shape, wait_ready / _ready_reader): the lines up
    to READY with their context and capability words, the INFO facts, the session notes kept out of
    the answers, the on_line hook the shared server's start-up VRAM capture rides, and the timeout
    and eof ends;
  * the text mode's reader (QE's _pump's shape): the lines to the control and slot queues, None at
    the end everywhere, an on_line hook keeping its lines off the control queue, a fatal line
    ending the stream at once (EOF out, never the trailing DONE), and the last ERR line remembered.

    python -m unittest serve.test_engine_client -v
"""
from __future__ import annotations

import io
import os
import queue
import struct
import subprocess
import sys
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import wire                                        # noqa: E402
from serve.engine_client import EngineClient, EngineGone      # noqa: E402
from serve.wire import handshake                              # noqa: E402

FAKE = ROOT / "serve" / "fake_wire_engine.py"


@contextmanager
def fake_engine(**env):
    """The fake wire-3 engine as a subprocess: binary stdin/stdout, the scenario in the env, and
    gone afterwards (its stdin closed, then waited for; killed if it lingers)."""
    e = dict(os.environ)
    for k, v in env.items():
        e[k] = str(v)
    proc = subprocess.Popen([sys.executable, str(FAKE)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=e)
    try:
        yield proc
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:                                       # noqa: BLE001 - cleanup never fails a test
            proc.kill()
        try:
            proc.stdout.close()                                 # the read end: the reader is at its end by now
        except (OSError, ValueError):
            pass


def drain(q, timeout=5.0):
    """The control (or slot) queue's items up to its None - the stream's end."""
    out = []
    while True:
        item = q.get(timeout=timeout)
        if item is None:
            return out
        out.append(item)


def frame_client(proc, **open_kw):
    """A client over `proc`: the handshake done, the reader open.  Returns (client, lines, slots)."""
    client = EngineClient(proc=proc, mode="frame")
    client.handshake()
    lines = queue.Queue()
    slots = [queue.Queue() for _ in range(open_kw.pop("slots", 2))]
    client.open(lines=lines, slot_queues=slots)
    return client, lines, slots


class HandshakeOverAFakeEngine(unittest.TestCase):
    def test_the_two_stages(self):
        with fake_engine() as proc:
            client = EngineClient(proc=proc, mode="frame")
            hello = client.handshake()
            self.assertEqual(hello["family"], "fake")
            self.assertEqual(hello["version"], "0.0.0-fake")
            self.assertEqual(hello["build_stamp"], "stamp")
            self.assertEqual(hello["proto"], wire.PROTO)          # the announcement is the codec's own
            self.assertEqual(hello["schema_hash"], wire.SCHEMA_HASH)

    def _refusal(self, **env):
        with fake_engine(**env) as proc:
            client = EngineClient(proc=proc, mode="frame")
            with self.assertRaises(handshake.HandshakeError) as cm:
                client.handshake()
        msg = str(cm.exception)
        self.assertNotIn("\n", msg)                               # ONE line
        self.assertIsInstance(cm.exception, wire.WireError)       # the loud family
        return msg

    def test_a_proto_mismatch_is_refused_with_both_values(self):
        msg = self._refusal(FE_PROTO=wire.PROTO + 1)
        self.assertIn(str(wire.PROTO + 1), msg)                   # the engine's
        self.assertIn(str(wire.PROTO), msg)                       # the server's

    def test_a_schema_hash_mismatch_is_refused_with_both_values(self):
        bad = "sha256:" + "0" * 64
        msg = self._refusal(FE_SCHEMA_HASH=bad)
        self.assertIn(bad, msg)
        self.assertIn(wire.SCHEMA_HASH, msg)


class RequestAndTokenStream(unittest.TestCase):
    def test_a_gen_answers_tokens_then_done(self):
        with fake_engine(FE_TOKENS=3) as proc:
            client, lines, _ = frame_client(proc)
            client.send_message("gen", {"max_new": 3, "tokens": [10, 11, 12]})
            client.send_message("quit")
            got = drain(lines)
            self.assertEqual([n for n, _ in got], ["token", "token", "token", "done"])
            self.assertEqual(got[0][1]["tokens"], [1])            # the frame's own tokens
            self.assertEqual(got[3][1]["finish"], "stop")

    def test_a_bgen_routes_its_tokens_to_the_slot(self):
        with fake_engine(FE_TOKENS=2, FE_SLOTS=2) as proc:
            client, lines, slots = frame_client(proc, slots=2)
            client.send_message("bgen", {"slot": 1, "max_new": 2, "tokens": [7]})
            client.send_message("quit")
            slot1, ctl, slot0 = drain(slots[1]), drain(lines), drain(slots[0])
            self.assertEqual([n for n, _ in slot1], ["batch_token", "batch_token"])
            self.assertEqual([n for n, _ in ctl], ["bdone"])      # the slot's end rides the control lines
            self.assertEqual(slot0, [])                           # the other slot heard nothing

    def test_an_err_frame_ends_the_request_on_the_control_lines(self):
        with fake_engine(FE_ERR=1) as proc:
            client, lines, _ = frame_client(proc)
            client.send_message("gen", {"max_new": 3, "tokens": [1]})
            client.send_message("quit")
            got = drain(lines)
            self.assertEqual([n for n, _ in got], ["err"])
            self.assertIn("refused", got[0][1]["msg"])

    def test_a_fatal_frame_ends_the_engine(self):
        with fake_engine(FE_FATAL=1) as proc:
            client, lines, _ = frame_client(proc)
            client.send_message("gen", {"max_new": 3, "tokens": [1]})
            self.assertIsNone(lines.get(timeout=5))               # fatal ends the stream: EOF, no item
            self.assertTrue(client.ended)
            self.assertIn("cannot go on", client.last_err or "")

    def test_a_broken_frame_fails_loudly_without_resynchronising(self):
        with fake_engine(FE_BAD_FRAME=1) as proc:
            client, lines, _ = frame_client(proc)
            self.assertIsNone(lines.get(timeout=5))               # the stream ends as a dead one
            self.assertTrue(client.ended)
            self.assertIn("wire error", client.last_err or "")

    def test_a_lifecycle_event_rides_the_stream(self):
        # bidle (a parked slot holds nothing) rides the dispatch by name like every other event.
        # The on_message hook keeps it off the queue.
        with fake_engine(FE_BIDLE=1) as proc:
            client = EngineClient(proc=proc, mode="frame")
            client.handshake()
            lines, seen = queue.Queue(), []

            def on_message(name, fields):
                seen.append((name, fields))
                return True                                       # the engine keeps it: not the control queue's

            client.open(lines=lines, on_message=on_message)
            client.send_message("quit")
            self.assertEqual(drain(lines), [])                    # the control queue's only item is its end
            self.assertEqual([n for n, _ in seen], ["bidle"])
            self.assertEqual(seen[0][1]["slot"], 0)

    def test_the_pause_lifecycle_frames_ride_the_stream(self):
        # P5 item 10: the interim line protocol's BPAUSE/BRESUME/BWAIT are wire-3 frames now
        # (paused / bwait / resumed, kinds 71-73).  They ride the same by-name dispatch: the
        # on_message hook sees them with their fields, and without the hook they are the control
        # queue's - the server treats them as heartbeats with their reason (SCHED-11).
        with fake_engine(FE_PAUSE=1) as proc:
            client = EngineClient(proc=proc, mode="frame")
            client.handshake()
            lines, seen = queue.Queue(), []

            def on_message(name, fields):
                seen.append((name, fields))
                return True

            client.open(lines=lines, on_message=on_message)
            client.send_message("quit")
            self.assertEqual(drain(lines), [])
            self.assertEqual([n for n, _ in seen], ["paused", "bwait", "resumed"])
            self.assertEqual(seen[0][1], {"slot": 0, "cause": "memory", "bytes": 4096})
            self.assertEqual(seen[1][1], {"slot": 0, "reason": "game"})
            self.assertEqual(seen[2][1], {"slot": 0, "paused_ms": 250})

        with fake_engine(FE_PAUSE=1) as proc:                     # no hook: the control queue's
            client, lines, _ = frame_client(proc)
            client.send_message("quit")
            got = drain(lines)
            self.assertEqual([n for n, _ in got], ["paused", "bwait", "resumed"])


class Cancel(unittest.TestCase):
    def test_cancel_ends_the_request_in_flight(self):
        with fake_engine() as proc:
            client, lines, _ = frame_client(proc)
            client.cancel()                                       # the stop frame
            client.send_message("quit")
            got = drain(lines)
            self.assertEqual([n for n, _ in got], ["done"])
            self.assertEqual(got[0][1]["finish"], "cancel")

    def test_cancel_slot_ends_one_slots_request(self):
        with fake_engine() as proc:
            client, lines, _ = frame_client(proc)
            client.cancel_slot(2)                                 # the bstop frame for slot 2
            client.send_message("quit")
            got = drain(lines)
            self.assertEqual([n for n, _ in got], ["bdone"])
            self.assertEqual(got[0][1]["slot"], 2)
            self.assertEqual(got[0][1]["finish"], "cancel")


class KeepAlive(unittest.TestCase):
    def test_quiet_s_ages_with_the_silence(self):
        client = EngineClient()
        self.assertLess(client.quiet_s(), 0.5)                    # just made: not quiet yet
        client.last_heard = time.monotonic() - 3.0
        self.assertGreaterEqual(client.quiet_s(), 2.5)

    def test_heartbeat_due_is_the_loops_beat(self):
        client = EngineClient()
        beat = time.monotonic()
        self.assertFalse(client.heartbeat_due(beat))              # just beat: not due
        self.assertTrue(client.heartbeat_due(beat - 11.0))        # older than the 10 s: due
        self.assertTrue(client.heartbeat_due(time.monotonic() - 0.05, interval=0.01))


class ReconnectLadder(unittest.TestCase):
    def test_it_retries_a_dead_start_then_succeeds(self):
        client = EngineClient()
        calls = []

        def start():
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("the engine died before READY")

        client.reconnect(start, tries=3, retry_s=0.0)
        self.assertEqual(len(calls), 3)

    def test_a_non_retryable_failure_ends_at_once(self):
        client = EngineClient()
        calls = []

        def start():
            calls.append(1)
            e = RuntimeError("the engine is still releasing GPU/RAM")
            e.stuck = True
            raise e

        with self.assertRaises(RuntimeError):
            client.reconnect(start, tries=3, retry_s=0.0, retryable=lambda e: not getattr(e, "stuck", False))
        self.assertEqual(len(calls), 1)                           # the second start never happened

    def test_the_last_failure_raises(self):
        client = EngineClient()
        calls = []

        def start():
            calls.append(1)
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            client.reconnect(start, tries=2, retry_s=0.0)
        self.assertEqual(len(calls), 2)

    def test_on_retry_runs_between_the_tries(self):
        client = EngineClient()
        seen = []

        def start():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            client.reconnect(start, tries=3, retry_s=0.0, on_retry=seen.append)
        self.assertEqual(seen, [0, 1])                            # between tries 0->1 and 1->2, not after the last

    def test_the_start_backoff_ladder(self):
        self.assertEqual(EngineClient.start_backoff_s(0), 2.0)    # the previous process's GPU queues go away
        self.assertEqual(EngineClient.start_backoff_s(1), 4.0)
        self.assertEqual(EngineClient.start_backoff_s(2), 8.0)


class TextHandshake(unittest.TestCase):
    """QE's _ready_pump's shape at the client level (the text mode's handshake, wait_ready / _ready_reader):
    the lines up to READY, the INFO facts, the session notes, the on_line hook the shared server's start-up
    VRAM capture rides, and the timeout and eof ends - driven directly (review N1: the move's most
    behaviour-critical half had no unit test of its own)."""

    class Proc:
        def __init__(self, lines):
            self.stdout = iter(lines)
            self.stdin = io.StringIO()

    class LoadingProc:
        """stdout that never yields (an engine still loading): wait_ready must time out, not hang.  The
        reader thread blocks in __next__ until released, so a timed-out start leaves no thread behind."""

        def __init__(self):
            self._gate = threading.Event()
            self.stdout = self
            self.stdin = io.StringIO()

        def __iter__(self):
            return self

        def __next__(self):
            self._gate.wait()
            raise StopIteration

        def release(self):
            self._gate.set()

    def test_ready_returns_the_context_and_the_capability_words(self):
        client = EngineClient(proc=self.Proc(["INFO kv=12672\n", "READY 4096 stop keepread\n"]), mode="text")
        facts = {}
        status, ctx, words = client.wait_ready(timeout=5, on_info=lambda k, v: facts.__setitem__(k, v))
        self.assertEqual(status, "ready")
        self.assertEqual(ctx, 4096)
        self.assertEqual(words, ("stop", "keepread"))
        self.assertEqual(facts, {"kv": "12672"})                    # the INFO fact before READY, as a string

    def test_a_session_note_is_shown_and_kept_never_an_answer(self):
        client = EngineClient(proc=self.Proc(["INFO sess_json=x\n", "READY 4096 stop\n"]), mode="text")
        notes, facts = [], []
        status, ctx, words = client.wait_ready(timeout=5, on_info=lambda k, v: facts.append((k, v)),
                                               on_note=lambda line: (notes.append(line), True)[1])
        self.assertEqual(status, "ready")
        self.assertEqual(notes, ["INFO sess_json=x\n"])             # the note went to on_note ...
        self.assertEqual(facts, [])                                 # ... never parsed as an INFO fact

    def test_on_line_sees_every_forwarded_line_up_to_ready(self):
        # the F1b hook: the shared server's QfnEngine diverts the engine's start-up `VRAM dev=` lines through it
        client = EngineClient(proc=self.Proc(["VRAM dev=0 total=1\n", "INFO kv=1\n", "READY 4096 stop\n"]),
                              mode="text")
        seen = []
        status, ctx, words = client.wait_ready(timeout=5, on_line=seen.append)
        self.assertEqual(status, "ready")
        self.assertEqual(seen, ["VRAM dev=0 total=1\n", "INFO kv=1\n", "READY 4096 stop\n"])

    def test_a_still_loading_engine_times_out(self):
        proc = self.LoadingProc()
        client = EngineClient(proc=proc, mode="text")
        try:
            self.assertEqual(client.wait_ready(timeout=0.2), ("timeout", 0, ()))
        finally:
            proc.release()                                          # the blocked reader thread ends with the test

    def test_output_that_closes_before_ready_is_an_eof(self):
        client = EngineClient(proc=self.Proc([]), mode="text")      # the engine ended before it said READY
        self.assertEqual(client.wait_ready(timeout=5), ("eof", 0, ()))


class TextModeReader(unittest.TestCase):
    """QE's _pump's shape at the client level: the lines, the slot queues, the fatal line, the end."""

    class Proc:
        def __init__(self, lines):
            self.stdout = iter(lines)
            self.stdin = io.StringIO()
            self.killed = False

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.killed = True

    def test_the_end_of_the_stream_publishes_none_everywhere(self):
        client = EngineClient(proc=self.Proc(["T 5\n"]), mode="text")
        lines, slots = queue.Queue(), [queue.Queue(), queue.Queue()]
        client.read_lines(lines, slots)
        self.assertEqual(lines.get(timeout=5), "T 5\n")
        self.assertIsNone(lines.get(timeout=5))
        for q in slots:
            self.assertIsNone(q.get(timeout=5))
        self.assertTrue(client.ended)

    def test_an_on_line_hook_keeps_its_lines_off_the_control_queue(self):
        client = EngineClient(proc=self.Proc(["INFO x=1\n", "T 5\n"]), mode="text")
        lines, kept = queue.Queue(), []

        def on_line(line):
            if line.startswith("INFO "):
                kept.append(line)
                return True
            return False

        client.read_lines(lines, [], on_line=on_line)
        self.assertEqual(kept, ["INFO x=1\n"])
        self.assertEqual(lines.get(timeout=5), "T 5\n")
        self.assertIsNone(lines.get(timeout=5))

    def test_a_fatal_line_ends_the_stream_at_once(self):
        proc = self.Proc(["ERR verify: timed out at layer 5\n", "DONE 9 9 1.0 1.0 stop\n"])
        client = EngineClient(proc=proc, mode="text")
        lines, slots = queue.Queue(), [queue.Queue()]
        eof = []
        client.read_lines(lines, slots,
                          fatal_line=lambda l: l.startswith("ERR verify: timed out at layer "),
                          on_fatal=lambda l, p: None,
                          on_eof=lambda l, p: eof.append(l))
        self.assertEqual(drain(lines), [])                        # the stream's only item is its end: the fatal
        self.assertEqual(len(eof), 1)                             #  line and the trailing DONE never arrive
        self.assertTrue(eof[0].startswith("ERR verify"))
        for q in slots:
            self.assertIsNone(q.get(timeout=5))

    def test_the_last_err_line_is_remembered(self):
        client = EngineClient(proc=self.Proc(["ERR it failed\n"]), mode="text")
        lines = queue.Queue()
        client.read_lines(lines, [])
        self.assertEqual(client.last_err, "it failed")
        self.assertEqual(lines.get(timeout=5), "ERR it failed\n")
        self.assertIsNone(lines.get(timeout=5))


class Sending(unittest.TestCase):
    def test_send_writes_a_line_under_the_lock(self):
        buf = io.StringIO()
        client = EngineClient(proc=SimpleNamespace(stdin=buf), mode="text")
        client.send("GEN 8 1,2,3")
        self.assertEqual(buf.getvalue(), "GEN 8 1,2,3\n")

    def test_send_message_encodes_a_frame(self):
        buf = io.BytesIO()
        client = EngineClient(proc=SimpleNamespace(stdin=buf), mode="frame")
        client.send_message("gen", {"max_new": 8, "tokens": [1, 2, 3]})
        name, fields = wire.decode_frame(buf.getvalue())
        self.assertEqual(name, "gen")
        self.assertEqual(fields["max_new"], 8)
        self.assertEqual(fields["tokens"], [1, 2, 3])

    def test_a_gone_pipe_is_engine_gone(self):
        client = EngineClient(proc=SimpleNamespace(stdin=None), mode="text")
        with self.assertRaises(EngineGone):
            client.send("GEN 8")

    def test_no_process_is_engine_gone(self):
        client = EngineClient(proc=None, mode="text")
        with self.assertRaises(EngineGone):
            client.send("GEN 8")


if __name__ == "__main__":
    unittest.main()