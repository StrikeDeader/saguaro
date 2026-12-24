"""serve/engine_client.py - EngineClient: one engine process's connection (PLAN-p5-engine-client,
PLAN-migration P5 item 3; ref/ARCH-saguaro.md section 1's wire 3, D-006; the serve-side half of the
serve/driver target of ref/ARCH-saguaro.md's ownership table).

One class owns everything that flows between the server and one engine process:
  * the handshake - text mode: the engine's first lines up to READY (today's engines); frame mode:
    the two-stage hello / hello_ack (serve/wire/handshake.py, D-006), a proto or schema_hash
    mismatch refusing the load with ONE line carrying BOTH values (ERR-12);
  * sending requests - under the one write lock, so several request threads do not interleave;
  * the engine->server frame stream - one reader thread: TOKEN frames (token / batch_token) on the
    hot path, the error frames (err / fatal), the paused / resumed lifecycle (paused / resumed /
    bwait - P5 item 10, the interim line protocol's BPAUSE/BRESUME/BWAIT as wire-3 frames) and every
    other event;
  * cancel - STOP / BSTOP (text) or the stop / bstop frames (wire 3);
  * keep-alive - the engine's last-heard clock (quiet_s) and the request loop's 10 s heartbeat
    (heartbeat_due, ARCH 1.2: the heartbeat carries the wait reason);
  * reconnect/backoff - the retry ladder after a death (reconnect) and the transient-start ladder's
    waits (start_backoff_s).

Extracted from serve/qfn_engine.py (QE): the lines it replaces are named per method below, and the
serve suite stays green - QE drives the text mode (the interim line protocol, ARCH 1.2) exactly as
before; nothing the user sees changes.  Frame mode is wire 3 (length-prefixed frames from the
generated codecs, serve/wire): nothing switches the engine side to it until the engines carry it
(P5 item 3 is the serve side's client, not the engine's), and serve/test_engine_client.py drives it
over a fake engine that speaks wire 3 (serve/fake_wire_engine.py).

A bad frame fails loudly (WireError / WireError's family): there is no resynchronisation - the
protocol fd pair is rebuilt (ARCH 1, "Protocol fd").
"""
from __future__ import annotations

import functools
import queue
import struct
import subprocess
import threading
import time

from serve import wire
from serve.wire import handshake as handshake_lib

__all__ = ["EngineClient", "EngineGone"]


class EngineGone(RuntimeError):
    """The engine's stdin is gone: a restart's close() took the process, or a stop/close shut stdin
    under this request (PLAN-shutdown-inflight - the ValueError used to reach the client as a 400 "I/O
    operation on closed file").  A death the server's stop_why words, never a 400: QE's _send wraps
    it into its EngineDied with the engine's exit code."""


def _read_exact(stream, n: int) -> bytes:
    """n bytes from a binary stream; EOFError when the pipe closed mid-read."""
    out = b""
    while len(out) < n:
        chunk = stream.read(n - len(out))
        if not chunk:
            raise EOFError("the pipe closed mid-frame")
        out += chunk
    return out


def _read_frame(stream) -> bytes:
    """One wire-3 frame (u32 length | kind | header | payload) from a binary stream."""
    head = _read_exact(stream, 4)
    (length,) = struct.unpack("<I", head)
    if length > wire.MAX_FRAME:
        raise wire.WireError(f"frame: length {length} over the cap")
    return head + (_read_exact(stream, length) if length else b"")


class EngineClient:
    """One engine process's connection.  `mode` picks the protocol: "text" - the interim line
    protocol (ARCH 1.2) the live engines speak today (lines in, lines out; QE's StrataEngine drives
    it), or "frame" - wire 3 (D-006): length-prefixed frames from the generated codecs (serve/wire)
    and the two-stage hello / hello_ack handshake.  The process is the caller's (QE spawns it and
    keeps its spawn spec for the restart); the client owns the pipes' traffic from there on."""

    HEARTBEAT_S = 10.0   # the request loop's heartbeat (QE's _control beat): the keep-alive's cadence

    def __init__(self, proc=None, mode: str = "text", log=None, fatal_exit_s: float = 0.0):
        self.proc = proc                 # the engine process (the caller's; None once it is gone)
        self.mode = mode                 # "text" (the interim line protocol) | "frame" (wire 3)
        self.log = log                   # the engine's log handle (the text mode's ERR lines go to it)
        self.fatal_exit_s = fatal_exit_s # the fatal line's self-exit grace (QE's ENGINE_FATAL_EXIT_S)
        self.wlock = threading.Lock()    # stdin writes from several request threads
        self.ended = True                # the stream ended (EOF, a fatal line, or a bad frame)
        self.last_err = None             # the stream's last ERR words (why the engine exited)
        self.reader = None               # the reader thread (open())
        self.ready_reader = None         # the handshake's reader (wait_ready()); the caller's failure
                                          #  path ends it and waits for it (QE's __init__)
        self.lines = None                # the control stream's queue (open()'s; read_lines' argument)
        self.slot_queues = []            # the batch slots' own queues (open()'s)
        self.last_heard = time.monotonic()   # keep-alive: when the engine last said something

    # ---- the handshake --------------------------------------------------------------------------------

    def wait_ready(self, timeout=None, on_info=None, on_note=None, on_line=None):
        """The text mode's handshake: the engine's first lines up to READY, on a reader of their own
        (one reader at a time: after READY the steady reader takes the stream).  `on_info(key, value)`
        sees every INFO fact before READY; `on_note(line)` a line the engine's session notes own
        (shown and kept, never an answer - QE's _session_note); `on_line(line)` every line the
        handshake forwards (after the session-note filter, before the INFO facts and READY itself):
        the caller's own pre-READY lines - the shared server's QfnEngine diverts the engine's
        start-up `VRAM dev=` lines to its Monitor's map through it (serve/server.py; the base's
        _ready_pump seam, on the handshake).  Returns ("ready", max_context, words)
        when READY came (the words are its capability words), ("timeout", 0, ()) when it did not
        within `timeout`, ("eof", 0, ()) when the engine's output closed first.  The ready reader
        stays reachable (`ready_reader`) for the caller's failure path (a start that ends it, then
        waits for it - QE's __init__).  (QE's __init__'s READY read + _ready_pump, moved.)"""
        out: queue.Queue = queue.Queue()
        reader = threading.Thread(target=self._ready_reader, args=(out, on_note), daemon=True)
        self.ready_reader = reader
        reader.start()
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                return "timeout", 0, ()
            try:
                line = out.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                return "eof", 0, ()
            if on_line is not None:
                on_line(line)
            if line.startswith("INFO "):
                if on_info is not None:
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        on_info(k, v)
            if line.startswith("READY"):
                f = line.split()
                return "ready", int(f[1]), tuple(f[2:])

    def _ready_reader(self, out: queue.Queue, note=None) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output
        closed first.  (QE's _ready_pump, moved.)"""
        proc = self.proc
        done = False
        try:
            for line in proc.stdout:
                if note is not None and line.startswith("INFO ") and note(line):
                    continue                            # a session note: shown and kept, never an answer
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def handshake(self, settings=None) -> dict:
        """The frame mode's handshake - the two stages (D-006, serve/wire/handshake.py): read the
        engine's hello frame (check_engine_hello: a proto or schema_hash mismatch refuses the load
        with ONE line carrying BOTH values - ERR-12), answer hello_ack with the settings resolved
        for this engine, and return the engine's announcement (family, version, build_stamp, caps).
        A refused handshake fails as loudly as a bad frame (HandshakeError, a WireError): the pipe
        pair is rebuilt, never resynchronised (ARCH 1, "Protocol fd")."""
        hello = handshake_lib.check_engine_hello(_read_frame(self.proc.stdout))
        self._write(handshake_lib.hello_ack(settings or {}))
        return hello

    # ---- the stream -----------------------------------------------------------------------------------

    def open(self, lines=None, slot_queues=(), on_line=None, fatal_line=None, on_eof=None,
             on_fatal=None, fatal_exit_s=0.0, on_message=None):
        """Start the reader thread for this connection's stream (text mode: the engine's lines,
        QE's _pump; frame mode: the wire-3 frames).  One reader at a time: after wait_ready()'s
        handshake reader has ended, this is the only one on the stream.  Returns the thread (the
        caller's `pump`: close() joins it before the pipes go)."""
        self.lines = lines if lines is not None else self.lines
        self.slot_queues = list(slot_queues)
        if self.mode == "frame":
            target = functools.partial(self.read_frames, lines=self.lines,
                                       slot_queues=self.slot_queues, on_message=on_message)
        else:
            target = functools.partial(self.read_lines, self.lines, self.slot_queues,
                                       on_line=on_line, fatal_line=fatal_line, on_eof=on_eof,
                                       on_fatal=on_fatal, fatal_exit_s=fatal_exit_s)
        self.reader = threading.Thread(target=target, daemon=True)
        self.reader.start()
        return self.reader

    def read_lines(self, lines, slot_queues=(), on_line=None, fatal_line=None, on_eof=None,
                   on_fatal=None, fatal_exit_s=0.0):
        """The text mode's reader (QE's _pump, moved - P5 item 3): the engine's stdout lines on one
        thread.  Each line goes to `on_line` (the engine's dispatch: the session notes, the INFO
        facts, the telemetry samples, a slot's own lines); a line it does not keep belongs to the
        request on the control lines.  A fatal line (`fatal_line`, the engine's #267 words) ends the
        stream at once: EOF is published, never the trailing DONE (P124s - the engine that announced
        its own end is left to end itself).  The end of the stream: `on_eof(line, proc)` marks the
        engine (its last ERR line is why it exited, though no request may read it - #997 #890), the
        control queue and every slot queue get None, and a fatal engine gets its self-exit grace
        (`fatal_exit_s`), then the kill that remains for one that will not leave (an older build ends
        -9 as before, but after its requests have already ended on the EOF)."""
        proc = self.proc
        line = None
        fatal = False
        for line in proc.stdout:
            self.last_heard = time.monotonic()
            if on_line is not None and on_line(line):
                continue
            if fatal_line is not None and fatal_line(line):
                if on_fatal is not None:
                    on_fatal(line, proc)
                fatal = True
                break                           # publish EOF, never the trailing DONE
            lines.put(line)
        if on_eof is not None:
            on_eof(line, proc)
        self.ended = True
        if line is not None and line.startswith("ERR"):
            self.last_err = line[4:].strip()
        lines.put(None)
        for q in slot_queues:
            q.put(None)
        if fatal:
            try:
                proc.wait(timeout=fatal_exit_s)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                try:
                    proc.kill()           # the engine ignores SIGTERM in --serve
                except OSError:
                    pass

    def read_frames(self, lines=None, slot_queues=(), on_message=None):
        """The frame mode's reader: wire-3 frames from the engine, decoded by the generated codec
        (serve/wire).  The stream's categories (ref/ARCH-saguaro.md section 1's events):
          * TOKEN frames (`token`, `batch_token`) - the hot path: the control queue, or the slot
            queue when the frame carries a slot (`batch_token`'s flags);
          * the error frames - `err` ends the request (it rides the control queue, as an ERR line
            does in text mode), `fatal` ends the engine (the stream ends, as a fatal line does);
          * the paused / resumed lifecycle - `paused` / `resumed` / `bwait` (kinds 71-73, P5 item 10:
            the interim line protocol's BPAUSE/BRESUME/BWAIT, ARCH 1.2) ride this same dispatch by
            name, like every other event; the server treats them as heartbeats with their reason
            (SCHED-11) and the slot stays reserved until its `bdone`;
          * every other event (`done`, `bdone`, `pp`, `rhb`, ...) - `on_message(name, fields)`
            (True: the engine keeps it), else the control queue.
        A bad frame fails loudly (WireError): the stream ends as a dead one and the pipe pair is
        rebuilt - there is no resynchronisation (ARCH 1, "Protocol fd")."""
        lines = self.lines if lines is None else lines
        proc = self.proc
        while True:
            try:
                frame = _read_frame(proc.stdout)
            except (EOFError, OSError, ValueError):
                break                               # the engine ended: EOF, as in text mode
            except wire.WireError as e:             # a bad length or an unknown kind: loud
                self.last_err = f"wire error: {e}"
                break
            try:
                name, fields = wire.decode_frame(frame)
            except wire.WireError as e:
                self.last_err = f"wire error: {e}"
                break
            self.last_heard = time.monotonic()
            if name in ("token", "batch_token"):
                slot = fields.get("flags") if name == "batch_token" else None
                if slot is not None and 0 <= slot < len(slot_queues):
                    slot_queues[slot].put((name, fields))
                else:
                    lines.put((name, fields))
            elif name == "fatal":
                self.ended = True
                self.last_err = fields.get("msg")
                break
            elif name == "err":
                lines.put((name, fields))
            elif on_message is not None and on_message(name, fields):
                continue
            else:
                lines.put((name, fields))
        self.ended = True
        if lines is not None:
            lines.put(None)
        for q in slot_queues:
            q.put(None)

    # ---- sending -------------------------------------------------------------------------------------

    def send(self, text: str) -> None:
        """One request line to the engine (QE's _send, moved): under the one write lock.  A pipe
        that is gone - a restart's close() took the process, or a stop/close shut stdin under this
        request (PLAN-shutdown-inflight) - is EngineGone: the server's stop_why words it, never
        a 400."""
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):
            raise EngineGone("the engine's stdin is gone") from None

    def send_message(self, name: str, fields: dict | None = None) -> None:
        """One wire-3 frame to the engine (frame mode): the generated codec's encode() over the same
        write lock.  A field set the codec refuses is WireError - loud, like every wire failure."""
        self._write(wire.encode(name, dict(fields or {})))

    def _write(self, data: bytes) -> None:
        try:
            with self.wlock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):
            raise EngineGone("the engine's stdin is gone") from None

    def cancel(self) -> None:
        """Cancel the request in flight (text: the STOP line, QE's _control's send; frame: the stop
        frame - the engine answers with its done, as an ERR line's request ends on its ERR)."""
        if self.mode == "frame":
            self.send_message("stop")
        else:
            self.send("STOP")

    def cancel_slot(self, slot: int) -> None:
        """Cancel one batch slot's request (text: BSTOP <slot>, QE's _release_slot_when_done's send;
        frame: the bstop frame - the engine answers bdone, or bra 0 cancel kept=<n>)."""
        if self.mode == "frame":
            self.send_message("bstop", {"slot": slot})
        else:
            self.send(f"BSTOP {slot}")

    # ---- keep-alive -----------------------------------------------------------------------------------

    def quiet_s(self) -> float:
        """How long the engine has been quiet - its last line or frame's age (the connection's
        keep-alive reading; a frozen engine's silence is what the server's EngineSilent waits for)."""
        return max(0.0, time.monotonic() - self.last_heard)

    def heartbeat_due(self, beat: float, interval: float | None = None) -> bool:
        """The request loop's keep-alive (QE's beat: _control, _take_control, _leave_slot,
        _admission_wait x2 and generate): True when `beat` - the last heartbeat the loop yielded -
        is older than `interval` seconds (the loop yields one and resets the beat).  The 10 s
        default is the engine's own wait cadence (ARCH 1.2: the heartbeat carries the wait reason)."""
        return time.monotonic() - beat >= (self.HEARTBEAT_S if interval is None else interval)

    # ---- reconnect / backoff ---------------------------------------------------------------------------

    def reconnect(self, start, tries: int = 3, retry_s: float = 15.0, on_retry=None, retryable=None):
        """The reconnect ladder after the connection died (QE's restart's loop, moved): the caller
        ends the old process first (QE's restart closes it), then `start()` starts the engine again.
        A start that fails is tried again - a dead engine's VRAM can take a while to come back,
        notably on ROCm (PR #637) - waiting `retry_s` between the tries (`on_retry(i)` between
        them).  `retryable(e)`: whether a failed start is tried again at all (QE's restart: an
        engine still holding the GPU - a marked EngineStuck - ends the restart at once).  The last
        failure raises: what the ladder cannot restore (the last known context) stays the caller's."""
        for i in range(tries):
            try:
                start()
                return
            except RuntimeError as e:
                if retryable is not None and not retryable(e):
                    raise
                if i >= tries - 1:
                    raise
                if on_retry is not None:
                    on_retry(i)
                time.sleep(retry_s)

    @staticmethod
    def start_backoff_s(attempt: int, base: float = 2.0) -> float:
        """The transient-start ladder's wait (QE's __init__ retry, moved): 2, 4, 8 s - the previous
        process's GPU queues go away."""
        return base * (2 ** attempt)