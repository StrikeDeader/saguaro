"""serve/legacy_driver.py - LegacyDriver: the server-side driver of the engines not yet ported to wire 3
(PLAN-migration P5 item 7; ref/ARCH-saguaro.md section 0's driver/EngineClient and 1.1's ownership table).

DS4, GLM, IK2, HY4 and MM3 keep running on their current stdin/stdout protocol - unchanged, no engine
source changes here.  LegacyDriver is the same server-side interface over those engines that EngineClient
(P5 item 3, in review on saguaro/q1-p5-engine-client - read for the interface, not depended on: this tree
has no serve/engine_client.py) is over a wire-3 engine: requests in, tokens/usage/errors out, mapped onto
wire-3 frames - the events wire/schema.toml defines, in the shape serve/wire's decode_frame yields - and
the one error envelope (serve/errors.py).  The server's request path is identical for both drivers from
the handler's side: a driver presents generate(), the Engine protocol serve/server.py:348's Service.run
consumes (token ids, None heartbeats, the end as an error), and the events behind it carry the wire-3
names, so the handler does not know which engine speaks behind it.

The mapping (wire/schema.toml's `line` notes are the text forms this reads):
  * a request is the gen / geni message: the GEN / GENI line with the sampling keys between max_new and
    the ids (StrataEngine.sampling_keys' spelling, the core sampler keys);
  * a token is the token message: `T <id>` -> ("token", {req, tokens, flags});
  * usage is the done message: `DONE ...` -> ("done", {produced, prompt, prompt_ms, decode_ms, finish, ...});
  * an error is the err message: `ERR <msg>` -> ("err", {msg}).

The failures carry the closed set's kind, so errors.from_exception() - the one conversion - answers them
with the one envelope: an ERR mid-request is ERR-9 (engine_fault, the stream's error event, the answer
today's StreamJob gives one); a crash before any output is ERR-7 (model_loading, retryable - nothing was
lost, the next request restarts the engine); a crash after output started is ERR-9.

What the mapping does not say:
  * ranks (P5 item 4) do not reach a legacy engine: requests degrade to arrival order - a request keeps
    the place it arrived in whatever its rank - and the log says the engine has no rank support once per
    connection, not once per request;
  * the paused / resumed lifecycle is absent: a legacy engine has no wire-3 paused{cause,bytes} /
    resumed{ms} (P3's interim BPAUSE lines are QFN's, not these engines'), so the driver maps none, and a
    cancel ends the request with STOP - the pause/keep slice is the service's fair-decode, which the
    wire-3 seam carries differently;
  * LP (logprobs) has no wire-3 message (the schema carries none): an LP line rides the caller's on_line
    hook, as every line the mapping does not name (a engine's own stats lines, NOTE / VRAM / END the
    reader takes itself).

EngineClient fails a bad frame loudly and rebuilds the pipe pair (ARCH 1, "Protocol fd"); the line
protocol has no frames to break - a line nothing maps is dropped, exactly as today's StrataEngine.generate
drops what it does not read.  One driver owns one connection: a restart makes a new one (EngineClient's
model - the process is the caller's, the driver owns the pipes' traffic from there on).
"""
from __future__ import annotations

import functools
import queue
import subprocess
import threading
import time

from serve import errors
from serve import gpu_map

__all__ = ["LegacyDriver", "EngineGone", "EngineErr", "LegacyDied", "map_line"]


class EngineGone(RuntimeError):
    """The engine's stdin is gone: a restart's close() took the process, or a stop/close shut stdin under this
    request (PLAN-shutdown-inflight).  A death the server's stop_why words, never a 400.  (EngineClient's,
    same name and cause - the two drivers meet at the seam with the same words.)"""


class EngineErr(ValueError):
    """The engine answered ERR: the request ends on the engine's words, and the closed set's kind is ERR-9
    (engine_fault) - the stream's error event, the same answer today's StreamJob gives an engine failure
    after the stream started.  A ValueError, as the bare ValueError today's generate() raises for an ERR."""
    kind = errors.ENGINE_FAULT


class LegacyDied(RuntimeError):
    """The engine ended mid-request (its output closed, or a write found it gone).  The kind says what the
    client may do: ERR-9 engine_fault once output started (the answer is lost; the next request restarts
    the engine), ERR-7 model_loading before it (nothing was lost; retryable - the next request starts the
    engine again)."""

    def __init__(self, msg: str, started: bool = False):
        super().__init__(msg)
        self.started = started
        self.kind = errors.ENGINE_FAULT if started else errors.MODEL_LOADING


def map_line(line: str, multi: bool = False):
    """One engine line as its wire-3 message - (name, fields), the shape serve/wire's decode_frame yields -
    or None for a line the schema does not name.  wire/schema.toml's `line` notes are the text forms this
    reads; `multi` is the engine's READY multi=<n> shape, where the rid-tagged lines (T / PP / DONE / ERR /
    RESUME, and RHB's rid= key) carry the request's id first and the token / rhb events name it (req / rid).
    Paused / resumed are absent: no legacy line maps to them (P3's BPAUSE lines are QFN's)."""
    f = line.split()
    if not f:
        return None
    head, rest = f[0], f[1:]
    rid = 0
    if multi and rest and rest[0].isdigit() and head in ("T", "LP", "PP", "DONE", "ERR", "RESUME"):
        rid = int(rest[0])
        rest = rest[1:]
    if head == "T" and len(rest) == 1 and rest[0].lstrip("-").isdigit():
        return "token", {"req": rid, "tokens": [int(rest[0])], "flags": 0}
    if head == "ERR":
        return "err", {"msg": " ".join(rest)}
    if head == "DONE" and len(rest) >= 5:
        try:
            fields = {"produced": int(rest[0]), "prompt": int(rest[1]), "prompt_ms": float(rest[2]),
                      "decode_ms": float(rest[3]), "finish": rest[4]}
        except ValueError:
            return None
        if len(rest) >= 8:                                   # (the conversation cache's fields, engine 0.1.3+)
            try:
                fields.update(draft_accepted=int(rest[5]), draft_offered=int(rest[6]), resume=int(rest[7]))
            except ValueError:
                pass
        if len(rest) >= 10:                                  # (the decode hit rate's fields)
            try:
                fields.update(hits=int(rest[8]), lookups=int(rest[9]))
            except ValueError:
                pass
        return "done", fields
    if head == "PP":
        try:
            fields = {"done": int(rest[0]), "total": int(rest[1]), "ms": float(rest[2])}
        except (IndexError, ValueError):
            return None
        if len(rest) >= 4:
            try:
                fields["rate"] = float(rest[3])
            except ValueError:
                pass
        for kv in rest[4:]:
            k, eq, v = kv.partition("=")
            if not eq or not k:
                continue
            fields[k] = _kv_value(v)
        return "pp", fields
    if head == "RESUME" and rest and rest[-1].isdigit():
        return "resume", {"reused": int(rest[-1])}
    if head == "RHB":
        fields = {}
        for kv in line.split()[1:]:
            k, eq, v = kv.partition("=")
            if not eq or not k:
                continue
            if k == "pass":
                pi, slash, pn = v.partition("/")
                if pi.lstrip("-").isdigit() and slash and pn.isdigit():
                    fields["pass_i"], fields["pass_n"] = int(pi), int(pn)
                continue
            fields[k] = _kv_value(v)
        return "rhb", fields
    if head == "STAT":
        fields = {}
        for kv in rest:
            k, eq, v = kv.partition("=")
            if not eq or not k:
                continue
            fields[k] = _kv_value(v)
        return "stat", fields
    if head == "INFO":
        entries = {}
        for kv in rest:
            k, eq, v = kv.partition("=")
            if not eq or not k:
                continue                     # (a sentence after INFO is not facts: saguaro-ik2's spelling)
            entries[k] = _kv_value(v)
        return "info", {"entries": entries}
    if head == "BIDLE" and len(rest) == 1 and rest[0].lstrip("-").isdigit():
        return "bidle", {"slot": int(rest[0])}
    return None


def _is_float(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def _kv_value(v: str):
    """A k=v line's value as the schema's kv type reads it: i64, else f64, else the string."""
    if v.lstrip("-").isdigit():
        return int(v)
    if _is_float(v):
        return float(v)
    return v


class LegacyDriver:
    """One legacy engine's connection, on today's protocol (the interim line protocol, ARCH 1.2 - the only
    mode a legacy engine speaks).  The surface is EngineClient's (the in-review branch's, same names and
    shapes): wait_ready (the handshake), open / read_lines (the stream), send / request / cancel /
    cancel_slot (sending), quiet_s / heartbeat_due (the keep-alive), reconnect / start_backoff_s (the
    backoff) - and, for the handler's request path, generate() (the Engine protocol).  The events behind
    them are wire-3 frames (map_line), so a consumer of either driver reads the same names."""

    HEARTBEAT_S = 10.0        # the request loop's heartbeat (EngineClient's cadence; ARCH 1.2)
    ERR_DONE_S = 0.5          # how long the DONE an engine may print after an ERR may take (StrataEngine's)
    serves_ranks = False      # the engine admits none by rank: P5 item 4's ranks do not reach a legacy engine

    def __init__(self, proc, log=None, fatal_exit_s: float = 0.0):
        self.proc = proc                  # the engine process (the caller's; it spawns and restarts it)
        self.mode = "text"                # the interim line protocol - EngineClient's word for this engine's
        self.log = log                    # the engine's log handle (the NOTE / END lines go to stdout, as today)
        self.fatal_exit_s = fatal_exit_s  # a fatal line's self-exit grace, then the kill that remains
        self.wlock = threading.Lock()     # stdin writes from several request threads
        self.ended = False                # the engine's output closed (EOF, an END line, or a fatal line)
        self.last_err = None              # the stream's last ERR words (why the engine exited)
        self.reader = None                # the stream's reader thread (open())
        self.ready_reader = None          # the handshake's reader (wait_ready()); the caller's failure path ends it
        self.lines = queue.Queue()        # the control stream's queue of (name, fields) events (open()'s)
        self.slot_queues = []             # the batch slots' own queues (open()'s; the maya engines have none)
        self.last_heard = time.monotonic()   # keep-alive: when the engine last said something
        self.max_context = 0              # READY <max_context> (wait_ready)
        self.can_stop = False             # READY ... stop: the engine honours a STOP line mid-request
        self.can_pause = False            # READY ... pause (the words are the truth; the driver's cancel is a STOP)
        self.multi = 0                    # READY ... multi=<n>: n conversations at once (requests tagged rid=<id>)
        self.info = {}                    # INFO key=value facts (the Monitor's tab)
        self.vram = []                    # VRAM lines: what each part holds on its GPU (the Monitor's GPU map)
        self.last = {}                    # the finished request's done figures (its usage)
        self.stat = None                  # the last STAT sample (the Monitor's live counters)
        self.progress = None              # (done, total, reuse, ms) prompt progress from PP lines
        self.reused = None                # this request's RESUME figure (the read's continuation base)
        self.arrived = 0                  # the requests' arrival order (ranks degrade to it)
        self._arrived_lock = threading.Lock()
        self._routes: dict[int, queue.Queue] = {}    # multi: rid -> its events
        self._routes_lock = threading.Lock()
        self._rank_said = False           # the no-rank-support line is said once per connection, not per request
        self._rank_lock = threading.Lock()

    # ---- the handshake --------------------------------------------------------------------------------

    def wait_ready(self, timeout=None, on_info=None, on_line=None):
        """The handshake: the engine's first lines up to READY, on a reader of their own (one reader at a
        time: after READY the steady reader takes the stream - open()).  The INFO facts before READY go into
        self.info (and `on_info(key, value)`); NOTE lines are printed, as today; `on_line(line)` sees every
        line the handshake forwards.  Returns ("ready", max_context, words) when READY came (the words are
        its capability words - stop, pause, multi=<n>), ("timeout", 0, ()) when it did not within `timeout`,
        ("eof", 0, ()) when the engine's output closed first.  The ready reader stays reachable
        (`ready_reader`) for the caller's failure path (a start that ends it, then waits for it)."""
        out: queue.Queue = queue.Queue()
        reader = threading.Thread(target=self._ready_reader, args=(out,), daemon=True)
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
            if line.startswith("NOTE "):
                print("[saguaro] " + line[5:].strip(), flush=True)
            if line.startswith("INFO "):
                self._info_line(line)
                if on_info is not None:
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        on_info(k, v)
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_pause = "pause" in f[2:]
                self.multi = next((int(x[6:]) for x in f[2:]
                                   if x.startswith("multi=") and x[6:].isdigit()), 0)
                return "ready", self.max_context, tuple(f[2:])

    def _ready_reader(self, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed
        first.  (EngineClient._ready_reader's shape.)"""
        proc = self.proc
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):       # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def _info_line(self, line: str) -> None:
        for kv in line.split()[1:]:
            k, eq, v = kv.partition("=")
            if not eq or not k:
                continue                    # (a sentence after INFO is not facts: saguaro-ik2's spelling)
            self.info[k] = _kv_value(v)

    # ---- the stream -----------------------------------------------------------------------------------

    def open(self, lines=None, slot_queues=(), on_line=None, fatal_line=None, on_eof=None,
             on_fatal=None, fatal_exit_s=0.0):
        """Start the reader thread for this connection's stream: the engine's lines become (name, fields)
        events (map_line) on the queues.  One reader at a time: after wait_ready()'s handshake reader has
        ended, this is the only one on the stream.  Returns the thread (the caller's `pump`: a restart
        ends it with the process).  (EngineClient.open's shape.)"""
        self.lines = lines if lines is not None else self.lines
        self.slot_queues = list(slot_queues)
        target = functools.partial(self.read_lines, lines=self.lines, slot_queues=self.slot_queues,
                                   on_line=on_line, fatal_line=fatal_line, on_eof=on_eof,
                                   on_fatal=on_fatal, fatal_exit_s=fatal_exit_s)
        self.reader = threading.Thread(target=target, daemon=True)
        self.reader.start()
        return self.reader

    def read_lines(self, lines=None, slot_queues=(), on_line=None, fatal_line=None, on_eof=None,
                   on_fatal=None, fatal_exit_s=0.0):
        """The reader (EngineClient.read_lines's shape, the events of the mapping): the engine's stdout
        lines on one thread.  Each line goes to `on_line` first (the engine's dispatch: a caller's own
        pre-READY lines, an LP row, a stats line); a fatal line (`fatal_line`, the engine's #267 words)
        ends the stream at once - EOF is published, never the trailing DONE.  The lines the mapping names
        become (name, fields) events on the control queue; in multi mode a rid-tagged line rides its
        request's own queue, and one for a request already gone is dropped (StrataEngine._route's rule:
        its answer is nobody's - an ERR still rides the control queue, as today's does).  VRAM / END / NOTE
        lines the driver takes itself (the Monitor's map, the ending, the kept conversations).  The end of
        the stream: `on_eof(line, proc)` marks the engine (its last ERR line is why it exited), the control
        queue and every route get None, and a fatal engine gets its self-exit grace (`fatal_exit_s`), then
        the kill that remains for one that will not leave."""
        proc = self.proc
        lines = self.lines if lines is None else lines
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
            if line.startswith("VRAM "):
                self._vram_line(line)
                continue
            if line.startswith("END "):
                print("[saguaro] " + line[4:].strip(), flush=True)
                self.ended = True               # (maya-ds4, ahead of a request's DONE: the engine ends once it is out)
                continue
            if line.startswith("NOTE "):
                print("[saguaro] " + line[5:].strip(), flush=True)
                continue
            ev = map_line(line, multi=bool(self.multi))
            if ev is None:
                continue                        # the engine's own lines (LP's logprobs, its stats): dropped
            name = ev[0]
            rid = self._route_rid(line)
            if rid:
                with self._routes_lock:
                    q = self._routes.get(rid)
                if q is not None:
                    q.put(ev)
                    continue
                if name in ("token", "pp", "done") or line.startswith("RHB "):
                    continue                    # a request already gone: dropped (StrataEngine._route)
            lines.put(ev)
        if on_eof is not None:
            on_eof(line, proc)
        self.ended = True
        if line is not None and line.startswith("ERR"):
            self.last_err = line[4:].strip()
        lines.put(None)
        with self._routes_lock:
            routes = list(self._routes.values())      # (a snapshot: a request ending may pop one meanwhile)
        for q in routes:
            q.put(None)
        for q in slot_queues:
            q.put(None)
        if fatal:
            try:
                proc.wait(timeout=fatal_exit_s)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                try:
                    proc.kill()               # the engine ignores SIGTERM in --serve
                except OSError:
                    pass

    def _route_rid(self, line: str) -> int:
        """The rid a rid-tagged line rides (multi mode only - StrataEngine._route runs `if self.multi`, and
        a solo line's first field is its token / figure, not a rid): the tagged line's first field, or
        RHB's rid= key; 0 for a line that carries none."""
        if not self.multi:
            return 0
        f = line.split()
        if len(f) >= 2 and f[0] in ("T", "LP", "PP", "DONE", "ERR", "RESUME") and f[1].isdigit():
            return int(f[1])
        if f and f[0] == "RHB":
            for kv in f[1:]:
                if kv.startswith("rid="):
                    try:
                        return int(kv[4:])
                    except ValueError:
                        return 0
        return 0

    def _vram_line(self, line: str) -> None:
        """A VRAM line after the start (the engine's periodic re-print of a card whose split moved): the
        Monitor's map of that GPU follows it (StrataEngine._vram_line, moved)."""
        part = gpu_map.parse(line)
        if part:
            part["at"] = time.monotonic()
            hit = [v for v in self.vram if v.get("dev") == part.get("dev")]
            if hit:
                self.vram = [part if v.get("dev") == part.get("dev") else v for v in self.vram]
            else:
                self.vram = self.vram + [part]

    # ---- sending -------------------------------------------------------------------------------------

    def send(self, text: str) -> None:
        """One line to the engine (EngineClient.send's shape): under the one write lock.  A pipe that is
        gone - a restart's close() took the process, or a stop/close shut stdin under this request - is
        EngineGone: the server's stop_why words it, never a 400."""
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):
            raise EngineGone("the engine's stdin is gone") from None

    def gen_line(self, max_new: int, sampling: dict | None = None, tokens=(), embeddings=None,
                 rid: int | None = None) -> str:
        """The request as today's GEN / GENI line - the wire-3 gen / geni message's text form
        (wire/schema.toml): the sampling keys between max_new and the ids (StrataEngine's spelling, the
        core sampler keys; the full table - penalties, think, tune, Turbo - stays the caller's until the
        seam lands), `rid=<id>` for a multi engine's request."""
        keys = self.sampling_keys(sampling or {}, rid)
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        return f"{head} {','.join(str(int(t)) for t in tokens)}"

    @staticmethod
    def sampling_keys(sampling: dict, rid: int | None = None) -> str:
        """` temperature=F top_p=F top_k=N min_p=F seed=N logprobs=N rid=<id>` between max_new and the ids
        (the engine's own spelling).  An absent temperature keeps the engine's default, which is greedy;
        `temperature=0` means the same thing, so it is not forwarded as a sampler key - and with it the
        sampled path's keys go too (only a config's top_p would take the engine's sampled path: not
        deterministic), as StrataEngine.sampling_keys rules."""
        keys = ""
        t = sampling.get("temperature")
        greedy = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0
        if greedy:
            keys = " temperature=0"
        elif isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        if not greedy:
            tp = sampling.get("top_p")
            if isinstance(tp, (int, float)) and float(tp) < 1.0:
                keys += f" top_p={float(tp)!r}"
            tk = sampling.get("top_k")
            if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
                keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
            mp = sampling.get("min_p")
            if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
                keys += f" min_p={float(mp)!r}"
            seed = sampling.get("seed")
            if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
                keys += f" seed={seed}"
        n = sampling.get("logprobs")
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            keys += f" logprobs={n}"
        if rid is not None:
            keys += f" rid={rid}"
        return keys

    def request(self, tokens, max_new: int, sampling: dict | None = None, embeddings=None,
                rid: int | None = None, rank=None) -> int:
        """One request to the engine: the gen / geni message in today's spelling, at its arrival place.
        Ranks degrade to arrival order - a legacy engine admits none by rank (P5 item 4's ranks do not
        reach it), so a request keeps the place it arrived in whatever its rank, and the log says the
        engine has no rank support once per connection, not once per request.  Returns the arrival number.
        A gone pipe is LegacyDied (ERR-7: nothing was lost, the next request starts the engine again)."""
        self._note_ranks(rank)
        with self._arrived_lock:
            self.arrived += 1
            n = self.arrived
        if rid is not None and self.multi:
            with self._routes_lock:
                self._routes[rid] = queue.Queue()
        line = self.gen_line(max_new, sampling, tokens, embeddings, rid)
        try:
            self.send(line)
        except EngineGone as e:
            if rid is not None:
                with self._routes_lock:
                    self._routes.pop(rid, None)        # (the request never went: its queue is nobody's)
            raise LegacyDied(str(e)) from None
        return n

    def _note_ranks(self, rank) -> None:
        if rank is None or self.serves_ranks or self._rank_said:
            return
        with self._rank_lock:
            if not self._rank_said:
                self._rank_said = True
                print("[saguaro] the engine has no rank support: its requests run in arrival order, "
                      "whatever rank they carry", flush=True)

    def cancel(self) -> None:
        """Cancel the request in flight: the STOP line (EngineClient.cancel's text mode).  Paused / resumed
        are absent - the legacy cancel is a STOP; the pause/keep slice is the service's fair-decode."""
        self.send("STOP")

    def cancel_slot(self, slot: int) -> None:
        """Cancel one batch slot's request: BSTOP <slot> (EngineClient.cancel_slot's text mode; the maya
        engines have no batch slots - QFN's driver carries them - but the seam's word is the same)."""
        self.send(f"BSTOP {slot}")

    # ---- the request path (the handler's side) ----------------------------------------------------------

    def generate(self, ids, max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 rank=None, rid: int | None = None):
        """The server's request path (the Engine protocol, serve/server.py:348 - Service.run's consumption,
        identical for any driver that presents this surface): yields token ids, and None as a heartbeat
        while the engine is quiet (the HTTP layer turns it into an SSE comment).  A DONE ends it - its
        figures in self.last, the request's usage; an ERR raises EngineErr (ERR-9); the engine's end raises
        LegacyDied (ERR-9 after output started, ERR-7 before).  A consumer that stops early (or `cancel`)
        makes the engine STOP, so it does not run to max_new, and the request drains to its DONE before
        the next one starts (one pipe, one request at a time)."""
        self.progress = None
        self.reused = None
        self.last = {}
        self.request(ids, max_new, sampling, embeddings=embeddings, rank=rank, rid=rid)
        src = self.lines
        if rid is not None and self.multi:
            with self._routes_lock:
                src = self._routes.get(rid, self.lines)
        done = False
        started = False
        try:
            while True:
                if self.ended and self._reader_done() and src.empty():
                    # (the engine is gone, its end was heard, and nothing is left queued: a request that
                    #  starts, or still waits, ends on it - the queues will never carry another event.  A
                    #  queued event is still read first: the token before the end it came with.)
                    raise LegacyDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})",
                                     started=started)
                try:
                    ev = src.get(timeout=self.HEARTBEAT_S)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    yield None                  # the heartbeat: the engine is alive and quiet (ARCH 1.2)
                    continue
                if ev is None:
                    raise LegacyDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})",
                                     started=started)
                name, fields = ev
                if name == "token":
                    if cancel.is_set():
                        return
                    t = fields["tokens"][0]
                    if t < 0:
                        raise ValueError(
                            f"the engine could not pick a token (it wrote the id {t}: its sampling failed - "
                            "the engine's log says why)")
                    started = True
                    yield t
                elif name == "pp":
                    self.progress = (fields.get("done", 0), fields.get("total", 0),
                                     fields.get("new_read", 0), fields.get("ms", 0.0))
                    if cancel.is_set():
                        return
                    yield None
                elif name == "rhb":
                    if cancel.is_set():
                        return
                    yield None
                elif name == "stat":
                    self.stat = fields
                elif name == "info":
                    self.info.update(fields.get("entries") or {})
                elif name == "resume":
                    self.reused = fields.get("reused")
                elif name == "done":
                    self.last = dict(fields)
                    done = True
                    return
                elif name == "err":
                    done = True
                    self._done_after_err(src)      # (maya-ds4 / maya-mm3 end the request with a DONE after it)
                    raise EngineErr(fields.get("msg") or "the engine said ERR")
        finally:
            if rid is not None:
                with self._routes_lock:
                    self._routes.pop(rid, None)
            if not done:
                self._drain(src)

    def _done_after_err(self, src=None) -> None:
        """After an ERR: take the DONE the engine may print after it (maya-ds4 / maya-mm3 end the request
        with one), so the next request does not read that stale DONE as its own end (it returned an empty
        answer).  STAT / info events meanwhile are taken; the wait ends at another event, at the engine's
        end or after ERR_DONE_S.  (StrataEngine._done_after_err, over the events.)"""
        src = self.lines if src is None else src
        end = time.monotonic() + self.ERR_DONE_S
        while True:
            try:
                ev = src.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                return
            if ev is None:
                if src is self.lines:
                    self.lines.put(None)        # (the engine is gone: the next reader hears it too)
                return
            name, fields = ev
            if name == "done":
                return
            if name == "stat":
                self.stat = fields
            elif name == "info":
                self.info.update(fields.get("entries") or {})
            else:
                return                          # (not this request's end: dropped, as before)

    def _drain(self, src) -> None:
        """The consumer stopped early (a cancel, a disconnect, an error): STOP the engine and drain to the
        request's DONE, so the next request does not read this one's answer (StrataEngine.generate's drain,
        one pipe).  The legacy cancel is a STOP - paused / resumed are absent.  A stuck engine is the
        service's watchdog's business, as today's: the drain waits for the engine's end."""
        if self.can_stop:
            try:
                self.send("STOP")
            except EngineGone:
                pass                            # (a stop closed the pipe under this request: nothing to stop)
        while True:
            try:
                ev = src.get(timeout=5)
            except queue.Empty:
                if self.ended and self._reader_done():
                    break                       # (the engine is gone and its end was already heard: nothing to drain)
                continue
            if ev is None:
                if src is self.lines:
                    self.lines.put(None)        # (the engine is gone: the next reader hears it too)
                break
            name, fields = ev
            if name == "done":
                self.last = dict(fields)
                break
            if name == "err":
                self.last_err = fields.get("msg")
                break
            if name == "stat":
                self.stat = fields

    # ---- keep-alive -----------------------------------------------------------------------------------

    def quiet_s(self) -> float:
        """How long the engine has been quiet - its last line's age (the connection's keep-alive reading;
        a frozen engine's silence is what the server's EngineSilent waits for).  (EngineClient.quiet_s.)"""
        return max(0.0, time.monotonic() - self.last_heard)

    def heartbeat_due(self, beat: float, interval: float | None = None) -> bool:
        """The request loop's keep-alive: True when `beat` - the last heartbeat the loop yielded - is older
        than `interval` seconds (the loop yields one and resets the beat).  The 10 s default is the engine's
        own wait cadence (ARCH 1.2: the heartbeat carries the wait reason).  (EngineClient.heartbeat_due.)"""
        return time.monotonic() - beat >= (self.HEARTBEAT_S if interval is None else interval)

    # ---- reconnect / backoff ---------------------------------------------------------------------------

    def reconnect(self, start, tries: int = 3, retry_s: float = 15.0, on_retry=None, retryable=None):
        """The reconnect ladder after the connection died (EngineClient.reconnect, moved): the caller ends
        the old process first, then `start()` starts the engine again.  A start that fails is tried again -
        a dead engine's VRAM can take a while to come back, notably on ROCm (PR #637) - waiting `retry_s`
        between the tries (`on_retry(i)` between them).  `retryable(e)`: whether a failed start is tried
        again at all (an engine still holding the GPU - a marked EngineStuck - ends the restart at once).
        The last failure raises: what the ladder cannot restore stays the caller's."""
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
        """The transient-start ladder's wait (EngineClient.start_backoff_s): 2, 4, 8 s - the previous
        process's GPU queues go away."""
        return base * (2 ** attempt)

    # ---- the engine's state ------------------------------------------------------------------------------

    def alive(self) -> bool:
        return not self.ended and self.proc.poll() is None

    def _reader_done(self) -> bool:
        """The stream's reader has ended (EOF processed): nothing more will arrive on the queues."""
        reader = self.reader
        return reader is not None and not reader.is_alive()

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None