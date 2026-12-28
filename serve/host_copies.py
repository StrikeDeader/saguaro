"""serve/host_copies.py - several copies of one model behind one server: "copies": [[0, 1], [2, 3]] in a model-host
config starts one engine process per card group, and every chat goes to the copy where it costs the least time.

HostCopies is one engine to the Service (serve/model_host.py's protocol): `parallel` is per copy, so it takes
len(copies) x parallel chats at once.  QFN has no such thing (one process, its rows in groups); what is taken from it:
the server names no row - it picks the copy, the copy's host places the request - and a chat is found by its tokens,
never by an id (conv_identity.hpp).

The rule (HostCopies.choose), in seconds, lowest wins:
    read    the prompt tokens the copy does not hold / its measured read speed
  + ahead   the prompt tokens other chats still wait to have read there / the same speed
  + beside  BESIDE x a usual answer's time, for each chat answering there
  + row     no free row, or no room for this chat's K/V beside the ones running: a usual answer's time, for each place
            this chat has to wait
The copy that holds the chat keeps it unless another saves MARGIN_S or more.  Equal costs: the copy with fewer
chats, then the one holding fewer tokens.  A request whose copy has no free row waits here, not in that copy's host:
the rule is asked again until a row is free, and a row counts at least as long as the request has waited already.

"copies_move": true lets a copy take a chat over from the one that holds it instead of reading it: then `read` counts
only what neither holds, plus the state's bytes / the disk's speed.  OFF by default, and not to be turned on before two
faults are fixed: a copy busy with one long read writes the chat out so slowly that the request loses MOVE_WAIT_S and
stays, every turn again; and the disk speed learned from the moves is wrong in both directions.  It showed no gain on
4 T4s (12-25).

A copy that dies: its requests without a first token run once more on another copy, the others end with the error.  It
is started again at once, after more deaths within FALLS_S after RETRY_S, then twice that, up to RETRY_MAX_S.

A saved conversation has one owner: each copy has its own folder (<session_dir>/copy-<k>), an engine reads and deletes
only files there, and a move is one rename by the new owner (conv_out / conv_in in wire/schema.toml).
"""
from __future__ import annotations

import os
import struct
import sys
import threading
import time
from array import array
from pathlib import Path

from serve import mem_ledger
from serve.model_host import ModelHostEngine, seen_devices

__all__ = ["HostCopies", "copy_configs", "adopt_strays", "read_header"]

# A chat more in the step adds this share of a lone answer's time (Glimmer on 2 T4: 1 / 2 / 4 chats at 24 / 28 / 50 ms a
# token each, bench/gl-speed1/twin1: 0.18 for the second, 0.36 a chat at four)
BESIDE = 0.35
MARGIN_S = 1.0
READ_TOK_S = 800.0          # until a copy has read a prompt
ANSWER_S = 10.0             # until answers have ended
DISK_B_S = 3.0e8            # until a move was timed (the host writes a little a step while answers run)
ANSWER_ROOM = 4096          # the K/V tokens counted for an answer still to come
MOVE_WAIT_S = 30.0
RETRY_S = 30.0              # a copy that did not start is tried again after this (the server's START_RETRY_S)
RETRY_MAX_S, FALLS_S = 600.0, 3600.0
WAIT_TICK_S = 0.5           # a request waiting for a row asks the rule again (and gives a heartbeat) this often
RESTART_PAUSE_S = 1.0       # a service stop signals the hosts and the server at once: the server's own stop comes first
AGE_S = 60.0                # its rank rises by one each AGE_S, by 3 at most (HostLoop::effective_rank)
KEEP = 64                   # the host's own default (--keep)
MAX_HELD = 320              # the host's own bound: 64 in memory and four times that in files
MAX_HELD_BYTES = 64 << 20   # of their tokens, a copy: 16M tokens
MAGIC = b"SGCV0001"
MAGICS = (MAGIC, b"SGCV0002")   # (the second: with earlier restore points)
LOG_MAGIC = b"SGCVLOG1"         # a growing file (runtime/conv/include/saguaro/conv/session_log.hpp)
ROOT_HINT = -1              # a shared opening's file, not a conversation's


def cards_here(cfg: dict, gpus: list):
    """The card numbers this machine has, as the config's "gpu" - without one, the engine itself - numbers them; None
    when nothing tells (no driver tool, one unified memory)."""
    backend = cfg.get("backend") or "cuda"
    if backend not in ("cuda", "hip"):
        return None
    seen = os.environ.get("HIP_VISIBLE_DEVICES" if backend == "hip" else "CUDA_VISIBLE_DEVICES")
    if not gpus and seen:
        return set(range(len(seen.split(","))))
    from serve import models
    return {g["index"] for g in models.machine_gpus(backend)} or None


def copy_configs(cfg: dict, gpus: list, here=None) -> list[dict]:
    """One engine config per card group.  A group names entries of "devices" (absent: 0 .. n-1); each copy sees only
    its own cards (`gpus`, the config's "gpu"), numbered from 0.  Refused (ValueError): a card in two groups, and one
    that "devices", "gpu" or this machine (`here`: cards_here) does not have."""
    groups = cfg.get("copies")
    if not isinstance(groups, list) or not groups or not all(isinstance(g, list) and g for g in groups) or \
            not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for g in groups for d in g):
        raise ValueError('"copies" is a list of card groups, e.g. [[0, 1], [2, 3]]')
    named = [d for g in groups for d in g]
    devices = seen_devices(cfg)
    devices = [int(d) for d in (devices if isinstance(devices, list) else [devices])] if devices is not None \
        else sorted(named)
    if len(set(named)) != len(named):
        raise ValueError(f'"copies" names card {next(d for d in named if named.count(d) > 1)} twice: each copy needs '
                         f'cards of its own')
    if set(named) - set(devices):
        raise ValueError(f'"copies" names card {min(set(named) - set(devices))}, which is not one of "devices" {devices}')
    if gpus and max(named) >= len(gpus):
        raise ValueError(f'"copies" names card {max(named)}, but "gpu" lists {len(gpus)} (numbered from 0)')
    real = [gpus[d] for d in named] if gpus else named
    if len(set(real)) != len(real):
        raise ValueError(f'"gpu" lists card {next(d for d in real if real.count(d) > 1)} twice: each copy needs cards of '
                         f'its own')
    if here is not None and set(real) - set(here):
        raise ValueError(f'"copies" needs GPU {min(set(real) - set(here))}, which this machine does not have (it has '
                         f'{", ".join(map(str, sorted(here)))})')
    out = []
    for k, g in enumerate(groups):
        g = [int(d) for d in g]
        c = {key: v for key, v in cfg.items() if key not in ("copies", "copies_move")}
        as_seen = {d: d for d in g}
        if gpus:
            c["gpu"] = [gpus[d] for d in g]
            as_seen = {d: i for i, d in enumerate(g)}
        c["devices"] = [as_seen[d] for d in g]
        if isinstance(cfg.get("numa"), list):
            c["numa"] = [cfg["numa"][devices.index(d)] for d in g]
        if cfg.get("p2p") is not None:
            c["p2p"] = [[as_seen[a], as_seen[b]] for a, b in cfg["p2p"] if a in as_seen and b in as_seen]
        if cfg.get("session_dir"):
            c["session_dir"] = str(Path(cfg["session_dir"]) / f"copy-{k}")
        if k and cfg.get("log"):
            p = Path(cfg["log"])
            c["log"] = str(p.with_name(f"{p.stem}.copy-{k}{p.suffix}"))
        c["copy_count"] = len(groups)                 # (the conversations kept beside the running ones: in all as many
        c["keep"] = max(1, int(cfg.get("keep") or KEEP) // len(groups))                          # as one engine keeps)
        out.append(c)
    return out


def _fnv(b: bytes) -> str:
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


_KEYS: dict = {}            # identity bytes -> key (the files of one model all carry the same)


def _log_hash(b: bytes) -> int:
    """session_log.cpp's log_hash."""
    m, p1, p2, p3, p4, p5 = 2**64 - 1, 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5

    def rotl(x, r):
        return (x << r | x >> (64 - r)) & m

    def one(acc, v):
        return rotl((acc + v * p2) & m, 31) * p1 & m
    lanes, at = [(p1 + p2) & m, p2, 0, -p1 & m], 0
    while len(b) - at >= 32:
        lanes = [one(x, v) for x, v in zip(lanes, struct.unpack_from("<4Q", b, at))]
        at += 32
    h = sum(rotl(x, r) for x, r in zip(lanes, (1, 7, 12, 18))) & m
    for x in lanes:
        h = ((h ^ one(0, x)) * p1 + p4) & m
    h = (h + len(b)) & m
    while len(b) - at >= 8:
        h = (rotl(h ^ one(0, struct.unpack_from("<Q", b, at)[0]), 27) * p1 + p4) & m
        at += 8
    for x in b[at:]:
        h = rotl(h ^ x * p5 & m, 11) * p1 & m
    h = (h ^ h >> 33) * p2 & m
    h = (h ^ h >> 29) * p3 & m
    return h ^ h >> 32


def _log_commit(f, size: int):
    """Where a growing file's newest commit record starts, or None (log_open; the record's own hash is the host's to check)."""
    f.seek(64)
    slots = f.read(128)
    best = None
    for b in (slots[:64], slots[64:]):
        if len(b) == 64 and struct.unpack_from("<Q", b, 56)[0] == _log_hash(b[:56]):
            seq, off, n = struct.unpack_from("<3Q", b, 8)
            if off + n <= size and (best is None or seq > best[0]):
                best = (seq, off)
    return best and best[1]


def read_header(path):
    """A saved conversation's (identity key, hint, tokens, checkpoint tokens) - the tokens as int32 bytes; None for
    anything else (runtime/conv/src/store.cpp's pieces_of has the format)."""
    try:
        with open(path, "rb") as f:
            def take(n):
                b = f.read(n)
                if len(b) != n:
                    raise ValueError("short")
                return b

            def u64():
                return struct.unpack("<Q", take(8))[0]
            magic, size = take(8), Path(path).stat().st_size
            if magic == LOG_MAGIC:
                at = _log_commit(f, size)
                if at is None:
                    return None
                f.seek(at + 8)         # (past the table's place)
            elif magic not in MAGICS:
                return None
            n = u64()
            if n > 1 << 20:
                return None
            ident = take(n)
            if ident not in _KEYS:
                _KEYS[ident] = _fnv(ident)
            hint = struct.unpack("<q", take(8))[0]
            seqs = []
            for _ in range(2):
                n = u64()
                if n * 4 > size:
                    return None
                seqs.append(take(n * 4))
            return _KEYS[ident], hint, seqs[0], seqs[1]
    except (OSError, ValueError):
        return None


def _ids(tokens) -> bytes:
    a = array("i", tokens)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


class _Held:
    """What a copy holds of one conversation (or shared opening), as far as the server knows.  `ckpt`: the bytes of
    `fed` its checkpoint covers."""
    __slots__ = ("fed", "ckpt", "root", "at", "file")

    def __init__(self, fed: bytes, ckpt: int = 0, root=False, at=0.0, file=None):
        self.fed, self.ckpt, self.root, self.at, self.file = fed, ckpt, root, at, file

    @classmethod
    def of_file(cls, header, path, at=0.0):
        _, hint, fed, ckpt = header
        return cls(fed, len(ckpt) if fed.startswith(ckpt) else 0, hint == ROOT_HINT, at, path)

    def serves(self, prompt: bytes) -> int:
        """The prompt tokens it saves reading (Store::match's rule: all of its tokens, else its checkpoint's)."""
        if self.fed and len(self.fed) < len(prompt) and prompt.startswith(self.fed):
            return len(self.fed) // 4
        if 0 < self.ckpt < len(prompt) and prompt.startswith(self.fed[:self.ckpt]):
            return self.ckpt // 4
        return 0


class _Chat:
    """A request on a copy."""
    __slots__ = ("size", "unread", "answering", "since", "rank")

    def __init__(self, size: int, unread: int, rank=5):
        self.size, self.unread, self.answering, self.since = size, unread, False, time.monotonic()
        self.rank = min(9, max(0, rank)) if isinstance(rank, int) and not isinstance(rank, bool) else 5


class _Wait:
    """A request without a row yet.  `not_on`: (a copy, its starts) it has just died on: the others come first until
    that one is started again."""
    __slots__ = ("prompt", "max_new", "rank", "since", "not_on", "got", "placed")

    def __init__(self, prompt: bytes, max_new: int, rank, not_on=None, since=None):
        self.prompt, self.max_new, self.not_on = prompt, max_new, not_on
        self.rank = min(9, max(0, rank)) if isinstance(rank, int) and not isinstance(rank, bool) else 5
        self.since, self.got, self.placed = since or time.monotonic(), None, threading.Event()

    def turn(self, now: float):
        lift = min(3, int((now - self.since) / AGE_S)) if self.rank > 0 else 0
        return -min(9, self.rank + lift), self.since


class _Copy:
    def __init__(self, k: int, cfg: dict, cards: list):
        self.k, self.cfg, self.cards = k, cfg, cards
        self.dir = cfg.get("session_dir")
        self.engine = None
        self.born = None                # the engine whose process was started last, from before its load on
        self.start_lock = threading.Lock()
        self.failed = None              # why it does not run
        self.falls: list = []           # when it died or did not start
        self.fault_at = 0.0             # when a step failed on it while it went on
        self.retry_at = 0.0             # not started again before this; one that runs gets no chat before it
        self.starts = 0
        self.loaded = False             # (its process is alive long before that)
        self.ended = self.reviving = False      # its end was said / it is being started again
        self.held: list = []            # _Held, any order
        self.chats: set = set()         # _Chat, the requests on it
        self.queue: list = []           # _Chat, the requests that wait for a row of it
        self.read_tok_s = None
        self.requests = self.moved_in = 0

    @property
    def name(self) -> str:
        return f"copy {self.k} (GPU {', '.join(map(str, self.cards))})"

    def up(self) -> bool:
        return self.loaded and self.engine is not None and self.engine.proc is not None and self.engine.alive()

    def fell(self, started=True) -> float:
        """One more death (or a start that failed): the seconds until the next try."""
        now = time.monotonic()
        self.falls = [t for t in self.falls if now - t < FALLS_S] + [now]
        n = len(self.falls) - started
        wait = min(RETRY_MAX_S, RETRY_S * 2 ** (n - 1)) if n > 0 else 0.0
        self.retry_at = now + wait
        return wait

    def why(self, e) -> str:
        s = " ".join(str(e).split())
        return s + (f" (its log: {self.cfg['log']})" if self.cfg.get("log") else "")

    def trim(self):
        """The bound of what is held, the oldest first."""
        size = sum(len(h.fed) for h in self.held)
        if len(self.held) > MAX_HELD or size > MAX_HELD_BYTES:
            self.held.sort(key=lambda h: h.at)
            while len(self.held) > 1 and (len(self.held) > MAX_HELD or size > MAX_HELD_BYTES):
                size -= len(self.held.pop(0).fed)

    def fact(self, key, default=0):
        v = self.engine.info.get(key) if self.engine is not None else None
        return v if v else default


class HostCopies:
    keeps_stopped_read = ModelHostEngine.keeps_stopped_read
    closes_thinking = ModelHostEngine.closes_thinking
    start_gate = None               # (the server's card hold: checked before a copy is started again)

    def __init__(self, cfg: dict, stop_ids=(), gpus=(), here=None, env_of=None, died=RuntimeError, overflow=ValueError,
                 expired=TimeoutError, make=ModelHostEngine, **engine_args):
        """`here`: cards_here; `env_of(cfg)`: a copy's environment (the server's child_env); `expired`: its WaitExpired."""
        groups = copy_configs(cfg, list(gpus), here)
        if not cfg.get("session_dir"):
            print('[saguaro] "copies" without "session_dir": the chats are not saved; name a folder there to keep them '
                  'over a restart', flush=True)
        self.move = cfg.get("copies_move") is True    # (never by a text: "false" would count as yes)
        if self.move:
            print('[saguaro] "copies_move" is on: it has two known faults (serve/host_copies.py) and is better left off',
                  flush=True)
        self.Died, self.Expired = died, expired
        self.stop_ids = [int(s) for s in stop_ids]
        self.save_delay = float(cfg["save_delay"]) if cfg.get("save_delay") is not None else 120.0
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._closed = False
        self._waiting: list = []        # _Wait
        self.answer_s, self.disk_b_s = None, None
        self.moves = 0
        self.log_path = cfg.get("log")
        self.turn, root = engine_args.get("turn_token"), engine_args.get("root_token")
        self.root_token = root if isinstance(root, int) else self.turn
        self.root_min = int(cfg["prompt_cache_root"]) if cfg.get("prompt_cache_root") is not None else 2048
        self.copies = [_Copy(k, c, c.get("gpu") or c["devices"]) for k, c in enumerate(groups)]

        def build(c):
            return make(c.cfg, stop_ids, log_path=c.cfg.get("log"), env=env_of(c.cfg) if env_of else None, died=died,
                        overflow=overflow, tls=self._tls, started=lambda e: self._born(c, e), **engine_args)
        self._build = build
        self._start_all()
        if cfg.get("session_dir"):
            for c, h, f in adopt_strays(cfg["session_dir"], [(c, c.engine) for c in self.copies if c.up()]):
                c.held.append(_Held.of_file(h, f))
                c.trim()
        for c in self.copies:
            if c.up():
                print(f"[saguaro] {c.name}: {c.engine.multi} chats at once, "
                      f"{c.fact('conv_room_tokens', '?')} tokens of K/V room, {len(c.held)} saved conversations"
                      f"{', log ' + str(c.cfg['log']) if c.cfg.get('log') else ''}", flush=True)
        if cfg.get("session_dir") and (note := self._stop_note()):
            print(f"[saguaro] {note}", flush=True)

    def _stop_note(self, found=None):
        """QFN's stop_time_note for all copies together: systemd's stop timeout against writing full K/V rooms."""
        from serve import qfn_engine as QE
        full = sum(c.fact("conv_room_tokens") * c.fact("conv_cell_bytes") for c in self.copies)
        found = QE.systemd_stop_timeout() if found is None else found
        need = QE.exit_save_budget_s(full) if full else 0.0
        if not found or found[1] >= need:
            return None
        return (f"WARNING: {found[0]}'s stop timeout (TimeoutStopSec, {found[1]:.0f} s) is shorter than a stop with full K/V "
                f"rooms can take (~{need:.0f} s: {full / 1e9:.1f} GB of all copies at an assumed "
                f"{QE.EXIT_SAVE_ASSUMED_RATE / 1e6:.0f} MB/s): systemd would end the engines in the middle of a save")

    # ---- the engines

    def _born(self, c: _Copy, engine):
        c.born = engine
        if self._closed:                              # (closed before its process was there)
            engine.abort()

    def _start(self, c: _Copy):
        """The copy running (it may already be)."""
        with c.start_lock:
            if c.up() or self._closed:
                return
            c.loaded = False
            try:
                if c.engine is None:
                    c.engine = self._build(c)
                else:
                    c.engine.restart()
            except Exception as e:
                if self._closed:                      # (close() ended it)
                    return
                c.failed, c.ended = c.why(e), True
                c.fell(started=False)
                raise RuntimeError(f"{c.name}: {c.failed}") from e
            c.failed, c.ended, c.starts, c.retry_at = None, False, c.starts + 1, 0.0
            held = self._saved(c)
            with self._lock:
                c.held, c.loaded = held, True
                c.trim()
                self._place()
            if self._closed:                          # (closed while it loaded)
                c.engine.close()

    def _start_all(self):
        """Every copy that is down, all at once: the model file is mapped, so its pages are in RAM once however many
        read it.  Fails only when none runs."""
        errs = []

        def one(c):
            try:
                self._start(c)
            except Exception as e:  # noqa: BLE001 - said below; the others go on
                errs.append((c.k, e))
                print(f"[saguaro] did not start: {e}", flush=True)
        ts = [threading.Thread(target=one, args=(c,), daemon=True) for c in self.copies if not c.up()]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs and not self.alive():
            raise min(errs, key=lambda x: x[0])[1]    # (the first copy's: the load page shows its log)

    def _saved(self, c: _Copy) -> list:
        """The conversations in a copy's folder."""
        out = []
        for f in sorted(Path(c.dir).glob("*.sgcv")) if c.dir else ():
            h = read_header(f)
            if h and h[0] == c.fact("conv_identity", None):
                try:
                    at = time.monotonic() - max(0.0, time.time() - f.stat().st_mtime)
                except OSError:                       # (gone since)
                    continue
                out.append(_Held.of_file(h, str(f), at))
        return out

    def _look_after(self):
        """Copies that ended: said once, started again beside the others when their time has come."""
        if self._closed or not self.alive():          # (none left: the server's own restart, ensure_engine)
            return
        for c in self.copies:
            if c.up():
                continue
            with self._lock:
                if c.reviving or c.start_lock.locked():
                    continue
                said, c.ended = c.ended, True
                if not said:
                    wait = c.fell()
                    code = c.engine.exit_code() if c.engine else None
                    c.failed = c.why("is ending" if code is None else f"has ended (exit code {code})")
                c.reviving = again = time.monotonic() >= c.retry_at
            if not said:
                saved = self._saved(c)
                with self._lock:
                    c.held = saved
                    c.trim()
                n = len(c.falls)
                print(f"[saguaro] {c.name} {c.failed}; the others go on, it is started again"
                      f"{f' in {wait:.0f} s at the earliest: {n} deaths within the hour' if wait else ''}", flush=True)
            if again:
                threading.Thread(target=self._again, args=(c,), daemon=True).start()

    def _again(self, c: _Copy):
        try:
            time.sleep(RESTART_PAUSE_S)
            if self.start_gate is not None and not self._closed:
                self.start_gate()
            self._start(c)
            if c.up():
                print(f"[saguaro] {c.name} is running again", flush=True)
        except Exception as e:  # noqa: BLE001 - tried again later
            c.failed = " ".join(str(e).split())
            c.retry_at = max(c.retry_at, time.monotonic() + RETRY_S)
            print(f"[saguaro] did not start: {e}", flush=True)
        finally:
            c.reviving = False

    def alive(self) -> bool:
        return any(c.up() for c in self.copies)

    def set_context(self, n: int):
        """The next start's context, on every copy (the caller has closed them: serve/admin.py)."""
        for c in self.copies:
            c.cfg["max_context"] = int(n)              # (a copy that has not run yet is built from it)
            if c.engine is not None:
                c.engine.set_context(n)

    def restart(self):
        """The Service's restart (after an idle unload, or once every copy has died): the copies that are down."""
        self._closed = False
        self._start_all()

    def close(self):
        """Ends every copy, also one that is loading.  All at once, as a service stop does: each allows its exit save
        the time of all of them (--copies)."""
        self._closed = True
        for c in self.copies:
            if c.born is not None and c.start_lock.locked():
                c.born.abort()

        def end(c):
            with c.start_lock:                        # (a start under way has ended by then)
                c.loaded = False
                if c.engine is not None:
                    c.engine.close()
        ts = [threading.Thread(target=end, args=(c,), daemon=True) for c in self.copies]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def exit_code(self):
        return next((c.engine.exit_code() for c in self.copies if c.engine is not None and not c.up()), None)

    def death_note(self) -> str:
        """What the server's line about this request's death adds: which copy, its log, and what goes on."""
        c = getattr(self._tls, "died", None)
        if c is None:
            return "No copy is running; the next request starts them again."
        return (f"It was {c.name}{', its log: ' + str(c.cfg['log']) if c.cfg.get('log') else ''}. " +
                ("The other copies go on." if any(x.up() for x in self.copies if x is not c) else
                 "The next request starts the copies again."))

    @property
    def procs(self) -> list:
        own = [c.engine or c.born for c in self.copies]
        return [e.proc for e in own if e is not None and e.proc is not None]

    def _one(self):
        return next((c.engine for c in self.copies if c.up()), None) or \
            next((c.engine for c in self.copies if c.engine is not None), None)

    @property
    def log_paths(self) -> list:
        return [c.cfg["log"] for c in self.copies if c.cfg.get("log")]

    def copy_infos(self) -> list:
        """Every copy's engine facts, in copy order ({} for a copy with no engine yet) - the per-copy source the
        pages read where `info` below carries the totals."""
        return [dict(c.engine.info) if c.engine is not None else {} for c in self.copies]

    @property
    def info(self) -> dict:
        e = self._one()
        if e is None:
            return {}
        out = dict(e.info, multi=self.multi, copies=len(self.copies))
        infos = self.copy_infos()
        if len(infos) > 1:                        # (one copy: the facts as the engine reported them, untouched)
            tables = [t for t in (mem_ledger.parse_report(i.get("mem")) for i in infos) if t]
            if tables:                            # the memory section / saguaro_mem_bytes: the sum over copies
                out["mem"] = mem_ledger.format_report(mem_ledger.sum_tables(tables))
            for key in ("over_allocated", "pin_failed"):   # any copy's flag is the server's flag
                if any(i.get(key) for i in infos):
                    out[key] = 1
            shortfalls = {}                       # the shortfalls sum per line, as the mem table sums
            for i in infos:
                for k, v in i.items():
                    if k.startswith("overallocation_short_") and k.endswith("_bytes") and \
                            isinstance(v, (int, float)) and not isinstance(v, bool):
                        shortfalls[k] = shortfalls.get(k, 0) + v
            out.update(shortfalls)
        return out

    @property
    def family(self):
        return getattr(self._one(), "family", None)

    @property
    def multi(self) -> int:
        # (a copy that is down counts: its places come back, and until then the others' hosts queue by rank)
        have = [c.engine.multi for c in self.copies if c.engine is not None]
        return sum(have) + (len(self.copies) - len(have)) * max(have, default=1)

    @property
    def images(self) -> bool:       # (one config: every copy reads pictures, or none)
        return any(getattr(c.engine, "images", False) for c in self.copies if c.engine is not None)

    @property
    def max_context(self) -> int:
        return max((c.engine.max_context for c in self.copies if c.engine is not None), default=0)

    # ---- the request's own figures (the copies share this state: serve/model_host.py's `tls`)

    last = ModelHostEngine.last
    reused = ModelHostEngine.reused
    collect_tail = ModelHostEngine.collect_tail
    take_spill = ModelHostEngine.take_spill

    # ---- which copy

    def _move_s(self, src: _Copy, h: _Held) -> float:
        size = len(h.fed) // 4 * src.fact("conv_cell_bytes") + 2 * src.fact("conv_fixed_bytes")
        written = h.file is not None or time.monotonic() - h.at > self.save_delay
        return (1 if written else 2) * size / (self.disk_b_s or DISK_B_S)

    def _load_s(self, c: _Copy, size: int, waited: float) -> float:
        """ahead + beside + row, for a chat of `size` tokens that waits since `waited` seconds."""
        answer = self.answer_s or ANSWER_S
        window = c.fact("conv_window_tokens", 1 << 62)
        room = c.fact("conv_room_tokens", 1 << 62) - min(size, window)
        s = sum(x.unread for x in (*c.chats, *c.queue)) / (c.read_tok_s or READ_TOK_S)
        s += BESIDE * answer * sum(x.answering for x in c.chats)
        wait = max(0, len(c.chats) + len(c.queue) + 1 - c.engine.multi)
        if not wait and c.chats and sum(min(x.size, window) for x in c.chats) > room:
            wait = 1
        return s + wait * max(answer, waited)

    def choose(self, prompt: bytes, max_new: int, waited=0.0, not_on=None):
        """(the copy, what it holds or None, tokens held, the copy to take it over from or None): the module's rule.
        The caller holds the lock."""
        n, now = len(prompt) // 4, time.monotonic()
        up = [c for c in self.copies if c.up()]
        up = [c for c in up if (c, c.starts) != not_on] or up
        up = [c for c in up if now >= c.retry_at] or up
        fits = [c for c in up if n + min(max_new, ANSWER_ROOM) <= c.engine.max_context]
        up = fits or [c for c in up if c.engine.max_context == max(x.engine.max_context for x in up)]
        if not up:
            return None
        best = {}                                     # copy -> (tokens, _Held): the most of the prompt it holds
        for c in self.copies:
            for h in c.held:
                got = h.serves(prompt)
                if got and got > best.get(c, (0,))[0]:
                    best[c] = (got, h)
        options = []
        for c in up:
            got, h = best.get(c, (0, None))
            load = self._load_s(c, n + min(max_new, ANSWER_ROOM), waited)
            speed = c.read_tok_s or READ_TOK_S
            options.append((load + (n - got) / speed, c, h, got, None))
            for src, (more, theirs) in best.items() if self.move else ():
                if src is not c and more > got and not theirs.root and c.dir and (src.up() or theirs.file) and \
                        src.fact("conv_identity", None) == c.fact("conv_identity", None):
                    options.append((load + self._move_s(src, theirs) + (n - more) / speed, c, theirs, more, src))
        first = min(options, key=lambda o: (round(o[0], 1), len(o[1].chats), sum(len(h.fed) for h in o[1].held), o[1].k))
        owner = max((o for o in options if o[4] is None and o[2] is not None and not o[2].root),
                    key=lambda o: o[3], default=None)
        if owner is not None and owner[0] - first[0] < MARGIN_S:
            first = owner
        return first[1:]

    def _place(self):
        """The waiting requests in their turn, each to the copy the rule names while that has a free row (the lock
        held)."""
        now = time.monotonic()
        for c in self.copies:
            c.queue = []
        for w in sorted(self._waiting, key=lambda w: w.turn(now)):
            got = self.choose(w.prompt, w.max_new, now - w.since, w.not_on)
            if got is None:
                continue
            c, h, held, src = got
            chat = _Chat(len(w.prompt) // 4, len(w.prompt) // 4 - held, rank=w.rank)
            # (copies-rank-room: a waiter of strictly higher base rank than a chat running on this copy is sent
            # on anyway, as with one engine - the host's own queue then knows it and pauses lower ranks when it
            # needs room (SCHED-9); a waiter no higher than every running chat waits here as before.)
            if len(c.chats) >= c.engine.multi and not any(x.rank < w.rank for x in c.chats):
                c.queue.append(chat)
                continue
            if h is not None and not h.root:          # (a conversation is one request's at a time, as on its host)
                (src or c).held.remove(h)
            c.chats.add(chat)
            c.requests += 1
            self._waiting.remove(w)
            w.got = c, h, held, src, chat
            w.placed.set()

    def _row(self, prompt: bytes, max_new: int, rank, cancel, not_on, since):
        """A row on a copy: a generator of heartbeats, its value what _place gave; None when the request was stopped
        first."""
        w = _Wait(prompt, max_new, rank, not_on, since)
        try:
            with self._lock:
                self._waiting.append(w)
                self._place()
            while not w.placed.is_set():
                if cancel.is_set():
                    return None
                if self._closed or not self.alive():
                    self._tls.died = None
                    raise self.Died("the model host is gone (no copy is running)")
                deadline = getattr(cancel, "_strata_queue_deadline", None)   # (the client's own, as in the server's line)
                if deadline is not None and time.monotonic() >= deadline:
                    raise self.Expired("the inference queue wait deadline expired; retry later")
                yield None
                if not w.placed.wait(WAIT_TICK_S):
                    self._look_after()
                    with self._lock:
                        self._place()
            got, w.got = w.got, None
            return got
        finally:
            with self._lock:
                if w in self._waiting:
                    self._waiting.remove(w)
                    self._place()
                if w.got is not None:                 # (placed, and left before it ran)
                    c, h, _, src, chat = w.got
                    c.chats.discard(chat)
                    if h is not None and not h.root:
                        (src or c).held.append(h)
                    self._place()

    def _hand_over(self, src: _Copy, c: _Copy, h: _Held, ids):
        """`src`'s conversation to `c`: a generator of heartbeats, its value True once `c` has it."""
        t0, size = time.monotonic(), 0
        path = (yield from src.engine.send_out(ids, MOVE_WAIT_S)) if src.up() else h.file
        if not path:
            return False
        try:
            size = Path(path).stat().st_size
        except OSError:
            return False
        if not c.engine.take_in(path):
            if src.up():
                src.engine.take_in(path)
            return False
        s = time.monotonic() - t0
        if size > 64 << 20 and h.file is None:        # (a write that was timed; the read back is the host's)
            now = size / max(s, 1e-3)
            self.disk_b_s = now if self.disk_b_s is None else (self.disk_b_s + now) / 2
        with self._lock:
            self.moves += 1
            c.moved_in += 1
        print(f"[saguaro] a chat of {len(h.fed) // 4:,} tokens moved from {src.name} to {c.name} "
              f"({size >> 20} MiB, {s:.1f} s)", flush=True)
        return True

    # ---- the engine protocol

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self._look_after()
        prompt, not_on, since = _ids(ids), None, time.monotonic()
        while True:
            self._tls.own_pp = self._tls.spill = self.reused = None
            self._tls.poisoned = False
            took = yield from self._row(prompt, int(max_new), (sampling or {}).get("_rank"), cancel, not_on, since)
            if took is None:
                self.last = {"prompt": len(ids), "prompt_tokens": len(ids), "generated": 0, "finish": "cancel"}
                return
            gen, begun = self._run(took, prompt, ids, max_new, sampling, cancel, embeddings), False
            try:
                for t in gen:
                    begun = begun or t is not None
                    yield t
                return
            except self.Died as e:
                c = self._tls.died
                if getattr(self._tls, "poisoned", False) and not begun:   # (copies-poison-prompt: a prefill failed and the
                    #  copy goes on - the prompt ended its run; a prefill ends the row before its first token, so
                    #  `begun` is not expected here, and a begun request still ends with the original error)
                    raise ValueError(
                        f"the prompt failed a step on {c.name} ({e}); it is refused here and not tried on "
                        f"another copy, which the same prompt would end too") from e
                if begun or not_on is not None or cancel.is_set() or self._closed or \
                        not any(x.up() for x in self.copies if x is not c):
                    raise
                print(f"[saguaro] {e}. {self.death_note()} The request had no answer yet: it runs once more on "
                      f"another copy", flush=True)
                not_on = c, c.starts
            finally:
                gen.close()

    def _run(self, took, prompt: bytes, ids, max_new, sampling, cancel, embeddings):
        """The request on the copy it was given."""
        c, h, held, src, chat = took
        out, end, ok, lost, at = array("i"), None, True, False, src
        try:
            if src is not None:
                moved = yield from self._hand_over(src, c, h, ids)
                at = c if moved else src
                if not moved and src.up():
                    with self._lock:                  # (it stays where it is, and so does this request)
                        c.chats.discard(chat)
                        c.requests -= 1
                        c = src
                        c.chats.add(chat)
                        c.requests += 1
            gen = c.engine.generate(ids, max_new, sampling, cancel, embeddings=embeddings)
            t_first = None
            try:
                for t in gen:
                    if t is None:
                        pp = getattr(self._tls, "own_pp", None)
                        if pp and not chat.answering:
                            chat.unread = max(0, pp[0][1] - pp[0][0])
                    else:
                        if t_first is None:
                            t_first = time.monotonic()
                            chat.unread, chat.answering = 0, True
                        out.append(t)
                    yield t
            except Exception as e:                    # (refused, or the copy died)
                ok = False
                if isinstance(e, self.Died):
                    self._tls.died, lost = c, True
                    # (a failed prefill while the copy stays up is the prompt's mark (copies-poison-prompt): a
                    #  prefill ends one row, a decode ends every live row, so only a prefill is refused here; a
                    #  copy that ended, or a device failure, is a death and is retried once, as before)
                    self._tls.poisoned = "failed a step: prefill:" in str(e) and c.up()
                    with self._lock:
                        if not self._tls.poisoned and ("failed a step" not in str(e) or "the device failed" in str(e)):
                            c.loaded = False          # (its process has ended, or is about to)
                        elif c.up() and chat.since > c.fault_at:   # (one step failed and it goes on: every chat in
                            c.fault_at = time.monotonic()          #  that step says so, it is one fault)
                            c.fell()
                raise
            finally:
                gen.close()
                end = time.monotonic()
                if t_first is not None and len(out) > 1:
                    self._ewma(self, "answer_s", end - t_first)
        finally:
            with self._lock:
                c.chats.discard(chat)
                if ok and end is not None and c.up():
                    self._note(c, prompt, out, chat, pictures=bool(embeddings))
                elif h is not None and not h.root and not lost and (at or c).up():   # (refused, or left before it ran)
                    (at or c).held.append(h)
                self._place()
            if not c.up():
                self._look_after()

    @staticmethod
    def _ewma(of, name: str, now: float, share=0.25):
        was = getattr(of, name)
        setattr(of, name, now if was is None else was + share * (now - was))

    def _note(self, c: _Copy, prompt: bytes, out, chat: _Chat, pictures=False):
        """What the copy holds after a request (the lock held): the conversation as the host keeps it, its checkpoint
        (HostLoop::open: before the last turn's start, else one token before the prompt's end) and the shared opening."""
        last = self.last if isinstance(self.last, dict) else {}
        fresh, ms = len(prompt) // 4 - int(last.get("reused") or 0), float(last.get("prompt_ms") or 0.0)
        # (a read with pictures waits for their encode: its time says nothing about the read speed)
        if not pictures and last.get("prompt_tokens") == len(prompt) // 4 and fresh >= 512 and ms > 0:
            self._ewma(c, "read_tok_s", fresh / ms * 1000.0, 0.5)
        fed, at = prompt, len(prompt) - 4
        if chat.unread:                               # (stopped in its read)
            fed = prompt[:len(prompt) - 4 * chat.unread]
        elif len(out):
            fed = prompt + _ids(out[:-1])
        if isinstance(self.turn, int):
            i = prompt.rfind(struct.pack("<i", self.turn))
            while i > 0 and i % 4:
                i = prompt.rfind(struct.pack("<i", self.turn), 0, i + 3)
            at = i if i > 0 else at
        if fed:
            c.held.append(_Held(fed, 0 if chat.unread else at, at=time.monotonic()))
        root = self._root(prompt)
        if root and not any(h.root and h.fed == root for h in c.held):
            c.held.append(_Held(root, root=True, at=time.monotonic()))
        c.trim()

    def _root(self, prompt: bytes) -> bytes:
        """runtime/conv root_scan: the leading run of same-role turns, or nothing."""
        turn = self.root_token
        if not isinstance(turn, int) or self.root_min <= 0:
            return b""
        ids = array("i")
        ids.frombytes(prompt)
        n = len(ids)
        try:
            at = ids.index(turn)
        except ValueError:
            return b""
        if at + 1 >= n:
            return b""
        if at <= 1:
            role, k = ids[at + 1], at + 1
            while True:
                try:
                    k = ids.index(turn, k)
                except ValueError:
                    return b""
                if k + 1 >= n:
                    return b""
                if ids[k + 1] != role:
                    break
                k += 1
            at = k
        return prompt[:4 * at] if at >= self.root_min else b""

    # ---- what the pages show

    def copies_view(self) -> list:
        """One row a copy (GET /health, /metrics)."""
        out = []
        with self._lock:
            for c in self.copies:
                state = "ready" if c.up() else "starting" if c.start_lock.locked() else \
                    "unloaded" if self._closed else "down"
                info = c.engine.info if c.engine is not None else {}
                row = {"copy": c.k, "gpus": list(c.cards), "state": state,
                       "parallel": c.engine.multi if c.engine is not None else 0, "chats": len(c.chats),
                       "waiting": len(c.queue),
                       "answering": sum(x.answering for x in c.chats),
                       "unread_tokens": sum(x.unread for x in c.chats), "held": sum(not h.root for h in c.held),
                       "room_tokens": c.fact("conv_room_tokens", None), "requests": c.requests, "moved_in": c.moved_in,
                       "read_tok_s": round(c.read_tok_s, 1) if c.read_tok_s else None, "starts": c.starts,
                       "mem": mem_ledger.parse_report(info.get("mem")), "over_allocated": bool(info.get("over_allocated"))}
                if c.failed:
                    row["error"] = c.failed
                out.append(row)
        return out


def adopt_strays(session_dir, engines) -> list:
    """Conversations in `session_dir` that no running engine owns - a start with another "copies" left them - go to the
    engines they fit (`engines`: [(key, engine)]), the emptiest first; the others stay as they are.  Returns
    [(key, header, path)]."""
    base = Path(session_dir)
    own = {str(Path(e.args[e.args.index("--session-dir") + 1]).resolve()) for _, e in engines if "--session-dir" in e.args}
    dirs = [d for d in [base, *sorted(base.glob("copy-*"))] if d.is_dir() and str(d.resolve()) not in own]
    given, out = {id(e): 0 for _, e in engines}, []
    for f in (f for d in dirs for f in sorted(d.glob("*.sgcv"))):
        h = read_header(f)
        fit = [(k, e) for k, e in engines if h and e.info.get("conv_identity") == h[0]]
        if not fit:
            continue
        k, e = min(fit, key=lambda x: given[id(x[1])])
        if e.take_in(f):
            given[id(e)] += len(h[2])
            out.append((k, h, None))
    if out:
        print(f"[saguaro] {len(out)} saved conversations of an earlier start with other copies are taken over", flush=True)
    return out

