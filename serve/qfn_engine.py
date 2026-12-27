"""serve/qfn_engine.py - Qwen3.8-Flash-Next's engine driver (engines/qfn: the batch protocol - BGEN / BDONE / BSTOP,
the server-side slot admission, wrap spill, session files, its vision encoder), driven by the one shared server
(serve/server.py, engine_kind: batch).  This file is the source: edit it directly."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_QFN = str(_P(__file__).resolve().parents[1] / "engines" / "qfn")
if _QFN not in _sys.path:
    _sys.path.append(_QFN)   # (strata_control: QFN's own package; appended, so the shared tools/ come first)
_TOOLS = str(_P(__file__).resolve().parents[1] / "tools")
if _TOOLS not in _sys.path:
    _sys.path.append(_TOOLS)   # (calibrate_driver.profile: the machine tuning profile, CFG-6)

import collections
import base64
import hashlib
import json
import math
import os
import queue
import re
import signal
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from strata_control import engine_component  # noqa: E402
from strata_control import vision_reader  # noqa: E402
from strata_control import draft_layer  # noqa: E402
from strata_control import drafting  # noqa: E402
from strata_control import user_args  # noqa: E402
from strata_control import gpu_roles  # noqa: E402
from calibrate_driver import profile as machine_profile  # noqa: E402  (the machine tuning profile's reader, CFG-6)
from serve import logit_bias as bias_api  # noqa: E402
from serve.engine_stats import EngineLog, EngineStats  # noqa: E402
from serve import logctx  # noqa: E402
from serve import lifeline  # noqa: E402
from serve import ranks  # noqa: E402
from serve import turbo_live  # noqa: E402
from serve.engine_client import EngineClient, EngineGone  # noqa: E402  (P5 item 3: the connection's owner)
def popen(what: str, args: list, role: str = "engine", **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError."""
    try:
        return lifeline.popen(args, role, **kw)       # a child that cannot outlive this server (serve/lifeline.py)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise

# How long close() gives the engine at each step of ending it (seconds). Module values so that a test can shorten
# them.  There is no terminate step: the QFN engine ignores SIGTERM under --serve by design (it installs SIG_IGN -
# engine_args), so terminate was always a wait that could not succeed (P125a: its 5 s were wasted every time).
ENGINE_QUIT_WAIT_S, ENGINE_KILL_WAIT_S = 20, 20
# P124s: after a fatal #267 line the pump gives the engine this many seconds to end ITSELF before it kills.  The
# engine's timed-out-verify ERR paths now exit the process on their own (a not-drained GPU: _Exit right after the
# ERR, never unwinding onto the stuck stream), so the normal wait is milliseconds and the reload says "exit code 1"
# instead of the pump's preemptive SIGKILL (-9, the 1.2.4 mortar box).  Only an engine that will not leave by
# itself (an older build) waits out this grace and gets killed then, as before.  Review F5 (report open question 3):
# SAGUARO_FATAL_EXIT_S overrides it for deployments (same fallbacks as SAGUARO_SHUTDOWN_S; 0 = kill at once, the
# pre-P124s shape); the module value stays plain so a test can shorten it.  A fatal engine nothing closes idles
# inside this grace until close()'s QUIT reaps it.
try:
    ENGINE_FATAL_EXIT_S = max(0.0, float(os.environ.get("SAGUARO_FATAL_EXIT_S", "") or 10.0))
except ValueError:
    ENGINE_FATAL_EXIT_S = 10.0
def shutdown_budget_s() -> float:
    """SAGUARO_SHUTDOWN_S (default 15): the seconds the whole server-side shutdown gives the engine to end on its
    own - the QUIT grace; past it close() goes straight to SIGKILL.  0 ends the engine at once.  Bad values fall
    back to the default; ENGINE_KILL_WAIT_S still bounds the wait for the kill to be reaped."""
    try:
        return max(0.0, float(os.environ.get("SAGUARO_SHUTDOWN_S", "") or 15.0))
    except ValueError:
        return 15.0

# issue #4: the exit save's budget, the engine's rule (session_dir.hpp exit_save_budget_s) - what is left to write over the
# session folder's rate (100 MB/s, a slow SATA disk's, when nothing is measured), +50 %, +5 s, in 10-600 s.  The engine
# says its own figure at QUIT (INFO exit_save_s=...); this one sizes the start's check of the supervisor's stop timeout.
EXIT_SAVE_ASSUMED_RATE, EXIT_SAVE_MIN_S, EXIT_SAVE_MAX_S = 100e6, 10.0, 600.0
# freeing the engine's memory after the save (unpinning host memory is the slow part: issue #4's ~15 GB outlived a 20 s
# wait after SIGKILL): a second per GiB it holds, +10 s, at most 600 s
RELEASE_S_PER_GIB, RELEASE_BASE_S, RELEASE_MAX_S = 1.0, 10.0, 600.0
def exit_save_budget_s(nbytes: float, rate: float = 0.0) -> float:
    r = rate if rate > 0 else EXIT_SAVE_ASSUMED_RATE
    return min(EXIT_SAVE_MAX_S, max(EXIT_SAVE_MIN_S, float(nbytes) / r * 1.5 + 5.0))

def release_budget_s(nbytes: float) -> float:
    return min(RELEASE_MAX_S, RELEASE_BASE_S + max(0.0, float(nbytes)) / (1 << 30) * RELEASE_S_PER_GIB)

def process_rss_bytes(pid: int) -> int:
    """Linux: the process's resident memory (/proc/<pid>/status VmRSS, pinned memory included); 0 elsewhere."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0

def exit_save_timeout_arg(cfg: dict) -> list:
    """The config's "exit_save_timeout_s" ("auto", the default: the engine's own estimate; or seconds) as the engine's
    --session-dir-exit-s, unless the args carry one."""
    v = cfg.get("exit_save_timeout_s")
    if v is None or "--session-dir-exit-s" in (cfg.get("args") or []):
        return []
    if isinstance(v, str) and v.strip().lower() == "auto":
        return []
    try:
        x = float(v)
    except (TypeError, ValueError):
        print(f'[saguaro] "exit_save_timeout_s": {v!r} is neither "auto" nor seconds: auto', flush=True)
        return []
    return ["--session-dir-exit-s", f"{max(0.0, x):g}"]

def parse_systemd_span(text: str) -> float | None:
    """systemd's time span ("2min", "1min 30s", "600ms", "infinity", "90") in seconds; None: unreadable."""
    t = (text or "").strip()
    if not t:
        return None
    if t == "infinity":
        return float("inf")
    units = {"us": 1e-6, "ms": 1e-3, "s": 1.0, "sec": 1.0, "min": 60.0, "m": 60.0, "h": 3600.0, "hr": 3600.0,
             "d": 86400.0}
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)\s*([a-z]*)", t):
        if unit and unit not in units:
            return None
        total += float(num) * units.get(unit or "s", 1.0)
    return total

def systemd_stop_timeout() -> tuple[str, float] | None:
    """(unit, TimeoutStopSec in seconds) of the systemd service this server runs in (directly, or under llama-swap's
    unit: its stop timeout covers this process too); None when not under systemd or unreadable."""
    if not os.environ.get("INVOCATION_ID") or not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            units = [seg for line in f for seg in line.strip().split("/") if seg.endswith(".service")]
        if not units:
            return None
        unit = units[-1]
        out = subprocess.run(["systemctl", "show", "-p", "TimeoutStopUSec", "--value", unit], capture_output=True,
                             text=True, timeout=5)
        span = parse_systemd_span(out.stdout)
        return (unit, span) if span is not None else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

def stop_time_note(info: dict, rss: int, found=None) -> str | None:
    """issue #4: the stop a full context needs (its K/V written at the assumed rate, then the memory freed) against the
    supervisor's stop timeout - a warning line when systemd's is shorter, None when it is long enough or unknown."""
    try:
        full = int(info.get("kv_bytes_token") or 0) * int(info.get("context") or 0)
    except (TypeError, ValueError):
        return None
    if full <= 0:
        return None
    need = exit_save_budget_s(full) + release_budget_s(rss)
    found = systemd_stop_timeout() if found is None else found
    if not found or found[1] >= need:
        return None
    unit, have = found
    return (f"WARNING: {unit}'s stop timeout (TimeoutStopSec, {have:.0f} s) is shorter than a stop with a full context "
            f"can take here (~{need:.0f} s: its {full / 1e9:.1f} GB saved at an assumed {EXIT_SAVE_ASSUMED_RATE / 1e6:.0f} "
            f"MB/s, then {rss / 2**30:.0f} GiB of memory freed) - systemd would kill the engine mid-save. Raise it "
            f"(TimeoutStopSec={max(120, int(need // 60 + 1) * 60)} in the unit or a drop-in), or set "
            f'"exit_save_timeout_s" in the config to a budget that fits')

def rttime_limit_note() -> str:
    """#3238: Linux only. A hard RLIMIT_RTTIME that is not unlimited (PipeWire's client module sets it to 0 when rtkit is
    missing; every program started from that desktop inherits it) makes the kernel SIGKILL a process as soon as it
    checks a thread with an armed CPU timer, with no OOM kill and no message. Returns one sentence naming the cause and
    the fix, or "" when the limit is unlimited, the platform has no such limit or it cannot be read."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    except (ImportError, AttributeError, OSError, ValueError):
        return ""
    if hard == resource.RLIM_INFINITY:
        return ""
    return (f"This session has a real-time CPU limit (RLIMIT_RTTIME hard limit {hard}; the desktop's audio system sets "
            "it to 0 when rtkit is not installed). Linux can then end a program with signal 9 for no visible reason. "
            "Install rtkit, or start the engine outside the desktop session's limits, for example: "
            "systemd-run --user --collect -p LimitRTTIME=infinity -- saguaro-qfn --serve ...")

def end_leftover_engines(exe: str) -> None:
    """Before an engine starts: end the ones a lost server left running (strata_control/procs.py). Only a process
    this install recorded whose starter is gone, or an orphan of exactly this executable running --serve, and only
    after its PID, start time and command line are checked again at the moment of the signal. Never raises."""
    if os.environ.get("SAGUARO_KEEP_LEFTOVERS") == "1":
        return
    try:
        from strata_control import procs
        say = lambda text: print(text, flush=True)        # noqa: E731
        procs.end_leftovers(say=say)
        procs.end_orphans(exe, say=say)
    except Exception as e:  # noqa: BLE001 - a failed check must not stop a start
        print(f"[saguaro] could not check for engines left by an earlier run: {type(e).__name__}", flush=True)

_SERVER_STARTED = time.time()      # when this server process started: a file older than that cannot be one this
def _open_paths_in(dir_path: Path) -> set:
    """The realpaths of `dir_path`'s *.tmp files some process has open right now.  A /proc scan (Linux): a
    session dir's tmp files are written by this install's own engines - same user, so their fd links are
    readable here.  No /proc (Windows, macOS) or an unreadable /proc: the empty set, and the age rule alone
    decides (this run's engines are younger than the server, one server per session dir is the layout)."""
    try:
        targets = {os.path.realpath(str(p)) for p in dir_path.glob("*.tmp") if p.is_file()}
    except OSError:
        return set()
    held: set = set()
    if not targets:
        return held
    proc = Path("/proc")
    if not proc.is_dir():
        return held
    try:
        pids = [q for q in proc.iterdir() if q.name.isdigit() and q.name != str(os.getpid())]
    except OSError:
        return held
    me = str(os.getpid())
    for q in pids:
        if q.name == me:
            continue
        fds = q / "fd"
        try:
            entries = [str(fd) for fd in fds.iterdir()]
        except OSError:
            continue                                     # exited since the listing, or not ours to read
        for fd in entries:
            try:
                r = os.path.realpath(fd)
            except OSError:
                continue
            if r in targets:
                held.add(r)
    return held

def clean_stale_session_tmp(session_dir, started: float | None = None) -> int:
    """issue #1 item 4: servers killed while testing left hidden half-written .*.tmp files in the session dir -
    the conversation writer writes ".<name>.<hex>.tmp" first (engines/qfn/src/core/conversation_file.cpp) and
    the session log "<name>.<hex>.tmp" (session_log.cpp), renaming into place only on success, and the
    session-dir scan reads .session / .session.log files only, so the tmp ones are never reclaimed: ~10 GB on
    the reporter's box.  At every engine start: remove those older than this server process started (this run's
    engine writes newer ones) that no process holds open, and print the one line saying what was freed.
    Returns the bytes freed."""
    d = Path(str(session_dir))
    started = _SERVER_STARTED if started is None else started
    try:
        victims = [p for p in d.glob("*.tmp") if p.is_file()]
    except OSError:
        return 0
    if not victims:
        return 0
    held = _open_paths_in(d)
    freed, n = 0, 0
    for p in victims:
        try:
            st = p.stat()
        except OSError:                                  # vanished under us
            continue
        if st.st_mtime >= started or os.path.realpath(str(p)) in held:
            continue                                     # written (or touched) since this server began / still open
        try:
            p.unlink()
        except OSError:                                  # permission or vanished: leave it for the next start
            continue
        freed += st.st_size
        n += 1
    if n:
        print(f"[saguaro] sessions: cleaned {n} of {len(victims)} .tmp files, older than this server's start "
              f"({freed / 1e9:.1f} GB freed) in {d}", flush=True)
    return freed

# Opt-in SAGUARO_BATCH_WRAP_SPILL=1 (server env or the config's "env"): the tokens the engine generated past a budget's stop
# join the wrap-up under --batch too, so the continuation extends what the slot holds instead of reading it all again
BATCH_WRAP_SPILL = os.environ.get("SAGUARO_BATCH_WRAP_SPILL", "") == "1"
# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0
# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v

# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# SAGUARO_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("SAGUARO_ENGINE_STALL_S", 90.0)
# --batch: new requests take the control lines (one prompt read at a time) short prompts first: a prompt of at most
# SAGUARO_ADMIT_SHORT_FIRST tokens goes before longer ones (opt-in; unset or 0: whoever gets the lock first), and a
# longer one that waited SAGUARO_ADMIT_MAX_WAIT_S (default 30) counts as short.  A chat question then waits for the one
# read in progress, not for every agent read that came before it.
try:
    ADMIT_SHORT_FIRST = max(0, int(os.environ.get("SAGUARO_ADMIT_SHORT_FIRST") or 0))
except ValueError:
    ADMIT_SHORT_FIRST = 0
ADMIT_MAX_WAIT_S = _timeout_env("SAGUARO_ADMIT_MAX_WAIT_S", 30.0) or 0.0
# P4 (SAGUARO_PRIORITY_READS; serve/server.py's priority_reads_on is the server's copy - the same name and words,
# read at decision time so a test can flip it per run, and the engine process gets the same name through the
# inherited environment).  On: this driver's read queue orders its waiters by the request's queue level (a high
# request's read goes first), a lower-priority read gives way - BYIELD, keeping what it read - when a high request
# arrives for the lines, and a high read never gives way.  Off (the default): the reads schedule exactly as before;
# the flag is the whole feature's opt-in.
PRIO_LOW, PRIO_NORMAL, PRIO_HIGH = 0, 1, 2      # (matching serve/server.py's PRIORITY_LOW / PRIORITY_NORMAL / PRIORITY_HIGH)


def priority_reads_on() -> bool:
    """SAGUARO_PRIORITY_READS on (the driver's copy of serve/server.py's priority_reads_on: this driver runs in the
    server's own process, and the engine child reads the same name itself)."""
    return str(os.environ.get("SAGUARO_PRIORITY_READS") or "").strip().lower() in ("1", "on", "true", "yes")
STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen
STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window
def engine_frozen(base: tuple[float, int], now: tuple[float, int]) -> bool:
    """#1317: True when two (cpu seconds, io bytes) samples of the engine show no work between them."""
    return (now[0] - base[0]) <= STALL_CPU_EPS_S and (now[1] - base[1]) <= STALL_IO_EPS_B

VISION_READY_S = _timeout_env("SAGUARO_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("SAGUARO_VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("SAGUARO_ENGINE_READY_S", 900.0)
class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""

class ClientGone(Exception):
    """#1999: the client hung up while its request was being prepared (an image URL downloading, a picture encoding or
    waiting for its turn): nothing is left to answer."""

class QueueWaitExpired(RuntimeError):
    """An inference call waited too long for its first engine turn."""

class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""

class EngineNonFinite(ValueError):
    """#879: the engine's DONE (or a slot's BDONE) said `nonfinite`: a window's logits held a NaN or an infinity.  The
    engine wrote none of that window's tokens and drops every cached state that may carry the poison, so its next
    request reads the prompt from token 0.  Service.run sends a request that had produced nothing yet once more, and
    ends one that had started (as "length").  A ValueError, so a stream that has started reports it as an error event."""

class EngineOutOfVram(EngineNonFinite):
    """The LAST RESORT memory refusal (D-053, Ken 12-18): allowed ONLY where nothing could make the request viable -
    every give-way exhausted (the expert cache at its working minimum, the idle conversations parked, nothing running
    that will finish and give memory back) and the only other outcome an OOM kill.  The one site that raises it is
    _leave_slot's bound (pinned by serve/test_delete_qe_refusals.py); a DONE / BDONE's `vram` word or an ERR / BRE's
    memory text is NOT this: the engine WAITS and PAUSES for memory (BWAIT / BPAUSE, the interim line protocol's
    heartbeats) and never ends a request for it, so those words reach the request as the engine's own ValueError,
    never re-cast into a memory refusal."""

class EngineOutOfRam(EngineOutOfVram):
    """The LAST RESORT memory refusal for RAM (D-053): as EngineOutOfVram - the one site is _leave_slot's bound (a
    conversation whose context could not be pinned in RAM after the engine's give ran to its end)."""

def engine_refusal(message: str) -> ValueError:
    """The engine's ERR / BRE text as the exception the request ends with.  A memory word in it is no memory refusal
    (D-053: the memory classes are the last resort only - _leave_slot's bound; the ERR set's Removed list, CTX-1 /
    D-038): the engine WAITS and PAUSES for memory (BWAIT / BPAUSE, the interim line protocol's heartbeats) and never
    ends a request for it, so the text is the request's ValueError like any other engine word - never re-cast as a
    no-VRAM / no-RAM class."""
    return ValueError(message)

class ContextTooLong(ValueError):
    """PLAN-room-wait-bound: a request no slot has memory for whose conversation cannot fit the engine's context even
    with it to itself - waiting for room can never answer it.  A ValueError with the server's context_length_exceeded
    code (#432's, serve/server.py's ContextOverflow), so the client is told the sizes and not kept waiting."""
    code = "context_length_exceeded"


def memory_end_note(figures: list[str]) -> str:
    """The answer's last line when the engine ended it for memory (`BWAIT <slot> memory_end key=value ...`)."""
    v = dict(f.split("=", 1) for f in figures if "=" in f)
    n = {k: int(x) for k, x in v.items() if x.lstrip("-").isdigit()}
    said = ""
    if n.get("available_mib", -1) >= 0:
        said = (f" The machine had {n['available_mib']:,} MiB of RAM available, of which {n.get('reserve_mib', 0):,} MiB is "
                f"kept free for the system; the conversations hold {n.get('context_mib', 0):,} MiB.")
    return (f"(The answer was stopped at {n.get('tokens', 0):,} tokens of context: no memory for it to grow for "
            f"{n.get('waited_s', 120)} s, and nothing left that could give some.{said} The conversation is kept - free "
            "some memory and ask it to continue.)")


def raise_bad_finish(finish) -> None:
    """The request's end the engine reported as a failure of its own: #879's non-finite logits.  The memory ends
    (`vram`, `ram`) are gone from here (the ERR set's Removed list, CTX-1; D-053): the engine waits for memory
    (BWAIT / BPAUSE) and never ends a request for it, so a stray `vram` / `ram` here raises nothing - the memory
    classes are the last resort only (_leave_slot's bound)."""
    if finish == "nonfinite":
        raise EngineNonFinite("the engine's logits became non-finite (#879)")

class SessionRefused(ValueError):
    """Disk sessions: the engine refused or failed a SAVE / RESTORE and is still in step (`SERR <kind> <published>
    <reason>`).  `kind` is the engine's category - invalid (400), storage (507), memory (503), io (500); `published`:
    a save whose new file already replaced the old one before a later step (the folder flush) failed."""

    STATUS = {"invalid": 400, "storage": 507, "memory": 503, "io": 500}

    def __init__(self, kind: str, message: str, published: bool = False):
        super().__init__(message)
        self.kind = kind if kind in self.STATUS else "io"
        self.published = published

    @property
    def status(self) -> int:
        return self.STATUS[self.kind]

class EngineStuck(RuntimeError):
    """The engine process did not end after QUIT and kill: the server keeps it (and says so) rather than reporting
    its GPU and RAM as given back."""

ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)"
    r"(?: \(the first token only: batch slot (?P<moved>\d+) writes the rest\))?")
_stop_note_said = False         # stop_time_note: said once a server
_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs StrataEngine.__init__ again)
DRAFT_HEAD_FAIL = "the draft head does not fit"
DRAFT_HEAD_HINT = ("a smaller draft vocabulary needs less VRAM: --draft-vocab cyrillic (English, code and the Cyrillic "
                   "script) or --draft-vocab en (English and code, ~215 MiB less than the default). Start once with "
                   "it - START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                   "keeps it; or a smaller --context in setup.")
def start_failure_hint(log: str | None, offset: int) -> str:
    """#474: what to change when the engine stopped at the start because the MTP draft head did not fit the VRAM
    left: the engine's own `saguaro mtp:` lines after that failure (0.1.36+: what it needs, what is free, the smaller
    subsets), else the same advice in words for an older engine.  "" for any other failure: the log says why."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [x.strip()[len("saguaro mtp: "):] for x in text.splitlines()
            if logctx.unstamp(x).strip().startswith("saguaro mtp: ") and ("draft head over" in x or "hint:" in x)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)

def start_log_text(log: str | None, offset: int, limit: int = 1 << 20) -> str:
    """Everything this engine start has written to the log so far (at most `limit` bytes), "" when there is no log."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, offset))
            return f.read(limit).decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""

def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [x.rstrip() for x in lines if x.strip()][-n:]
    if not lines:
        return ""
    return "\nthe engine log's last lines:\n" + "\n".join("  " + x for x in lines)

# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)
_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero", 0xC0000096: "privileged instruction"}
def engine_exit_words(rc: int | None) -> str:
    """What a process's exit status says, in words: "killed by signal 4 (SIGILL, Illegal instruction)" (a negative status
    on Linux / macOS), a Windows NTSTATUS crash code, or "exit code N".  "" when there is no status."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"

def engine_crashed(rc: int | None) -> bool:
    """True when the engine process was ended by the system (an illegal instruction, a bad memory access, the
    out-of-memory killer, a missing DLL ...) rather than leaving by itself: nothing a second try fixes."""
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in {int(getattr(signal, n)) for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                       if hasattr(signal, n)}
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000      # an NTSTATUS error code

def cpu_isa_words() -> tuple:
    """(text, missing): the CPU's model and which of AVX / AVX2 / FMA / F16C it reports (Linux: /proc/cpuinfo), and the
    ones of those it lacks.  ("", []) where it cannot be read."""
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return "", []
    model = next((x.split(":", 1)[1].strip() for x in text.splitlines() if x.lower().startswith("model name")), "")
    flags = next((x.split(":", 1)[1].split() for x in text.splitlines() if x.lower().startswith("flags")), [])
    have = ", ".join(f"{f} {'yes' if f in flags else 'NO'}" for f in ("avx", "avx2", "fma", "f16c", "avx512f"))
    missing = [f for f in ("avx", "avx2", "fma", "f16c") if f not in flags]
    return f"{model or 'this CPU'} ({have})", missing

def start_log_tail_lines(log: str | None, offset: int, n: int = 20) -> list:
    """P125m phase 2: the same last n lines start_log_tail shows, as a list - for the crash page, which draws the
    engine's own lines one per row beside its exit code ("" dropped, each line trimmed to 500 characters)."""
    tail = start_log_tail(log, offset, n)
    head = "\nthe engine log's last lines:\n"
    if not tail or not tail.startswith(head):
        return []
    return [x.strip()[:500] for x in tail[len(head):].splitlines() if x.strip()]

def start_exit_note(rc: int | None, exe=None) -> str:
    """The sentence the start error carries about how the engine process ended (the engine log is silent when the
    system ends it): "" without a status, else a line, with the CPU's AVX flags after an illegal instruction."""
    words = engine_exit_words(rc)
    if not words:
        return ""
    note = f"\nthe engine process ended: {words}"
    try:                                            # 0xC0000135: say which DLL (the loader prints nothing)
        from serve.loader_diag import missing_note
        note += missing_note(rc, exe)
    except Exception:
        pass
    if rc is not None and ((rc < 0 and os.name != "nt" and -rc == int(getattr(signal, "SIGILL", 4))) or
                           (rc & 0xFFFFFFFF) == 0xC000001D):
        isa, missing = cpu_isa_words()
        note += "\n  An illegal instruction: the engine ran an instruction this CPU cannot execute"
        if isa and missing:
            note += f" ({', '.join(m.upper() for m in missing)} missing; {isa})"
        elif isa:
            note += f"; the CPU reports AVX, AVX2, FMA and F16C ({isa}), so this is a bug in the engine"
        note += ".  Please report it with the CPU model (github.com/Niko1221/Strata/issues)."
    return note

def start_log_marks(log: str | None, offset: int) -> list:
    """The GPU runtime failure texts (TRANSIENT_START_MARKS) this start wrote to the log: what lets a retry notice say the
    GPU runtime failed.  [] when none, or no log."""
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return []
    return [m for m in TRANSIENT_START_MARKS if m in text]

# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (SAGUARO_START_RETRIES, default 3; 0: never).
TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")
START_RETRIES = max(0, int(os.environ.get("SAGUARO_START_RETRIES", "3") or 0))
def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not logctx.unstamp(x).startswith("[saguaro]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)

def echo_requests(log_path: str, offset: int) -> None:
    """SAGUARO_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[saguaro] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]) +
                      (" (first token only: batch slot %s writes the rest)" % m["moved"] if m["moved"] else ""),
                      flush=True)

def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."

OPENS_BROWSER = False        # set in main() when the server was started with --open: only then may a message say a browser opens
def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[saguaro] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[saguaro] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window"
                                 + ("; the browser opens when it is ready." if OPENS_BROWSER else "; the server says when it is ready."))
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[saguaro] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[saguaro] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[saguaro] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[saguaro] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)

_BTRACE = bool(os.environ.get("SAGUARO_BATCH_TRACE"))
def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)

EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


def _eos_ids_from_args(args: list) -> set | None:
    """The --eos-ids the engine is started with (glimmer-video-bounds-144 item 4: the driver's stop check must
    name the engine's own stops, not only the defaults), as the engine parses it (its parse_i64_list: ids
    separated by commas or spaces).  None when the run names none - or names one the engine would refuse at
    its start (then the engine never comes up, and the driver keeps its defaults)."""
    for i, a in enumerate(args):
        if a == "--eos-ids" and i + 1 < len(args):
            out = set()
            for tok in args[i + 1].replace(",", " ").split():
                try:
                    v = int(tok)
                except ValueError:
                    return None
                if v < 0:
                    return None
                out.add(v)
            return out or None
    return None
# a batch slot's own lines, routed to its queue: its tokens and end, and (SAGUARO_SLOT_ADMIT) its admission's read
# progress (BRP), its start or not (BRA <slot> <1|0>) and a refusal (BRE); plus the P3 interim pause/wait lines
# (ARCH 1.2, PLAN-p3-line-protocol item 5): BPAUSE/BRESUME/BWAIT are slot lines too - the pump records and logs
# them first (_pause_line), and the request whose slot they name reads them as heartbeats carrying the reason
SLOT_LINES = ("BT ", "BDONE ", "BRP ", "BRA ", "BRE ", "BPAUSE ", "BRESUME ", "BWAIT ")
# The P3 interim line protocol (ARCH 1.2): `BPAUSE <slot> <cause> <bytes>` (the engine paused that slot's
# conversation), `BRESUME <slot> <paused_ms>` (it resumed), `BWAIT <slot> <reason>` (an admission or growth is
# waiting).  Causes / reasons: memory, game, vision, card_in_use, deadlock_break.  A paused conversation keeps its
# slot index (P3-BREAKDOWN Q8): BPAUSE does NOT free the server's slot record - only BDONE frees it, as today.
PAUSE_LINES = ("BPAUSE ", "BRESUME ", "BWAIT ")
# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")
# PLAN-p124x (d): a timed-out window whose GPU waits DRAINED and whose verifier re-armed (the note the
# engine prints, released_note/timed_out_note in verify.cpp) says the card is clean: the request ends with
# this error instead of the pump's SIGKILL of a process that is ending itself, and the verifier can take
# another window. What it does NOT yet do (review F-A): keep this process to the next request. Every serve
# path that prints a timed-out ERR returns 1 out of the request loop (the solo prompt read and the solo
# decode window, the batch step and a batch_fatal prompt read in generate.cpp), so the engine exits seconds
# after this line, "the engine had stopped" is logged and a reload follows - the one-minute reload the
# 9070 XT box saw on every #267 is avoided only once those paths return to stdin on the re-armed shape.
# The rule here is the protocol's half: never SIGKILL a recovered line, and a recovered line means what it
# says. "did not finish within 5 s", a split verifier's still-closed note, and every "an earlier window
# never finished" still invalidate the engine, and so does a timed-out line with no note at all.
# P124s (the 1.2.4 mortar -9): an invalidated engine now ENDS ITSELF. The not-drained shape leaves a spin kernel
# on the card, and unwinding onto it hangs every stream sync (~Verifier, cudaFree), which is why the pump used to
# preempt with SIGKILL (exit -9, "the engine had stopped (exit code -9)"). The engine's timed-out ERR paths check
# the same note (verify_err_stuck_gpu, verify.cpp) and _Exit right after the ERR line, as the CUDA-fault branch
# already did; the pump's kill became a fallback: after publishing EOF it waits ENGINE_FATAL_EXIT_S for the
# process, and only kills one that will not leave (an older build ends -9 as before, but after its requests have
# already ended on the EOF). The reload's line now reads "the engine had stopped (exit code 1)".
# The version coupling (review F4): the finished-note means recovered only because the engine printing it is
# THIS tree's - qfn_engine.py is extracted from this very file and ships with the engine binary it drives,
# and that engine prints the note only once its verifier really re-armed (F3). Pairing this server with an
# older engine (which poisoned even a drained window under the same words) is not "safe" the other way: it
# keeps an engine whose next request then dies on "an earlier window never finished" - one extra failed
# request before the restart. Keep the server and the engine from one build.
RECOVERED_267 = "released and the GPU finished (#267)"
def fatal_engine_line(line: str) -> bool:
    """True for the engine's #267 words that mean the verifier cannot take another window."""
    if not line.startswith(FATAL_PREFIXES):
        return False
    timed_out = line.startswith("ERR verify: timed out at layer ") or line.startswith("ERR verify batch: timed out at layer ")
    return not (timed_out and RECOVERED_267 in line)

def parse_engine_stage_line(line: str) -> list[dict] | None:
    """Accept only the engine's final, contiguous stage plan (inclusive layer ends)."""
    line = logctx.unstamp(line)
    prefix = "saguaro serve: layer split: layers "
    suffix = ", one hand-off per window"
    if not line.startswith(prefix) or not line.rstrip("\r\n").endswith(suffix):
        return None
    body = line.rstrip("\r\n")[len(prefix):-len(suffix)]
    parts = body.split(", ")
    if not 2 <= len(parts) <= 16:
        return None
    stages, next_layer = [], 0
    for i, part in enumerate(parts):
        match = re.fullmatch(r"([0-9]{1,5})-([0-9]{1,5}) \(CUDA([0-9]{1,2})\)", part)
        if match is None:
            return None
        first, last, ordinal = map(int, match.groups())
        if first != next_layer or last < first or last > 65535 or ordinal > 15:
            return None
        stages.append({"stage": i, "layer_start": first, "layer_end": last,
                       "engine_ordinal": ordinal})
        next_layer = last + 1
    return stages

def read_engine_stage_log(path: str | None, start: int, limit: int = 2 << 20) -> list[dict]:
    """Read this engine start only; oversized/unavailable logs leave placement unknown."""
    if not path or start < 0:
        return []
    try:
        with open(path, "rb") as source:
            source.seek(start)
            data = source.read(limit + 1)
    except OSError:
        return []
    if len(data) > limit:
        return []
    for line in reversed(data.decode("utf-8", errors="replace").splitlines()):
        stages = parse_engine_stage_line(line)
        if stages is not None:
            return stages
    return []

def configure_batch_telemetry_env(env: dict, cfg: dict, override: bool | None) -> None:
    """Only an explicit setting changes the inherited opt-in engine environment."""
    choice = override if override is not None else cfg.get("batch_telemetry")
    if choice is True:
        env["SAGUARO_BATCH_TELEMETRY"] = "1"
    elif choice is False:
        env.pop("SAGUARO_BATCH_TELEMETRY", None)

def parse_batch_window_sample(line: str) -> dict | None:
    """Read an opt-in engine BSTAT sample; rows are verifier work, not emitted tokens."""
    if len(line) > 80:
        return None
    match = re.fullmatch(r"BSTAT ([1-9][0-9]{0,8}) ([1-9][0-9]{0,9}) "
                         r"([1-9][0-9]{0,9}) ([1-9][0-9]{0,9})\r?\n?", line)
    if match is None:
        return None
    windows, rows, active, elapsed_ms = map(int, match.groups())
    if rows > windows * 8 or active > rows or elapsed_ms > 86_400_000:
        return None
    return {"windows": windows, "processed_rows": rows, "active_rows": active,
            "elapsed_ms": elapsed_ms}

def parse_stage_in_flight_sample(line: str) -> dict | None:
    """Read bounded PSTAT host scheduling spans; these are not GPU utilization."""
    if len(line) > 256 or re.fullmatch(
            r"PSTAT (?:[2-9]|1[0-6]) [1-9][0-9]{0,10}(?: (?:0|[1-9][0-9]{0,10})){2,16}\r?\n?", line) is None:
        return None
    parts = line.strip().split(" ")
    stages, elapsed_us = int(parts[1]), int(parts[2])
    in_flight_us = [int(value) for value in parts[3:]]
    if len(in_flight_us) != stages or elapsed_us > 86_400_000_000 or \
            any(value > elapsed_us for value in in_flight_us):
        return None
    return {"elapsed_us": elapsed_us, "in_flight_us": in_flight_us}

def human_bytes(n: int) -> str:
    """1536 -> "1.5 KB" ... 2959000000 -> "2.96 GB" (decimal, as disks are sold)"""
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.{2 if n < 10 * size else 1 if n < 100 * size else 0}f} {unit}"
    return f"{n} B"

def article(n: int) -> str:
    """ "an" before a number spoken with a vowel sound (8, 11, 18, 80-89, 800-899, 8,000, 11,000, 18,000, ...)"""
    head = f"{n:,}".split(",")[0]
    return "an" if head.startswith("8") or head in ("11", "18") else "a"

def session_event_text(f: dict, state: dict | None) -> str | None:
    """--session-dir: one engine event (sess_event=... key=value fields) as a line for people."""
    what, why = f.get("sess_event"), f.get("sess_why", "")
    tokens, size, ms = int(f.get("sess_tokens") or 0), int(f.get("sess_bytes") or 0), float(f.get("sess_ms") or 0)
    conv = f"{article(tokens)} {tokens:,}-token conversation"
    took = f"{human_bytes(size)}, {ms / 1000:.1f} s"
    if what == "opened":
        n = (state or {}).get("files")
        return f"{n if n is not None else 'the'} saved conversation{'' if n == 1 else 's'}, {human_bytes(size)} on disk"
    if what == "wrote":
        if why == "appended":                           # an appending session file: only what changed was written
            return f"saved {conv} to disk: {human_bytes(size)} appended to its file ({ms / 1000:.1f} s)"
        where = {"exit": "on shutdown", "direct": "straight from the GPU (its RAM copy was not kept)",
                 "background": "in the background"}.get(why, "")
        return f"saved {conv} to disk {where} ({took})".replace("  ", " ")
    if what == "turn_saved":                            # SAGUARO_TURN_SAVE: where it sits (main / slotN), no park
        return f"saved {conv} after its turn ({why}): {human_bytes(size)} appended ({ms / 1000:.1f} s, in the background)"
    if what == "turn_skipped":
        return f"could not append the turn of {conv} ({why}); its next turn is saved whole"
    if what == "turn_dropped":                          # save-tuning: a turn save the policy dropped - the
        return (f"dropped the turn save of {conv} ({why}); "
                f"its next save re-bases on the file")   # write-behind delay (went on / went away), the minimum
    if what == "ckpt_use":                              # length, or the day's write budget (PLAN-save-tuning)
        kinds = {"disk_live": "the whole conversation from disk",   # the checkpoint kind a restore actually used
                 "disk_ckpt": "a checkpoint read back from disk",   # (the disk saves' checkpoint density,
                 "slot_grid": "the checkpoint a slot keeps",        # SAGUARO_CKPT_SPREAD, is set from these)
                 "rewind": "its own reply rewritten"}
        return f"restore used {kinds.get(why, why)}"
    if what == "dropped":                               # the parked cache gave RAM back (park_policy.hpp)
        reasons = {"pressure": "the host is short of RAM", "budget": "the live conversations need its room",
                   "idle": "it was idle past the limit",
                   "unsaved": "the host is out of RAM - it was NOT on disk yet, its next turn reads the prompt again"}
        return f"released {conv} parked in RAM ({human_bytes(size)}): {reasons.get(why, why)}"
    if what == "read":
        return f"reading {conv} back from disk ({took})"
    if what == "parked":
        return f"parked {conv} in RAM ({took})"
    if what == "restored":
        if why == "disk":
            return f"switched to {conv} from disk ({ms / 1000:.1f} s onto the GPU)"
        return f"switched to {conv} parked in RAM ({ms / 1000:.1f} s)"
    if what == "write_failed":
        return f"could not save {conv} (see the engine log)"
    if what == "deleted":
        cap = state or {}
        reasons = {"superseded": f"replaced an older copy of {conv}",
                   "age": f"removed {conv} unused for {cap.get('max_age_days', '?')} days",
                   "lru": f"removed the least recently used conversation ({tokens:,} tokens) to stay under "
                          f"{human_bytes(cap.get('max_bytes', 0))}",
                   "count": f"removed the least recently used conversation ({tokens:,} tokens): the folder holds at "
                            f"most {cap.get('max_files', '?')} conversations",
                   "foreign": "removed a file saved by another model or other settings",
                   "stray": "removed a save an earlier run did not finish",
                   "unreadable": "removed an unreadable conversation file"}
        return f"{reasons.get(why, f'removed {conv}')} ({human_bytes(size)})"
    return None

# PLAN-port-conv-reuse: an agent client sends our reply back re-rendered, and the prompt's token prefix breaks.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>|<thinking>.*?</thinking>", re.S)


def reply_words(msg) -> str:
    """An assistant message as one line of words, for comparing two spellings of the same reply: the reasoning out
    (a client sends the conversation back without the reasoning_content it showed while thinking), every run of
    whitespace folded to a single space, a tool call's arguments as JSON with the keys sorted (a client re-orders
    them).  Two spellings of one answer agree; another answer does not."""
    if not isinstance(msg, dict):
        return ""
    text = msg.get("content")
    if isinstance(text, list):                       # (the content-parts form: {"type": "text", "text": ..})
        text = " ".join(p.get("text") or "" for p in text if isinstance(p, dict))
    words = " ".join(_THINK_BLOCK_RE.sub(" ", str(text or "")).split())
    calls = []
    for c in msg.get("tool_calls") or ():
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        name = str(fn.get("name") or "")
        args = fn.get("arguments", fn.get("input"))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_text": " ".join(str(args).split())}
        calls.append(name + "(" + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str) + ")")
    return (words + " " + " ".join(calls)).strip()


def _kv_float(kv, key, default=0.0):
    try:
        return float(kv.get(key, default))
    except ValueError:
        return default


def parse_done_line(line):
    """A solo `DONE ...` line as the figures dict _parse_done books (None when the line is not a well-formed DONE).
    The tools that start the engine themselves (tools/qfn/speed.py) share this instead of parsing DONE a second way."""
    f = line.split()
    if len(f) < 6 or f[0] != "DONE":
        return None
    try:
        out = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
               "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:
            out.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:
            out.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:
            out.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:
            out.update(prompt_read=int(f[14]))
        if len(f) >= 16:
            out.update(offloaded=int(f[15]))
    except ValueError:
        return None
    for tok in f[16:]:
        key, eq, value = tok.partition("=")
        if eq and key in ("chunk", "experts_streamed", "paused_layer", "paused_chunk", "paused_at"):
            try:
                out[key] = int(value)
            except ValueError:
                pass
    return out


def parse_bdone_line(line):
    """A batch slot's `BDONE <slot> <produced> <finish> <ms> [<hits> <lookups> <drafts accepted> <drafts offered>]`
    as a figures dict (None when the line is not a well-formed BDONE; `generated` is None when the produced field is
    not a digit string, as _apply_bdone keeps the admission's count then).  Shared by the tools that start the engine
    themselves instead of parsing BDONE a second way."""
    f = line.split()
    if len(f) < 5 or f[0] != "BDONE":
        return None
    try:
        out = {"slot": int(f[1]), "generated": int(f[2]) if f[2].isdigit() else None,
               "finish": f[3], "decode_ms": float(f[4])}
    except ValueError:
        return None
    if len(f) >= 9:
        try:
            out.update(hits=int(f[5]), lookups=int(f[6]),
                       drafts_accepted=int(f[7]), drafts_offered=int(f[8]))
        except ValueError:
            pass
    return out


def parse_bra_line(line):
    """A batch slot's admission answer `BRA <slot> 1 prompt=<n> reused=<n> read_ms=<ms> wait_ms=<ms> [stage_ms=<ms>]`
    or `BRA <slot> 0 <reason> [kept=<n>] [more=1] [short_mib=.. available_mib=.. reserve_mib=..]` as a dict
    (None when the line is not a BRA).  Shared by the tools that start the engine themselves."""
    f = line.split()
    if len(f) < 3 or f[0] != "BRA":
        return None
    try:
        slot = int(f[1])
    except ValueError:
        return None
    if f[2] == "1":
        kv = dict(x.partition("=")[::2] for x in f[3:] if "=" in x)
        return {"slot": slot, "start": True, "prompt": int(_kv_float(kv, "prompt")),
                "reused": int(_kv_float(kv, "reused")), "read_ms": _kv_float(kv, "read_ms"),
                "wait_ms": _kv_float(kv, "wait_ms"), "stage_ms": _kv_float(kv, "stage_ms")}
    if f[2] == "0":
        out = {"slot": slot, "start": False, "why": f[3] if len(f) > 3 else ""}
        for x in f[4:]:
            if x.startswith("kept="):
                try:
                    out["kept"] = max(0, int(x[5:]))
                except ValueError:
                    pass
            elif x == "more=1":
                out["more"] = True
            elif x.startswith(("short_mib=", "available_mib=", "reserve_mib=")) and x.partition("=")[2].isdigit():
                out.setdefault("lack", {})[x.partition("=")[0]] = int(x.partition("=")[2])
        return out
    return None


_TAG_RE = re.compile(r"<\s*\|?\s*/?\s*[A-Za-z][\w:.-]*\s*\|?\s*>")
_THINK_TAG = r"<\s*(?:\|\s*)?(?:/\s*)?\s*\|?\s*think(?:ing)?\s*\|?\s*>"
_THINK_PAIR_RE = re.compile(_THINK_TAG + r".*?" + _THINK_TAG, re.S | re.I)


def _after_last_think_close(text: str) -> str:
    """The text after the last reasoning close (`</think>`, `< |/think|>`, ...): the reasoning is before it."""
    cut = 0
    for m in re.finditer(r"<[^<>]*>", text):
        if re.sub(r"[\s|]", "", m.group(0)[1:-1]).lower().startswith("/think"):
            cut = m.end()
    return text[cut:]


def _fold_words(text) -> str:
    """Words with tags and reasoning blocks out, whitespace folded to single spaces (word boundaries kept)."""
    return " ".join(_TAG_RE.sub(" ", _THINK_PAIR_RE.sub(" ", str(text or ""))).split())


def _canon_value(value):
    """A tool argument as one value: a JSON-looking string (`"2"`, `"true"`) reads as the value it names."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        return parsed if not isinstance(parsed, str) else value
    return value


def _canon_call(name, args) -> tuple:
    return (str(name), tuple(sorted(
        (str(k), json.dumps(_canon_value(v), sort_keys=True, default=str, ensure_ascii=False)) for k, v in args.items())))


def _split_calls(text: str) -> tuple[str, list[str]]:
    """(the text outside the tool-call blocks, the blocks' inner texts) - `<tool_calls>` wrappers are not calls."""
    blocks, first, last_close = [], None, 0
    for m in re.finditer(r"<[^<>]*>", text):
        inner = re.sub(r"[\s|]", "", m.group(0)[1:-1]).lower()
        if inner.startswith("/tool_call") and not inner.startswith("/tool_calls"):
            last_close = m.end()
        elif inner == "tool_call" or inner.startswith(("tool_call:", "tool_call=")):
            if first is None:
                first = m.start()
            blocks.append(m.end())
    if not blocks:
        return text, []
    spans = []
    for start in blocks:
        end = len(text)
        for m in re.finditer(r"<[^<>]*>", text[start:]):
            inner = re.sub(r"[\s|]", "", m.group(0)[1:-1]).lower()
            if inner.startswith("/tool_call") or inner == "tool_call" or inner.startswith(("tool_call:", "tool_call=")):
                end = start + m.start()
                break
        spans.append(text[start:end])
    said = text[:first] + text[last_close:] if last_close > first else text[:first]
    return said, spans


def _parse_call_block(block: str):
    """One call block as (name, arguments): `<function=..><parameter=..>`, `<invoke name=..>`, `<arg_key>` /
    `<arg_value>`, or JSON.  None for a spelling this does not read (the caller then counts, not compares)."""
    m = re.search(r"<function\s*=\s*([^\s>]+)\s*>", block, re.I)
    if m:
        args = {k: v.strip() for k, v in re.findall(
            r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter\s*>", block, re.S | re.I)}
        return _canon_call(m.group(1), args)
    m = re.search(r'<invoke\s+name\s*=\s*["\']([^"\']+)["\']\s*>', block, re.I)
    if m:
        args = {k: v.strip() for k, v in re.findall(
            r"<([A-Za-z][\w:.-]*)\s*>(.*?)</\1\s*>", block[m.end():], re.S)}
        return _canon_call(m.group(1), args)
    pairs = re.findall(r"<arg_key[^>]*>(.*?)</arg_key[^>]*>\s*<arg_value[^>]*>(.*?)</arg_value[^>]*>", block, re.S | re.I)
    if pairs:
        head = block.split("<arg_key", 1)[0]
        name = _TAG_RE.sub(" ", head).split()
        if name:
            return _canon_call(name[0], {k.strip(): v.strip() for k, v in pairs})
    try:
        data = json.loads(block.strip())
    except ValueError:
        return None
    if isinstance(data, dict):
        fn = data.get("function") if isinstance(data.get("function"), dict) else data
        args = fn.get("arguments", fn.get("input", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_text": args}
        if fn.get("name") and isinstance(args, dict):
            return _canon_call(fn["name"], args)
    return None


def _client_call(entry):
    if not isinstance(entry, dict):
        return None
    fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
    args = fn.get("arguments", fn.get("input", fn.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"_text": args}
    if fn.get("name") and isinstance(args, dict):
        return _canon_call(fn["name"], args)
    return None


def reply_carried(msg, written: str) -> bool:
    """Whether the assistant message a client sends back is the reply the engine wrote (`written`, its tokens as text)
    in another spelling: the reasoning left out, the whitespace folded, tags of its own around it.  A changed word, a
    changed tool call (its name or arguments, added or dropped), or text after the last call is another reply - the
    splice must not put the engine's original back in place of an edit.  Calls are compared as a multiset, so a
    client re-ordering them or their arguments still counts as the same reply; a call spelling this does not read is
    counted, not compared, rather than guessed at."""
    if not isinstance(msg, dict) or not isinstance(written, str):
        return False
    content = msg.get("content")
    if isinstance(content, list):
        content = " ".join(p.get("text") or "" for p in content if isinstance(p, dict))
    said, blocks = _split_calls(_after_last_think_close(written))
    client_calls = msg.get("tool_calls")
    if blocks:
        if not client_calls:
            return False
        parsed = [_parse_call_block(b) for b in blocks]
        if all(p is not None for p in parsed):
            client_parsed = [_client_call(c) for c in client_calls]
            if any(c is None for c in client_parsed):
                return False
            return _fold_words(said) == _fold_words(content) and collections.Counter(parsed) == collections.Counter(client_parsed)
        return len(client_calls) == len(blocks) and _fold_words(said) == _fold_words(content)
    if client_calls:
        return False
    return _fold_words(said) == _fold_words(content)


class Turn(list):
    """A request's messages, with its prompt before the pictures' placeholders were expanded: `asked` as the template
    rendered it, `sent` with an earlier reply's own tokens spliced in (the same list when nothing was).  `length`: the
    prompt's as it went to the engine."""
    asked = sent = None
    length = 0


class TurnReuse:
    """PLAN-port-conv-reuse: the engine's own tokens for the turn a client sends back re-rendered.

    An agent client (opencode, Hermes) sends the conversation back with our last reply in it, spelled its own way:
    the reasoning left out, a tool call's arguments in another order, the whole thing inside a wrapper of its own.
    Those tokens are no longer the ones this server's prompt carried, so the prompt's token prefix breaks where the
    reply starts and the engine reads the whole conversation again - 48 s to the first token at 262K, against 0.27 s
    when the prefix holds (upstream Strata #9262, and the stacked #9363).

    One record is one answered turn: the prompt's tokens as they were sent, where the reply begins within them, every
    token the engine made for the reply, and the request's own messages.  The splice:
    when the next request of the same conversation carries that reply back, the tokens between the history and the
    new turn are the engine's own - the client's spelling of our words never reaches the model, and the slot's cache
    serves the whole prompt but the reply's last token.  Anything else - the history moved before the reply, the
    message there is no assistant's, the prompt does not split where the messages do - gets the request's own prompt
    back, exactly as before.  A record is dropped when the engine restarts: with no slot holding anything there is
    nothing to reuse, and a prompt rewritten for no gain is a difference for nothing."""

    KEEP = 8            # turns remembered: a chat's next turn follows its own last one, and a side request's turn
                        # (a title, a summary) must not push the conversation's out of the ring

    def __init__(self, keep: int | None = None):
        self.keep = max(1, int(keep or self.KEEP))
        self.ring: collections.deque = collections.deque(maxlen=self.keep)
        self.lock = threading.Lock()
        self.hits = 0                              # turns whose reply went back in as the engine's own tokens
        self.missed: collections.Counter = collections.Counter()   # why a splice did not happen (a /metrics figure)

    def remember(self, ids, gen, gen_tail, messages, hist=None) -> None:
        """One answered turn: `ids` the prompt's tokens as they were sent, `gen_tail` how many of their last ones are
        the generation prompt's (Service.prepare's _gen_tail), `gen` every token the engine made for the reply,
        `messages` the request's own messages, and - when the call went on after earlier segments of the answer
        (`hist`) - the length of the prompt before those segments.  The record's boundary (where the reply begins) is
        that length less the generation prompt's: a call that ran whole has the original prompt as `ids`, so its
        boundary is `len(ids)` less the tail, but a resumed call's `ids` carry the earlier segments too, and the
        generation prompt is no longer at their end - `len(ids)` less the tail would overestimate the boundary by
        everything written before the last segment, and the next turn's history check would refuse the record.
        Nothing is remembered without all four."""
        ids = [int(t) for t in ids or ()]
        gen = [int(t) for t in gen or ()]
        if not ids or not gen or not messages:
            return
        base = len(ids)
        if isinstance(hist, int) and not isinstance(hist, bool) and 0 < hist <= len(ids):
            base = hist                            # (a resumed call: the prompt before the segments that went on)
        # The next request's prompt is compared with what this one rendered to, not with what was sent: that has the
        # replies' own tokens in it already, and the client spells those replies its own way in every request.
        asked, sent = getattr(messages, "asked", None), getattr(messages, "sent", None)
        if asked and sent:
            if base != messages.length:            # (a resumed call that does not say where it went on from)
                return
            ids = list(sent) + ids[base:]
        else:
            asked = ids[:base]
        tail = max(0, min(int(gen_tail or 0), len(asked) - 1))
        history = (list(sent) if asked and sent else ids[:base])
        with self.lock:
            self.ring.append({"ids": ids, "asked": asked[:len(asked) - tail], "history": history[:len(history) - tail],
                              "gen": gen, "messages": list(messages)})

    def forget(self) -> None:
        """Every record gone (the engine restarted: its slots hold nothing, so there is nothing to reuse)."""
        with self.lock:
            self.ring.clear()

    def ready(self) -> bool:
        """A turn remembered, so a request that carries a reply back is worth splitting for.  A chat that has not
        been answered yet (and any engine but this one's) pays no second render for it."""
        with self.lock:
            return bool(self.ring)

    def splice(self, messages, prompt, head, at, ends=(), text=None) -> tuple[list[int], int] | None:
        """-> (the tokens to send for this request instead of `prompt`, how many of them are the reply's - every
        token the engine made for it), or None for `prompt` as it is.  `messages` the
        request's own, `prompt` its prompt as rendered, `head` the tokens of the same prompt up to and including the
        reply it carries back - the template rendered over those messages with no generation prompt (Service.
        prepare renders it to find where the reply's spelling ends) - and `at` the index of that reply in `messages`
        (Service._reply_index's).  `ends`: the token ids that end a turn; the template's closing of the reply (its
        `<|im_end|>` and newline) goes back in after the engine's tokens, less what they already hold of it.  `text` turns
        the engine's tokens into text: with it, a reply the client edited is not taken for the engine's own (reply_carried).

        Every remembered turn is tried, newest first: a side request of its own (a title, a summary) answered
        between two turns of this chat must not hide the chat's record.  A record whose history ends anywhere but
        just before `at` is not this request's last turn - the chat moved on several turns since - and is passed
        over: splicing at `at` with an older record's tokens would drop what came between.

        When the last reply is not spliced, the replies before it still keep the engine's tokens, up to the newest turn
        remembered: the client's spelling of them would send the whole conversation back to be read from the first of
        them on (the answer is then 0 tokens of the reply's)."""
        with self.lock:
            records = list(reversed(self.ring))
        if not records:
            with self.lock:
                self.missed["nothing remembered"] += 1
            return None
        if not isinstance(messages, list) or not isinstance(prompt, list) or not isinstance(head, list):
            return None
        hn, why, earlier = len(head), None, None
        for rec in records:
            prev, ids, gen, asked = rec["messages"], rec["ids"], rec["gen"], rec["asked"]
            if earlier is None and len(prev) <= at and rec["history"] != asked and prompt[:len(asked)] == asked \
                    and messages[:len(prev)] == prev:
                earlier = rec["history"] + prompt[len(asked):]
            if len(prev) != at:
                why = why or "not the last turn"
                continue
            if len(messages) <= at or messages[:len(prev)] != prev:
                why = why or "the history moved"
                continue
            back = messages[at]
            if not isinstance(back, dict) or back.get("role") != "assistant":
                why = why or "no reply carried back"
                continue
            if prompt[:len(asked)] != asked:
                why = why or "the history moved"
                continue
            # (REVIEW-RESULT M3: without this a client that edits its last answer had the engine's original tokens put
            #  back in place of the edit)
            if text is not None and not reply_carried(back, text(gen)):
                why = why or "the reply was edited"
                continue
            if hn <= len(asked) or hn >= len(prompt) or prompt[:hn] != head:
                why = why or "the prompt does not split"
                continue
            # (an answer cut at max_tokens holds no <|im_end|>, a finished one not the newline after it)
            close = next((k for k in range(hn - 1, len(asked) - 1, -1) if head[k] in ends), hn)
            if close < hn and gen[-1] == head[close]:
                close += 1
            out = list(ids) + list(gen) + list(prompt[close:])
            if len(out) != len(prompt):       # (REVIEW-RESULT L3: a verbatim client - it sent the engine's own
                with self.lock:               #  tokens back, so the splice hands back the prompt unchanged and
                    self.hits += 1            #  prepare keeps it as it is: counting that would overstate hits)
            return out, len(gen)
        with self.lock:
            self.missed[why or "nothing remembered"] += 1
        return (earlier, 0) if earlier is not None else None

    def figures(self) -> dict:
        """/metrics: how often the re-injection happened, and why it did not when it could have."""
        with self.lock:
            return {"kept": len(self.ring), "hits": self.hits,
                    "missed": {k: v for k, v in sorted(self.missed.items())}}


class StrataEngine:
    """The resident engine: `saguaro-qfn --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)
    gpu_busy = None                      # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    last_err = None                      # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    repeatable = False                   # --repeatable: bl33's testing mode - the same prompt gives the same tokens on
                                         # every start (the engine pins the knobs an answer would otherwise depend on)

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0):
        self.spawn = (exe, list(args), cwd, log, env, False, cpus)   # to start it again after it died (issue #27)
        self.session_save_reclaim = '--session-save-reclaim' in args
        self.repeatable = '--repeatable' in args           # bl33: the engine's testing mode (the server's /health says it)
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.err_pump, self.log = None, None, None, None
        self.ended, self.unloaded = True, True
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 4096
        # (glimmer-video-bounds-144 item 4: the engine's own stops when the run names them - the driver's
        #  "the answer ended by itself" check below reads this, not the hard-coded default pair)
        self.eos_ids = _eos_ids_from_args(args) or set(EOS_IDS)
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.ready_words: tuple = ()     # READY's capability words (stop, pause, keepread), whatever the engine says
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.terminal_stages: list[dict] = []  # final layer ranges from this engine start's bounded stderr log
        self.terminal_batch_sample: dict | None = None
        self.terminal_stage_sample: dict | None = None
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.progress_new = None         # PP's new_read=: the request's own tokens read (PLAN-qfn-per-request-read-stats)
        self.progress_read_ms = None     # PP's read_ms=: the time its read has actually run (None: an older engine)
        self.read_done = None            # RDONE's (new, read_ms): the exact figures at the end of a solo read
        # U5 read heartbeat (PLAN-u5-read-heartbeat): the last RHB line per reader - {"solo": entry|None,
        # "slots": {slot: entry}}, an entry {stage, done, new, reused, rate, ms, pass, t}.  Consumers treat an
        # entry older than ~3 s as no heartbeat at all.
        self.read_live = {"solo": None, "slots": {}}
        # P3 interim line protocol (ARCH 1.2): the engine's pause/wait state, from BPAUSE/BRESUME/BWAIT
        # (_pause_line; the pump is its only writer, as with EngineStats).  pause_paused: slot -> {cause, bytes,
        # since}, the slots paused now; pause_waiting: slot -> {reason, since}, the slots an admission or growth
        # waits for; pause_seconds_total: cause -> seconds paused so far (BRESUME's paused_ms), /metrics'
        # saguaro_pause_seconds_total{cause}; last_pause: the last of the three lines - the reason the 10 s HTTP
        # heartbeats (_control, _take_control) carry (SCHED-11).  A restart re-runs __init__: the new process has
        # paused nothing and the figures start again with it.
        self.pause_paused: dict = {}
        self.pause_waiting: dict = {}
        self.pause_seconds_total: dict = {}
        self.last_pause = None
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)   # (#2334: a deleted log folder is recreated at start/restart - open() creates the file, not its folder, and restart() re-enters __init__ with the stored spawn)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        if log and logctx.ENABLED:                       # every line with the time (the engine's through a pipe, below)
            self.log = logctx.StampedLog(self.log)
        piped = isinstance(self.log, logctx.StampedLog)
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("SAGUARO_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                self.log.write(f"[saguaro] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):    # replicas: this engine's own physical cores (serve/replicas.py)
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        nice = engine_nice(env)                          # Linux with built-in Radeon graphics: the desktop keeps its share of the CPU
        if nice:
            say_nice = pin.get("preexec_fn")
            pin["preexec_fn"] = lambda: (say_nice() if say_nice else None, os.nice(nice))[0]
            print(f"[saguaro] engine priority: nice +{nice} (this PC has built-in Radeon graphics that usually draw the desktop; "
                  "SAGUARO_ENGINE_NICE=0 turns it off)", flush=True)
        end_leftover_engines(exe)                        # one an earlier run lost still holds the GPU and the memory
        sdir = next((v for k, v in zip(args, args[1:]) if k == "--session-dir"), None)
        # PLAN-context-panel-held: the saved conversations' folder - the Monitor's Context panel measures what of
        # it the OS page cache holds (serve/file_cache.py); None when the engine runs without one
        self.session_dir = sdir
        if sdir:                                         # issue #1 item 4: a killed server's half-written .tmp files
            clean_stale_session_tmp(sdir)                # (older than this server, not held open; frees GBs at start)
        spawned_at = time.monotonic()
        try:
            self.proc = popen("the Strata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE if piped else self.log, text=True,
                              encoding="utf-8", errors="replace" if piped else "strict", bufsize=1, env=env, **pin)
            if piped:
                # kept by name: close() joins it before the log goes (a stream a reader thread still blocks on
                # must not be closed under it - upstream basalt 720f7f35c's shape)
                self.err_pump = threading.Thread(target=logctx.copy_lines, args=(self.proc.stderr, self.log),
                                                 daemon=True)
                self.err_pump.start()
        except OSError:                                  # nothing started: the narrator stops, the log handle goes back
            loading.set()
            if log:
                self.log.close()
            raise
        # the connection is EngineClient's from here on (serve/engine_client.py, P5 item 3): the handshake read
        # has a timeout (#1317) - the lines come from a thread, up to READY, so the rest of the stream stays for
        # _pump (one reader at a time); the engine's INFO facts and session notes ride as its callbacks, and the
        # pre-READY lines a subclass diverts (the shared server's start-up VRAM capture) as _ready_line's
        self.client = EngineClient(proc=self.proc, mode="text", log=self.log, fatal_exit_s=ENGINE_FATAL_EXIT_S)
        status, ready_ctx, ready_words = self.client.wait_ready(
            timeout=None if ENGINE_READY_S is None else ENGINE_READY_S,
            on_info=self._info_fact, on_note=self._session_note, on_line=self._ready_line)
        loading.set()
        timed_out = status == "timeout"
        if status == "ready":
            self.max_context = ready_ctx
            self.can_stop = "stop" in ready_words
            self.ready_words = ready_words
        if self.max_context <= 0:
            if timed_out:                               # still loading, or hung: end it, so the turn is not held for good
                try:
                    self.proc.kill()
                except OSError:
                    # Windows: TerminateProcess raises PermissionError (WinError 5) when the child is already
                    # stuck in ExitProcess - wait for it either way (upstream basalt c9b7991e5)
                    pass
            try:
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.client.ready_reader.join(timeout=2)
            if self.proc.poll() is None:
                # still running after the kill and the wait - on Windows a child stuck in ExitProcess whose
                # TerminateProcess was refused, holding the GPU: starting again here would put two engines on
                # one card. Say so, and let a later request try once this one has exited (upstream basalt c9b7991e5)
                raise EngineStuck("the engine is still releasing GPU/RAM; retry starting after it exits")
            err = getattr(self, "err_pump", None)
            if err is not None and err.ident is not None:
                err.join(timeout=2)                     # the log's writer: its last lines land before the log goes
            try:                                        # its pipes and our handle on its log (the log stays)
                self.proc.stdin.close()
                # the engine is gone, but a Windows pipe can outlive it (a helper child that inherited the
                # write end holds it): a stream its reader thread still blocks on must not be closed under
                # that thread - the close would hang (upstream basalt 720f7f35c)
                if not self.client.ready_reader.is_alive():
                    self.proc.stdout.close()
                # the log's only writer on this path is err_pump (the ready reader only queues lines, and its
                # session notes never touch the log): the log goes when that thread has ended - so the failed
                # engine's last stderr lines reach the log the crash diagnostics read - and stays for it
                # while it lives (as close() does)
                if log and not (err is not None and err.is_alive()):
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not timed_out and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, self.proc.returncode):
                wait_s = EngineClient.start_backoff_s(_attempt)   # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(self.proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[saguaro] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[saguaro] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1)
                return
            why = (f"the engine did not report READY within {ENGINE_READY_S:.0f} s" if timed_out else
                   "the engine exited before it was ready")
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = "" if timed_out else start_exit_note(self.proc.returncode, exe)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(logctx.unstamp(x.strip()).startswith("[saguaro]") for x in lines):
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            err = EngineDied(why + (f" (see {log})" if log else "") + note +
                             start_failure_hint(log, log_start) + tail)
            # P125m phase 2: the crash page draws the exit code and the engine's last lines as their own fields,
            # not only inside the message text (the shared server reads these off the exception in main()).
            err.exit_code = self.proc.returncode
            err.lines = start_log_tail_lines(log, log_start)
            raise err
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.terminal_stages = read_engine_stage_log(log, log_start) if log else []
        try:                                            # which drafter runs, and in plain words why not the one that was asked for
            self.info.update(drafting.engine_info(args, start_log_text(log, log_start), drafting.take_note()))
        except Exception:                               # noqa: BLE001 - a note must never stop a start
            pass
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        global _stop_note_said
        if not _stop_note_said:                         # issue #4: once a server, the supervisor's stop timeout checked
            _stop_note_said = True
            try:
                note = stop_time_note(self.info, process_rss_bytes(self.proc.pid))
                if note:
                    print(f"[saguaro] {note}", flush=True)
            except Exception:                           # noqa: BLE001 - a note must never stop a start
                pass
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots") if k in args), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[saguaro] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        # PLAN-p5-conv-identity item 5 (D-003): the driver's slot tables (slot_order, slot_group, slot_groups,
        # slot_gs) are gone with pick_slot - the engine places each request at its BGEN intake and answers BPLACE,
        # and the groups are the engine's own (the INFO batch_groups word its placement validates)
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        # SAGUARO_SLOT_ADMIT (INFO slot_admit=1): an admission's prompt is read into its slot beside the decoding slots;
        # the engine answers BGEN with `BQ <slot> 1` and the rest comes on the slot's own lines (see generate_batched)
        self.slot_admit = bool(self.batch) and str(self.info.get("slot_admit") or "") == "1"
        # INFO slot_keepread=1 (G10): a batch read a priority cut stops keeps its part in its slot and its BRA 0
        # cancel carries kept=<n> - the driver books it, the same prompt's next BGEN continues there, and the shared
        # server may therefore let its read preemption cut batch reads too (QfnEngine.keeps_stopped_batch_read)
        self.slot_keepread = bool(self.batch) and str(self.info.get("slot_keepread") or "") == "1"
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        # a request that goes on in a next pass (keep_slot_for_next: the thinking budget's wrap-up, a forced call's
        # opening, a reasoning recovery) keeps its slot for that pass: {slot: (its thread, until)}.  Freed at its end,
        # the slot went to a request waiting for one, and the next pass read the whole conversation again elsewhere
        self.slot_kept: dict[int, tuple[int, float]] = {}
        self._next_pass = threading.local()
        self._orphan_seen: dict[int, float] = {}
        # what each slot's sessions hold (prompt + every token a window fed) - the Monitor's held figure and the
        # context panel's; routing a conversation's next turn to the slot that has its start is the engine's now
        # (PLAN-p5-conv-identity: its table matches the conversation, its placement serves it)
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        # PLAN-port-conv-reuse: the last turns this engine answered, by their tokens (TurnReuse).  Carried across a
        # restart's __init__ so its hits/missed figures span the server's life rather than one engine process's, but
        # emptied there: a new engine process holds nothing, so a record's tokens reuse nothing and rewriting a prompt
        # for them would only differ from the client's for nothing.  (Nothing waits on it the way slot_cv's waiters
        # do - carrying the object is for the figures, not a necessity.)
        if "turn_reuse" not in self.__dict__:
            self.turn_reuse = TurnReuse()
        self.turn_reuse.forget()
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        # PLAN-context-panel-held: which conversation each slot holds (the server's conversation id, the request's
        # own `_conv_id` sampling key).  A slot's figure is the engine's to give back: BIDLE empties slot_held and
        # holds_conversation() then reads False for that conversation - the Monitor's row stops claiming its K/V.
        # Stale ids are harmless: the figure is read together with slot_held, so a slot that holds nothing claims
        # nothing however old its id is.  restart() runs __init__ again, so a new engine process claims nothing.
        self.slot_conv: list = [None] * self.batch
        # PLAN-p5-conv-identity item 5 (D-003): the engine places each request - BPLACE <slot> <mode> <tier>
        # [conv=<id>] answers its BGEN on the control lines, and _control's BPLACE branch books the request's
        # per-slot figures over what generate_batched stashed here before the send (_adm_live / _adm_conv).  The
        # control lines serialize the admission window, so one request is in this trio at a time.
        self._bplace = None
        self._adm_live = None
        self._adm_conv = None
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            self.no_room = 0                            # requests no slot had memory for, waiting for one to end
            # PLAN-room-wait-bound: a request no slot has memory for must not wait for ever.  After ROOM_ELDER_TRIES
            # refusals or ROOM_ELDER_WAIT_S seconds of waiting (whichever is first) it is an elder: new requests that
            # have not started wait behind it, so the running ones end and it gets a slot.
            self.room_elders: set = set()               # the elders (their cancels), waiting for room
            self.room_blocked = 0                       # ... of the control-line waiters, those an elder holds back
            self.admitting = 0                          # #1603: ... and those that gave the lines back to wait for a slot
            self.wait_lens: list[list[int]] = []        # ... their prompt lengths (a long read gives way to short
            #  ones) and, at index 5, their queue level (P4, SAGUARO_PRIORITY_READS: a high read goes first and a
            #  lower read gives way to a waiting high one)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
            # P5 item 4 (SCHED-8): when the last rank >= 1 request ended (monotonic) - the rank-0 idle rule's
            # clock.  0.0: nothing has ended yet, so the box counts as idle (a rank-0 request may run on a fresh
            # server with nothing else around).  Kept across a restart with the rest of the admission state.
            self._last_rank_end = 0.0
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own)
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self.estats = EngineStats()                     # /metrics' engine-wide figures, counted by the pump
        # the reader starts through self._pump - the dynamically-dispatched seam, as before the move (P5 item 3):
        # the shared server's QfnEngine overrides _pump to wrap this line queue before the reader starts (its
        # _VlenLines diverts the lend answers and the VRAM follow - serve/server.py), so the client's loop must not
        # run on the raw queue from here.  self.pump is the reader thread: close() joins it before the pipes go.
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    # Guards the EngineClient creation/swap window in _client() (review N2): two threads reaching it at once -
    # the first call, or a restart's new process - must not each build a client, for that would be two write
    # locks on one stdin where the base had one engine-wide lock.  Class-level, with _client()'s fast path
    # skipping it: the window is narrow (only when there is no client for the current process) and the guard is
    # held only for the cheap construction (EngineClient's own __init__ takes no other lock, so engines never
    # queue behind each other and there is no lock-order cycle); test-built engines (object.__new__, no
    # __init__) get it too, which a lock made in __init__ could not.
    _client_lock = threading.Lock()

    def _client(self):
        """This engine's EngineClient (serve/engine_client.py - P5 item 3): the connection to the engine process -
        the handshake, sending, the line stream, cancel, keep-alive, reconnect.  __init__ makes it with the process;
        a test-built engine (object.__new__) gets one from the attributes it was handed, and a restart's new process
        gets a new one.  One client per process: the creation/swap window is under _client_lock (N2), so two
        threads cannot each hand themselves a different client - and a different write lock - for the same stdin."""
        proc = getattr(self, "proc", None)
        c = self.__dict__.get("client")
        if c is not None and c.proc is proc:
            return c                                          # the common path: this process already has its client
        with self._client_lock:
            proc = getattr(self, "proc", None)
            c = self.__dict__.get("client")
            if c is None or c.proc is not proc:
                c = EngineClient(proc=proc, mode="text", log=getattr(self, "log", None),
                                 fatal_exit_s=ENGINE_FATAL_EXIT_S)
                self.client = c
            return c

    def _info_fact(self, key, value):
        """One INFO fact before READY (the handshake's INFO lines): an int when it is one."""
        self.info[key] = int(value) if value.lstrip("-").isdigit() else value

    def _grow_slots(self, n):
        """batch-slots-regrow (PLAN-batch-slots-regrow): the engine placed an owed --batch slot late -
        its INFO batch_slots=N line (the slot the load's memory shortfall owed, placed as the memory
        freed; the engine never refused or stopped over it, D-041/D-044).  The slot tables grow with
        the engine's batch, IN PLACE (the pump's captures hold these very lists - a rebinding would
        orphan them), and the room waiters wake onto the new slot: a request that waited for room can
        now be placed there (the engine's BPLACE answers it).  Both INFO paths ride this: this file's
        _pump_dispatch (the standalone driver) and serve/server.py's _VlenLines folding (the shared
        server's driver, whose queue swallows the INFO lines before the dispatch sees them)."""
        with self.slot_cv:
            old = self.batch
            if n <= old:
                return
            self.slot_q.extend(queue.Queue() for _ in range(n - old))
            self.slot_busy.extend([False] * (n - old))
            self.slot_held.extend([] for _ in range(n - old))
            self.slot_live.extend([None] * (n - old))
            self.slot_conv.extend([None] * (n - old))
            self.batch = n
            self.slot_cv.notify_all()
        print(f"[saguaro] parallel requests: the engine placed a late batch slot ({old} -> {n}); "
              f"a request waiting for room can use it", flush=True)

    def _ready_line(self, line):
        """One line the handshake reads up to READY (EngineClient.wait_ready's per-line hook): the base keeps
        none of them - the INFO facts ride on_info, the session notes never reach here, and the rest is the
        engine's own talk until READY.  The shared server's QfnEngine overrides it to divert the engine's
        start-up `VRAM dev=` lines to its Monitor's map (serve/server.py - the base's _ready_pump seam, on the
        handshake)."""

    def _pump(self):
        """The engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks).  The
        reader loop itself is EngineClient's (serve/engine_client.py, P5 item 3 - moved); this is the engine's half
        of it: the per-line dispatch, the fatal line's marks and the stream's end.  __init__ starts it as the reader
        thread through this method - the seam the shared server overrides to wrap the line queue first (its
        _VlenLines: serve/server.py's QfnEngine._pump)."""
        self._client().read_lines(self.lines, self.slot_q, **self._pump_hooks())

    def _pump_hooks(self):
        """The engine's half of the reader (read_lines' callbacks): the per-line dispatch with this process's own
        captures (a restart replaces proc/lines/slot_q - #344), the fatal line's marks, the stream's end."""
        proc, log, slot_q = self.proc, self.log, self.slot_q
        es = self.__dict__.get("estats") or self.__dict__.setdefault("estats", EngineStats())
        first = list(slot_q)                        # (the reader's own list: read_lines ends these with None)

        def eof(line, p):
            self._pump_eof(line, p)
            for q in slot_q:                        # a placement's fresh queue (BPLACE, below) ends too
                if not any(q is f for f in first):
                    q.put(None)
        return dict(on_line=lambda line: self._pump_dispatch(line, proc, log, slot_q, es),
                    fatal_line=fatal_engine_line,
                    on_eof=eof, on_fatal=self._pump_fatal,
                    fatal_exit_s=ENGINE_FATAL_EXIT_S)

    def _pump_dispatch(self, line, proc, log, slot_q, es):
        """One engine line (the reader loop is serve/engine_client.py's read_lines): True when the engine keeps the
        line (a session note, an INFO fact, a telemetry sample, a parked slot, a slot's own line); False when it
        belongs to the request on the control lines.  The fatal line (#267's words) is not dispatched: the reader
        ends the stream at it, after this (P124s - _pump_fatal marks it)."""
        try:
            es.on_line(line)
        except Exception:                           # (figures only: never the pump's end)
            pass
        if line.startswith("ERR") and hasattr(log, "write"):   # stdout only: the log shows why a request or the engine failed
            try:
                log.write(f"[saguaro] engine said: {line.rstrip()}\n")
                log.flush()
            except (OSError, ValueError):
                pass
        if line.startswith("INFO ") and self._session_note(line):
            return True                             # a session note: shown and kept, never an answer
        if line.startswith("INFO ") and self.info is not None:
            # an INFO after READY (the batch setup's vision_lend=1; W2: park_pinned_mib / park_credit_mib from
            # the park tick): it joins the engine's facts, no request sees it (the shared server's _VlenLines
            # folds the same lines for the batch driver - this pump answers for the standalone one, and its
            # INFO must not fall through into a request's token stream)
            for kv in line.split()[1:]:
                k, _, v = kv.partition("=")
                self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            # batch-slots-regrow: INFO batch_slots=N grew (the engine placed an owed slot late) - the
            # slot tables grow with it and the room waiters wake onto the new slot
            grew = self.info.get("batch_slots")
            if isinstance(grew, int) and grew > self.batch:
                self._grow_slots(grew)
            return True
        if line.startswith("BSTAT"):
            sample = parse_batch_window_sample(line)
            if sample is not None and self.proc is proc:
                self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
            return True                        # control telemetry never enters a request's token stream
        if line.startswith("PSTAT"):
            sample = parse_stage_in_flight_sample(line)
            if sample is not None and self.proc is proc:
                self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
            return True
        if line.startswith("BIDLE "):              # SAGUARO_ELASTIC_IDLE parked the slot's conversation: it holds nothing
            try:
                b = int(line.split()[1])
                with self.slot_cv:
                    if 0 <= b < len(self.slot_held) and not self.slot_busy[b]:
                        self.slot_held[b] = []
            except (IndexError, ValueError, AttributeError):
                pass
            return True
        if line.startswith("HMEM "):               # HMEM <pinned> <whole> <slots> <bytes>...: RAM for the K/V host copies
            f = line.split()
            try:
                ram = {"pinned": int(f[1]), "whole": int(f[2]), "slots": [int(x) for x in f[4:4 + int(f[3])]]}
            except (IndexError, ValueError):
                ram = None
            if ram and self.proc is proc:
                self.info["context_ram"] = ram
            return True
        if line.startswith("KMEM "):               # KMEM <cards> (<device> <budget> <free> [<givable>])...: context memory
            f = line.split()
            try:
                n = int(f[1])
                w = (len(f) - 2) // n if n > 0 else 0   # 3 per card, or 4 with what the expert cache can still give
                cards = [{"device": int(f[2 + w * i]), "total": int(f[3 + w * i]), "free": int(f[4 + w * i]),
                          "givable": int(f[5 + w * i]) if w >= 4 else 0} for i in range(n)] if w >= 3 else None
            except (IndexError, ValueError, ZeroDivisionError):
                cards = None
            if cards and self.proc is proc:
                self.info["slot_memory"] = cards
            return True
        if line.startswith("STAT "):              # the batch windows' Monitor line (tiers: vram_hit, the drafts):
            self._parse_stat(line)                 # the Monitor's, never a request's line
            return True
        if line.startswith("RHB "):                # U5 read heartbeat: the live read state (read_live); the
            self._rhb(line)                        #  reading request itself gets the line too, as its BRP lines
            if slot_q and " slot=" in line:
                try:
                    slot_q[int(line.rsplit(" slot=", 1)[1].split()[0])].put(line)
                    return True
                except (IndexError, ValueError):
                    pass
        if line.startswith("BRA "):                # its slot's read ended (or was refused): the heartbeat is stale
            try:
                b = int(line.split()[1])
                getattr(self, "read_live", {}).get("slots", {}).pop(b, None)
                self.pause_waiting.pop(b, None)    # its admission's wait (if any) is over (BWAIT)
            except (AttributeError, IndexError, ValueError):
                pass
        if line.startswith(PAUSE_LINES):           # P3's interim pause/wait lines (ARCH 1.2): recorded and
            self._pause_line(line)                 #  logged here (the pump is the only writer); the routing
                                                   #  below delivers the line to the request, which yields
                                                   #  None on it - a heartbeat carrying the reason
        if line.startswith("BT "):                 # a token: the slot decodes again - whatever it waited
            try:                                   #  for (BWAIT) is served; a pause stands until BRESUME
                self.pause_waiting.pop(int(line.split()[1]), None)
            except (IndexError, ValueError):
                pass
        if line.startswith(("BDONE ", "BRE ")):    # the slot's answer or admission ended: whatever it paused
            try:                                   #  or waited for is over with it (a pause that ends here
                b = int(line.split()[1])           #  never resumed counts no seconds: only BRESUME's do)
                self.pause_paused.pop(b, None)
                self.pause_waiting.pop(b, None)
            except (IndexError, ValueError):
                pass
        if line.startswith("BPLACE ") and slot_q:     # each placement reads its own slot lines: the engine may
            try:                                      #  place a BGEN on a slot the moment the previous request's
                k = int(line.split()[1])              #  BDONE is out, before that consumer read its tail - the
                if 0 <= k < len(slot_q):              #  lines before this one stay in the old queue (the old
                    slot_q[k] = queue.Queue()         #  request's, to its terminal line), the rest are the new one's
            except (IndexError, ValueError):
                pass                                  # (still a control line: the request books it)
        if line.startswith(SLOT_LINES) and slot_q:   # --batch: a batch slot's own lines
            try:
                slot_q[int(line.split()[1])].put(line)
                return True
            except (IndexError, ValueError):
                pass
        return False

    def _pump_eof(self, line, proc):
        """The stream ended: the engine is gone, even before the OS says so (#344 - its output closed).  Its last
        ERR line is why it exited, though no request may read it (#997 #890 - a failed batch window: every request
        reads its slot)."""
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            if line and line.startswith("ERR"):
                self.last_err = line[4:].strip()

    def _pump_fatal(self, line, proc):
        """The engine's #267 words: the verifier cannot take another window.  release_gpu_waits invalidates the
        verifier, even if the native process stays alive and prints DONE afterwards.  (A timed-out window whose waits
        drained is not one of those: the engine re-armed its verifier, P124x - the request ends with the error, the
        engine keeps the next one.)  P124s: do not SIGKILL a process that has just announced its own end - the EOF
        the reader publishes ends every request with this error; the wait for the self-exit (and the kill of an
        engine that will not leave) runs after the EOF."""
        if self.proc is proc:
            self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
            self.ended = True

    # --session-dir (engine notes on its stdout, from any of its threads): the folder's state for /status, the last
    # request's context source for the request line, and one plain line per event in the server's output
    sessions = None
    last_ctx = None
    turn_saves = None       # {place: {tokens, bytes, ms, at}}: each place's last turn save (rebound whole, never mutated)

    def _session_note(self, line: str) -> bool:
        body = line[5:].strip()
        if body.startswith("sess_json="):
            try:
                self.sessions = json.loads(body[len("sess_json="):])
                # /metrics engine info: the folder's saved conversations (files) and bytes on disk - no other engine
                # keeps state on disk, so its state rides along with the engine's own facts (PLAN-t6b-stats-ui)
                if isinstance(self.sessions, dict):
                    self.info["sessions"] = {k: int(self.sessions.get(k) or 0) for k in ("files", "bytes", "max_bytes")}
            except (ValueError, TypeError, AttributeError):
                pass
            return True
        if body.startswith("exit_save_s="):            # issue #4: QUIT's save, its budget (close() waits that long)
            f = dict(kv.partition("=")[::2] for kv in body.split())
            try:
                self.exit_save = {"s": float(f.get("exit_save_s") or 0), "bytes": int(f.get("exit_save_bytes") or 0),
                                  "at": time.monotonic()}
                print(f"[saguaro] stopping: the engine saves its conversations - about "
                      f"{self.exit_save['bytes'] / 1e9:.1f} GB, up to {self.exit_save['s']:.0f} s", flush=True)
            except ValueError:
                pass
            return True
        if not body.startswith(("sess_event=", "ctx_source=")):
            return False
        f = dict(kv.partition("=")[::2] for kv in body.split())
        if "ctx_source" in f:
            self.last_ctx = {"source": f.get("ctx_source"), "reused": int(f.get("ctx_reused") or 0),
                             "prompt": int(f.get("ctx_prompt") or 0), "at": time.time()}
            if self.last_ctx["source"] == "none" and self.last_ctx["prompt"] > 0:   # nothing to bring back in
                print(f"[saguaro] sessions: new conversation, {self.last_ctx['prompt']:,} tokens to read", flush=True)
            return True
        if f.get("sess_event") == "turn_saved":         # /metrics: the last saved position and time of each place
            self.turn_saves = {**(self.turn_saves or {}),
                               f.get("sess_why", "?"): {"tokens": int(f.get("sess_tokens") or 0),
                                                        "bytes": int(f.get("sess_bytes") or 0),
                                                        "ms": float(f.get("sess_ms") or 0), "at": time.time()}}
        msg = session_event_text(f, self.sessions)
        if msg:
            print(f"[saguaro] sessions: {msg}", flush=True)
        ev = getattr(self, "events", None)
        if ev is not None and "sess_event" in f:        # parked, restored, written ... (the event log)
            ev.write("session", **{k.removeprefix("sess_"): v for k, v in f.items()})
        return True

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: SAGUARO_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/Niko1221/Strata/issues.")
        for line in reversed(wide.splitlines()):         # (this start's lines only)
            if "engine started:" in line:
                break
            if "mtl: command buffer failed:" in line:    # a Mac: the GPU's work was ended, by macOS as a rule
                return ("The Mac's GPU did not finish the engine's work: " + line.partition("failed:")[2].strip() +
                        ". Send the request again.")
        proc = self.proc                                 # None while a restart has not started the next one yet
        rc = proc.poll() if proc is not None else None
        if rc is not None and rc >= 0 and self.last_err:  # its own last words on stdout: they say why
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/Niko1221/Strata/issues with the log.")
        last = next((logctx.unstamp(x).strip() for x in reversed(tail.splitlines())
                     if logctx.unstamp(x).strip().startswith(("saguaro", "ERR"))), "")
        if rc is not None and rc >= 0 and last:          # it ended by itself: its own last words say why (#215)
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/Niko1221/Strata/issues with the log.")
        rt_note = rttime_limit_note() if rc == -9 else ""
        if rt_note:                                       # #3238: the kernel killed it, but not for RAM
            return ("The engine was ended by signal 9. " + rt_note + " If dmesg (sudo dmesg | grep -i -E 'killed "
                    "process|out of memory') shows an out-of-memory kill instead, close other programs or use a smaller "
                    "model (Q2_0 / IQ2_XS).")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        rc = self.proc.poll()          # review F2: poll first - the pump's grace wait may already have reaped it
        if rc is not None:
            return rc
        try:
            # P124s: once the pump has called the process gone (ended), it may still be inside the self-exit it
            # promised (or the pump's ENGINE_FATAL_EXIT_S grace): a request's words must not sit 5 s on wait()
            # for it.  A short grace catches the self-exit (it follows the ERR line by milliseconds); an engine
            # that lingers (an older build with no self-exit) reports None here and its real code when the pump
            # reaps it - the reload line words that case instead of printing "exit code None".
            return self.proc.wait(timeout=5 if not getattr(self, "ended", False) else 0.5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it), the way the other engines'
        set_context + restart reload the model with a new context (the dashboard's Context size).

        C18: with the elastic YaRN the factor follows the new reach - past the config's --yarn-orig-ctx the
        extension needs --rope-scale = n / orig (1M: 4, 512K: 2, 384K: 1.5; the engine parses --rope-scale as a
        double, so a fractional factor is written as computed and never rounded), and a slider move from 256K
        to 1M gets the factor that actually reaches 1M.  At or below orig the written factor stays: inside the
        trained context the elastic engine never reads the YaRN table."""
        exe, args, cwd, log, env, lazy, cpus = self.spawn
        args = [str(a) for a in args]
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        if ("--rope-scaling" in args[:-1] and args[args.index("--rope-scaling") + 1] == "yarn"
                and "--yarn-orig-ctx" in args[:-1]):
            try:
                orig = int(args[args.index("--yarn-orig-ctx") + 1])
            except ValueError:
                orig = 0
            if orig > 0 and int(n) > orig and "--rope-scale" in args[:-1]:
                args[args.index("--rope-scale") + 1] = "%g" % (int(n) / orig)
        self.spawn = (exe, args, cwd, log, env, lazy, cpus)

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637).  A restart whose every try fails restores the context the last good start reported (F2): __init__
        zeroes max_context before READY, so without this every later request saw "the model is starting" for good
        and no start was ever tried again (the stuck server on a P40, 12-04: the card was held by another program).
        The line driver has kept its context across a failed restart since #351; this is the same shape here.
        The retry ladder itself is EngineClient's (serve/engine_client.py's reconnect, P5 item 3 - moved)."""
        info = dict(self.info)
        ctx = getattr(self, "known_ctx", 0) or self.max_context   # the last context the engine reported
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()

            def start():
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                except RuntimeError:
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if self.proc is not None and self.proc.poll() is None:
                        # the failed start's engine is STILL running (on Windows: a child stuck in ExitProcess
                        # whose TerminateProcess was refused, still holding the GPU): starting it again here
                        # would put two engines on one card - say so, and let a later request try once this
                        # one has exited (upstream basalt c9b7991e5)
                        stuck = EngineStuck("the engine is still releasing GPU/RAM; retry starting after it exits")
                        stuck.stuck = True        # the ladder ends the restart at once (the old loop's raise)
                        raise stuck from None
                    raise

            def again(i):
                print(f"[saguaro] the engine did not start (try {i + 1} of {tries}); again in "
                      f"{self.RESTART_RETRY_S:g} s", flush=True)

            tried = [0]

            def gated():
                # review R3: a card hold taken between the tries (the 15 s waits) ends the ladder - the server's
                # gate (Service._card_hold_gate) ran before the first try only
                gate = getattr(self, "start_gate", None)
                if tried[0] and callable(gate):
                    try:
                        gate()
                    except RuntimeError as e:
                        e.held = True
                        raise
                tried[0] += 1
                start()

            try:
                self._client().reconnect(gated, tries=tries, retry_s=self.RESTART_RETRY_S, on_retry=again,
                                         retryable=lambda e: not getattr(e, "stuck", False)
                                         and not getattr(e, "held", False))
            except RuntimeError as e:
                if not getattr(e, "stuck", False) and ctx > 0:
                    self.max_context = ctx       # (F2: the last known context stands - a request sizes itself
                raise                            #  against it and run() starts the engine again, as #351 does)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        parsed = parse_done_line(line)
        if parsed is None:
            raise ValueError(f"malformed DONE line: {line!r}")
        self.last = parsed

    stat = None       # the engine's latest STAT line (the batch windows' Monitor line: vram_hit, the MTP drafts)

    def _parse_stat(self, line):
        """`STAT key=value ...` (the engine while its batch windows run, at most once a second): the live expert-tier
        counters for the Monitor, kept like the GLM driver does - the latest reading and a recent history.

        ui-drafts-kept2: the engine reports draft_acc / draft_off as the DELTAS of its batch windows since its
        previous STAT line (its window resets with each line, about once a second), and in a batch MTP drafts only
        while a piped MTP group runs or a lookup window fires - so most seconds read 0 / 0 and the Monitor's
        Speculation tile blanked to "-" between the seconds that drafted.  The deltas are therefore also summed
        here into a running total (draft_acc_run / draft_off_run, over the window draft_run_since: the first STAT
        line this engine has printed) and carried on every reading, so the tile shows the cumulative kept share
        and a 0 second never blanks it."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        run = getattr(self, "stat_run", None)          # (kept across an engine restart - restart() re-inits this
        if run is None:                                #  same instance - though a new server process starts fresh)
            run = self.stat_run = {"acc": 0.0, "off": 0.0, "since": st["time"]}
        for key, tot in (("draft_acc", "acc"), ("draft_off", "off")):
            try:
                run[tot] += float(st.get(key) or 0)
            except (TypeError, ValueError):
                pass
        st["draft_acc_run"], st["draft_off_run"], st["draft_run_since"] = run["acc"], run["off"], run["since"]
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    def _rhb(self, line):
        """`RHB rid=<rid|0> stage=<stage|read> done=<n> new=<n> reused=<n> pass=<i>/<n> ms=<ms> [stage_ms=<ms>]
        [slot=<b>]` (PLAN-u5-read-heartbeat + PLAN-p124v-read-rate): a reading request reports itself about four
        times a second, from the engine's host points between layer passes / pipe pieces / KV staging passes -
        `stage` while its reused prefix is being copied from RAM into VRAM, `read` while its new tokens are read.
        The pump keeps the latest per reader: read_live["solo"] for the read on the control lines,
        read_live["slots"][<slot>] for a read into a batch slot.  ms is the read's own clock and stage_ms the part
        of it spent staging its K/V in from RAM (an engine before P124v prints no stage_ms: then 0 - its ms mixes
        the staging in, and a restored read reads slow until the engine is updated).  The live prefill rate is
        computed over the READ time (ms - stage_ms, floored at 0): the tokens between two heartbeats over the read
        time between them, or - the read's first - its tokens done over its own read time so far (None while the
        read has spent all its time staging: nothing has been READ); it stands until the tokens move again.
        U5b (PLAN-u5b-split-progress): `done` is a belt - the most it has been in this read, so a split read's
        recorded beats never go back and the rate never spikes; a new read (other `new` or `rid`) starts over.
        The old engine prints no such lines."""
        kv = dict(x.partition("=")[::2] for x in line.split()[1:] if "=" in x)
        try:
            done, new, reused, ms = int(kv["done"]), int(kv["new"]), int(kv["reused"]), float(kv["ms"])
            stage_ms = float(kv.get("stage_ms") or 0.0)
        except (KeyError, ValueError):
            return
        rt = max(0.0, ms - stage_ms)             # P124v: the read's own elapsed READ time (staging left out)
        live = getattr(self, "read_live", None)     # (an engine built without __init__: the first line lays it out)
        if live is None:
            live = self.read_live = {"solo": None, "slots": {}}
        slot = kv.get("slot")
        try:
            slot = int(slot) if slot else None
        except ValueError:
            slot = None
        rid = 0 if slot is not None else (kv.get("rid") or "0")
        prev = live["slots"].get(slot) if slot is not None else live["solo"]
        if not (prev and prev["new"] == new and prev["rid"] == rid):
            prev = None                             # a new read (other new/rid): the belt starts over
        if prev:
            done = max(done, prev["done"])          # U5b: the belt over this read's beats so far
        entry = {"stage": kv.get("stage") or "read", "done": done, "new": new, "reused": reused, "ms": ms,
                 "stage_ms": stage_ms, "rt": rt, "rate": None, "slot": slot, "rid": rid, "t": time.time()}
        pi, slash, pn = kv.get("pass", "").partition("/")
        entry["pass"] = [int(pi), int(pn)] if pi.isdigit() and slash and pn.isdigit() else None
        # P124v2 (PLAN-p124v2-read-rate-true): chunk=<tokens of the unit these passes count> and
        # pos0=<its first token position>.  done= is whole units; the server's readout shares the unit
        # in flight (chunk x pass_i/pass_n) when done stands exactly at pos0 - reused: true until some
        # boundary above the card's unit is revealed, after which the cross-card done already holds
        # that share (read_progress.hpp); a pass fraction coming back DOWN on one unit is two cards
        # of a split reporting it, and the server then stops adding shares and follows the engine's
        # figure.  Absent fields: no share, the server keeps the old figure.  The fields are plain
        # integers (%lld): int() of the string, so no float round-trip (a float'd "1e400" would make
        # int() raise OverflowError on the pump thread); a malformed field reads as absent.  The
        # piece-boundary line prints pos0=-1 chunk=0: no unit in flight, nothing to share.
        try:
            entry["chunk"] = max(0, int(kv.get("chunk") or 0))
        except ValueError:
            entry["chunk"] = 0
        try:
            entry["pos0"] = int(kv["pos0"]) if "pos0" in kv else None
        except ValueError:
            entry["pos0"] = None
        if prev:
            dd, dm = done - prev["done"], rt - prev["rt"]
            entry["rate"] = dd / (dm / 1000.0) if dd > 0 and dm > 0 else prev.get("rate")
        elif rt > 0 and done > 0:
            entry["rate"] = done / (rt / 1000.0)      # the read's first heartbeat: its own read-time mean so far
        if slot is not None:
            self.read_live["slots"][slot] = entry
            if len(self.read_live["slots"]) > 64:     # (a lost BRA could leave one behind; fresh ones outlive it)
                now = time.time()
                for b in [b for b, v in self.read_live["slots"].items() if now - v["t"] > 60.0]:
                    self.read_live["slots"].pop(b, None)
        else:
            self.read_live["solo"] = entry            # one solo read at a time: a new request's replaces it

    def _pause_line(self, line: str) -> None:
        """`BPAUSE <slot> <cause> <bytes>` / `BRESUME <slot> <paused_ms>` / `BWAIT <slot> <reason>` (P3's interim
        line protocol, ARCH 1.2): the engine paused a slot's conversation, resumed it, or an admission or growth is
        waiting (causes / reasons: memory, game, vision, card_in_use, deadlock_break).  The pump calls this for
        every one (its only writer, as with EngineStats): the state feeds /metrics (saguaro_pause_seconds_total{cause},
        saguaro_paused_bytes{cause}) and `last_pause` - the reason the 10 s HTTP heartbeats carry.  The line itself
        is then routed to the request (SLOT_LINES), whose readers yield None on it: a heartbeat carrying the reason.
        A paused conversation keeps its slot (P3-BREAKDOWN Q8): nothing here frees the slot record - only BDONE
        does, as today."""
        f = line.split()
        try:
            slot = int(f[1])
        except (IndexError, ValueError):
            return
        now = time.monotonic()
        if line.startswith("BPAUSE "):                   # BPAUSE <slot> <cause> <bytes>
            cause = f[2] if len(f) > 2 else "?"
            try:
                nbytes = int(f[3])
            except (IndexError, ValueError):
                nbytes = 0
            self.pause_paused[slot] = {"cause": cause, "bytes": nbytes, "since": now}
            self.last_pause = {"kind": "BPAUSE", "slot": slot, "cause": cause,
                               "text": f"slot {slot} paused: {cause} ({nbytes:,} bytes)", "at": time.time()}
            print(f"[saguaro] {self.last_pause['text']}", flush=True)
        elif line.startswith("BRESUME "):                # BRESUME <slot> <paused_ms>
            try:
                ms = max(0, int(f[2]))
            except (IndexError, ValueError):
                ms = 0
            rec = self.pause_paused.pop(slot, None)
            self.pause_waiting.pop(slot, None)           # (it went on: whatever it waited for is served)
            cause = rec["cause"] if rec else "?"
            self.pause_seconds_total[cause] = self.pause_seconds_total.get(cause, 0.0) + ms / 1000.0
            self.last_pause = {"kind": "BRESUME", "slot": slot, "cause": cause,
                               "text": f"slot {slot} resumed after {ms} ms ({cause})", "at": time.time()}
            print(f"[saguaro] {self.last_pause['text']}", flush=True)
        else:                                            # BWAIT <slot> <reason>
            reason = f[2] if len(f) > 2 else "?"
            if reason == "memory_end":                   # (rc2c-nits-141 B8) the growth wait's bounded-stuck END, not
                return                                   #  a wait reason: the note rides the answer, the BDONE clears it
            prev = self.pause_waiting.get(slot)
            self.pause_waiting[slot] = {"reason": reason, "since": now}
            if prev is None or prev["reason"] != reason:   # said when a wait starts or its reason changes
                self.last_pause = {"kind": "BWAIT", "slot": slot, "cause": reason,
                                   "text": f"slot {slot} waits: {reason}", "at": time.time()}
                print(f"[saguaro] {self.last_pause['text']}", flush=True)

    def pause_view(self) -> dict:
        """P3's interim line protocol (ARCH 1.2): the pause facts for /metrics - the seconds paused so far per
        cause (saguaro_pause_seconds_total{cause}), the bytes paused right now per cause
        (saguaro_paused_bytes{cause}), the slots paused / waiting now, and the last of the three lines (what the
        10 s HTTP heartbeats carry).  The pump is the only writer; this read is observability (OBS-1 keeps the
        Monitor page itself clean)."""
        for _ in range(3):                       # (the pump may change a dict mid-copy: EngineStats' pattern)
            try:
                bytes_by_cause: dict = {}
                for rec in self.pause_paused.values():
                    bytes_by_cause[rec["cause"]] = bytes_by_cause.get(rec["cause"], 0) + rec["bytes"]
                return {"seconds_total": dict(self.pause_seconds_total), "bytes_by_cause": bytes_by_cause,
                        "paused": {b: dict(r) for b, r in self.pause_paused.items()},
                        "waiting": {b: dict(r) for b, r in self.pause_waiting.items()},
                        "last": dict(self.last_pause) if self.last_pause else None}
            except RuntimeError:
                continue
        return {"seconds_total": {}, "bytes_by_cause": {}, "paused": {}, "waiting": {}, "last": None}

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
        expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
        started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
        with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        self.proc.stdin.write("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}") + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    def vision_room(self) -> bool:
        """Can this engine lend VRAM to the elastic picture encoder at all?  Two ways, both said in its own start-up
        facts: the batch setup's give path (the engine printed "INFO vision_lend=1" - the give setup in
        src/program/generate.cpp, with SAGUARO_ELASTIC_SLOTS/_GIVE, batch slots from --batch and VMM caches), or the
        segmented expert cache of an engine started with --vram-elastic (its INFO's vram_elastic=1, which is the one
        condition under which the VRAM command answers, generate.cpp's "#533: VRAM" reader).  The server asks this
        before starting an elastic encoder: neither fact and there is no room to give - a picture must be refused
        plainly rather than start the encoder into a full card (the SIGKILL U6's ./ref/vision-fail.log)."""
        info = getattr(self, "info", None) or {}
        return str(info.get("vision_lend") or "") == "1" or str(info.get("vram_elastic") or "") == "1"

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # a layer split's prompt chunks (--prefill-pipe): 0 off, 1 evened out, > 1 the rig's b/a in tokens
            v = tune.get("prefill_pipe")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 262144.0:
                keys += f" pipe={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on the
            # spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a spare CPU
            # ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False:
            keys += " ckpt=0"
        # the server's continuation of the reply in progress (Service.run's next pass): no checkpoint inside the reply
        if sampling.get("_cont"):
            keys += " cont=1"
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        # P5 item 4 (SCHED-4): the request's rank - the wire-3 request frame's "rank" field (wire/schema.toml's
        # gen/geni/bgen/bgeni), in the text line riding the k=v table.  Absent = the default 5, and a rank-5
        # request sends nothing: today's lines stay byte-identical while every request is rank 5 (the engine
        # skips unknown keys, generate.cpp's GEN parse, so a rank the engine does not read yet changes nothing).
        rk = sampling.get("_rank")
        if isinstance(rk, int) and not isinstance(rk, bool) and ranks.RANK_MIN <= rk <= ranks.RANK_MAX \
                and rk != ranks.RANK_DEFAULT:
            keys += f" rank={rk}"
        # PLAN-p5-conv-identity item 5 (LIFE-I5): the conversation's key and the open reply's generation tail - the
        # engine matches the conversation by the prompt's start and answers the placement (BPLACE) with its mode;
        # the id is a lookup hint and a display key only, never the match.  gt= is the tail the conversation's key
        # is the prompt minus (the server's _gen_tail).  Absent: an anonymous request, no tail.
        cid = sampling.get("_conv_id")
        if isinstance(cid, int) and not isinstance(cid, bool) and cid > 0:
            keys += f" conv={cid}"
        gt = sampling.get("_gen_tail")
        if isinstance(gt, int) and not isinstance(gt, bool) and gt > 0:
            keys += f" gt={gt}"
        return (keys + turbo_live.turbo_keys(sampling) + StrataEngine.projection_key(sampling) +
                bias_api.engine_key(sampling.get("logit_bias")))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str):
        btrace("send>", text[:60])
        try:
            self._client().send(text)            # the write lock and the pipe are the connection's (EngineClient)
        except EngineGone:                       # the pipe is gone (a restart's close() took the process), or
            #  a stop/close shut stdin under this request (PLAN-shutdown-inflight: the ValueError used to reach the
            #  client as a 400 "I/O operation on closed file"): a death the server's stop_why words, never a 400
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; at DONE it records the figures and goes on, returning ("queued", True) at BQ 1
        (SAGUARO_SLOT_ADMIT: the read goes on beside the slots).  `stop_when()` true sends STOP once (the request is
        then read to its DONE).  `on_quiet()` runs whenever the engine has been quiet for half a second."""
        stopped = False
        beat = time.monotonic()
        while True:
            try:
                # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                if on_quiet is not None:
                    on_quiet()
                if self._client().heartbeat_due(beat):     # the keep-alive's cadence is the connection's
                    beat = time.monotonic()
                    yield None                          # carries the engine's last pause/wait reason
                                                         #  (self.last_pause, ARCH 1.2 / SCHED-11)
                continue
            beat = time.monotonic()
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                on_token(int(line[2:]))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP")
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("RESUME "):          # P125x: the reused tokens of the read on these lines (the
                #  same figure the solo generator parses at its RESUME branch, and the one the engine's DONE
                #  carries): the engine prints it before its first PP line, so when the shared server's cut read
                #  comes back and logs "the <prio> prompt read continued: N of M tokens reused" (serve/server.py,
                #  P124b) the first item this generator yields already carries the engine's REAL figure -
                #  without this branch the batch driver left self.reused at the per-request 0 and the line said
                #  0 reused for a read that reused 42,240 (mortar lost_read.sh, 2026-11-28)
                try:
                    self.reused = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("RHB "):                # U5 read heartbeat: the pump kept read_live current; a
                yield None                               #  per-second heartbeat for whoever watches the read
            elif line.startswith(PAUSE_LINES):          # P3's interim pause/wait lines (ARCH 1.2): a heartbeat
                yield None                               #  carrying the reason (the pump recorded it)
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BQ "):                 # SAGUARO_SLOT_ADMIT: 1 = read beside the slots, on its own lines
                if line.split()[2:3] == ["1"]:
                    self._ctl_result = ("queued", True)
                    return
            elif line.startswith("BPLACE "):             # PLAN-p5-conv-identity item 5 (LIFE-I6): the engine placed
                #  this request - the booking rides _book_bplace_line, shared with _drain_control: a consumer that
                #  left before this line was read rides the finally's drain, and the booking must not depend on
                #  who read the line
                self._book_bplace_line(line)
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                raise engine_refusal(line[4:].strip())

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _book_bplace_line(self, line: str) -> None:
        """PLAN-p5-conv-identity item 5 (LIFE-I6): book the engine's placement answer - `BPLACE <slot> <mode>
        <tier> [conv=<id>]`, the row, the mode, the tier and the conversation id.  The driver no longer picks
        (D-003): the request's per-slot bookkeeping keys off this line, over what generate_batched stashed
        before the send (_adm_live / _adm_conv); the reused tokens ride the lines that report the read
        (RESUME, BRA's reused=, BDONE).  Shared by _control (the request reads its own line) and
        _drain_control (the consumer left early and the finally's drain reads the line this request's BGEN
        earned): the booking must not depend on who read the line - a BPLACE the drain consumes still stamps
        live["slot"] and claims the row, so generate_batched's finally recovers the slot from the live record,
        rides the queued phase, and _release_slot_when_done collects the placed slot's queue to its BDONE (the
        orphan's lines never answer to the next request the engine places on that slot)."""
        f = line.split()
        try:
            sl, mode, tier = int(f[1]), f[2], f[3]
        except (IndexError, ValueError):
            return                                  # not a placement: nothing is booked
        place = {"slot": sl, "mode": mode, "tier": tier}
        if len(f) >= 5 and f[4].startswith("conv="):
            try:
                place["conv"] = int(f[4][5:])
            except ValueError:
                pass
        self._bplace = place
        if 0 <= sl < len(self.slot_busy):
            with self.slot_cv:
                self.slot_busy[sl] = True           # the engine's word: from this line the request owns the slot
                self.slot_claims.add(sl)
            live = getattr(self, "_adm_live", None)
            if live is not None:
                live["slot"] = sl
                live["q"] = self.slot_q[sl]         # this placement's own queue (the pump made it at this line;
                #  no other BPLACE of this slot can come before this request reads its BQ: it holds the ctl lines)
                live["mode"], live["tier"] = mode, tier   # the placement's mode and tier on this request's own
                #  record: the turn record's (serve/server.py's _admission_wait override's on_turn) reads them
                #  from here - the shared _bplace can be reset and answered over by a concurrent request once
                #  generate_batched has released the ctl lock (REVIEW-RESULT F2)
                self.slot_live[sl] = live
            conv = getattr(self, "_adm_conv", None)
            self.slot_conv[sl] = conv               # PLAN-context-panel-held: from this prompt on, the slot
            #  holds this conversation - a read that gives way here keeps its part under THIS
            #  conversation's name, never the slot's previous holder's.  Unconditionally, as the base
            #  stamped: an anonymous admission (conv None) stamps None over what the slot held before,
            #  so holds_conversation (slot_conv read together with slot_held) never claims the slot
            #  still holds the previous conversation (REVIEW-RESULT F3)
            self.slot_kept.pop(sl, None)
            self.slot_held[sl] = []                 # the admission overwrites what the slot held
            # (no drain of the slot's queue here: the queue's lines always end at a terminal line its
            #  consumer reads - BDONE, or BRA 0 - and a consumer that left early rides
            #  _release_slot_when_done, whose background wait collects the tail to that BDONE.  A drain
            #  at this line would race the pump and eat the PREVIOUS request's unread lines - the
            #  engine may place this request on the slot the moment its BDONE is out, before this
            #  driver thread has read it.)
            logctx.set_slot(sl)

    def _owns_slot(self, slot, q) -> bool:
        """The slot is still this request's placement (its queue is the slot's current one): the engine has not
        placed another request there since.  A request whose slot was placed again leaves the slot's tables alone."""
        return q is None or (0 <= slot < len(self.slot_q) and self.slot_q[slot] is q)

    def _drain_control(self, until: str, timeout: float = 300.0, born: int | None = None, collect: list | None = None):
        """After a consumer left early: read the control lines up to the next `until` line (BQ) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = self.lines.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            if collect is not None and line.startswith("T "):
                collect.append(int(line[2:]))
            if line.startswith("BPLACE "):          # the placement this request's BGEN earned, booked exactly as
                #  _control would book it: the consumer that left before reading it (suspended on a heartbeat
                #  yield; the window is wide with slot admission off - the BGEN waits behind the in-flight
                #  old-way request) would otherwise leave the placed slot's queue stale - live["slot"] and the
                #  claim ride the line here, the finally's recovery hands the row back, and the queued phase's
                #  _release_slot_when_done collects the orphan's lines to its BDONE
                self._book_bplace_line(line)
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        """`BDONE <slot> <produced> <finish> <ms> [<hits> <lookups> <drafts accepted> <drafts offered>]` into this
        request's figures (the last four: the slot's own, engine 0.1.50+; an older engine's line has only the five)."""
        parsed = parse_bdone_line(" ".join(f))
        if parsed is None:
            # (glimmer-video-bounds-144 item 3: the engine prints its BDONE with fixed printf forms, so a broken
            #  one is corruption in the line stream: the request keeps the admission's figures - failing a fully
            #  answered request over a broken figures line would be worse, and the nonfinite end is read from the
            #  line's own word, not the parse - but the drop is said in the log, not silent)
            print(f"[saguaro] a malformed BDONE line was ignored: {' '.join(f)!r}", flush=True)
            return
        if isinstance(self.last, dict):
            self.last = {**self.last, "finish": parsed["finish"], "decode_ms": parsed["decode_ms"],
                         "generated": parsed["generated"] if parsed["generated"] is not None
                         else self.last.get("generated")}
            for key in ("hits", "lookups", "drafts_accepted", "drafts_offered"):
                if key in parsed:
                    self.last[key] = parsed[key]

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0, q=None):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine prints it
        in the same window).  Read it here, so the request's figures are the slot leg's (the background wait would eat it,
        and the request kept the admission's single token).  None when it does not come in `wait_s`: then the background
        wait takes over."""
        if slot >= len(self.slot_q):
            return None
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = (q or self.slot_q[slot]).get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, sync_s: float = 0.0, q=None):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation).  A read
        that stopped part-way answers `BRA <slot> 0 cancel kept=<n>` instead (G10): the slot holds stream[:kept] - the
        part it read - and the next BGEN of that prompt is routed back to it and continues the read there.
        `sync_s` > 0: wait up to that long here and return the tokens that came after `stream` (None: not done in time,
        the wait goes on in the background)."""
        if slot >= len(self.slot_q):                    # the engine restarted with fewer slots: this one is gone
            return None
        qs, busy, held = self.slot_q, self.slot_busy, self.slot_held   # this process's: restart() replaces them
        q = q or qs[slot]
        mine = qs[slot] is q        # placed again: this request ended already (its terminal line is in q) - no BSTOP,
        if mine:                    #  which would stop the request placed there now
            try:
                self._send(f"BSTOP {slot}")
            except EngineDied:
                pass
        releasing = self.slot_releasing
        if mine:
            releasing.add(slot)

        tail = list(stream or [])
        kept_read = [0]                             # G10: a stopped read's kept=<n>: the tokens its slot still holds
        end = time.monotonic() + 600.0

        def wait(until=None):
            nonlocal tail
            while time.monotonic() < (end if until is None else min(end, until)):
                try:
                    line = q.get(timeout=5.0 if until is None else max(0.05, min(5.0, until - time.monotonic())))
                except queue.Empty:
                    continue
                if line is None:
                    tail = []
                    break
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                        tail = []                            # (p3-refusals-row6: the `vram` end is gone - the engine
                    break                                    #  holds and retries for memory, never ends a slot for it)
                if line.startswith("BRE ") or (line.startswith("BRA ") and line.split()[2:3] == ["0"]):
                    tail = []                       # SAGUARO_SLOT_ADMIT: an admission that never started
                    if line.startswith("BRA "):     # G10: `BRA <slot> 0 cancel kept=<n>`: the read stopped part-way and
                        for x in line.split()[4:]:  #  kept its part in the slot - that part is what it holds now, and
                            if x.startswith("kept="):    #  the engine's placement routes the same prompt's next BGEN back
                                try:
                                    kept_read[0] = max(0, int(x[5:]))
                                except ValueError:
                                    pass
                    break
            else:
                if until is not None:
                    return False                    # not done in time: the background wait goes on
            with self.slot_cv:
                if qs[slot] is q:                   # (placed again meanwhile: the tables are the new request's)
                    held[slot] = list(stream[:kept_read[0]]) if kept_read[0] and stream \
                        else (tail[:-1] if stream and tail else [])
                    busy[slot] = False
                if mine:
                    releasing.discard(slot)
                self.slot_cv.notify_all()
            return True
        if sync_s > 0 and wait(time.monotonic() + sync_s):
            return tail[len(stream or []):] if stream and len(tail) >= len(stream) else []
        threading.Thread(target=wait, daemon=True).start()
        return None

    SLOT_KEEP_S = 5.0        # how long a slot waits for its request's next pass (it comes within milliseconds)

    def take_spill(self) -> list[int] | None:
        """SAGUARO_BATCH_WRAP_SPILL: the tokens the engine generated past this thread's last stop (None: not collected)."""
        tl = getattr(self, "_next_pass", None)
        spill = getattr(tl, "spill", None) if tl is not None else None
        if tl is not None:
            tl.spill = None
        return spill

    def collect_tail(self, on: bool = True) -> None:
        """A cut answer resumes from what the slot holds: the request closing on this thread collects the tokens the
        engine wrote past the consumer's last one (its BDONE wait, take_spill), so the next pass's prompt runs one
        token past the slot's held stream and continues it, rather than equal it and re-read from a checkpoint."""
        self._next_pass.collect = on

    def keep_slot_for_next(self, on: bool = True) -> None:
        """The pass this thread is closing has a next one: its slot waits for it (see slot_kept)."""
        self._next_pass.on = on

    def drop_kept_slots(self) -> None:
        """The request on this thread is over: a slot it kept for a next pass goes back."""
        me = threading.get_ident()
        with self.slot_cv:
            for b in [b for b, k in self.slot_kept.items() if k[0] == me]:
                del self.slot_kept[b]
            self.slot_cv.notify_all()
        self._next_pass.on = False

    BGEN_REFUSALS_MAX = 6    # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and how long a refused slot stays out of the picks

    def _park_slot(self, slot: int) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
        give it back: the engine's view has caught up, or the next refusal parks it again."""
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
        running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
        that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
        A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
        owner registers is never taken."""
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[saguaro] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2   # #656: how often one request's prompt read gives way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False, rank=None,
                      prio=None):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first.
        `new`: the request's first admission (SAGUARO_ADMIT_SHORT_FIRST orders only these).
        `rank` (P5 item 4, SCHED-5/8): the request's rank 0-9 or None (the default 5) - the waiters order by
        their EFFECTIVE rank when any carries one other than the default, and rank 0 waits for idle time.
        `prio` (P4, SAGUARO_PRIORITY_READS): the request's queue level (PRIO_LOW..PRIO_HIGH, or None = none named) -
        with the flag on the waiters order by it (a high request's read goes first) and a lower read in flight gives
        way when a high one arrives for the lines (generate_batched's ask)."""
        entry = [plen, time.monotonic(), new, cancel, rank, prio,
                 after_epoch]   # (length, arrival, ordered: SAGUARO_ADMIT_SHORT_FIRST, whose request: the room-wait
                         #  bound's elders, the request's rank: the admission order's key, the request's queue
                         #  level: P4's admission order and give-way, the epoch a read that gave way waits for)
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        behind = False                                  # PLAN-room-wait-bound: an elder waits for room and this
                                                        #  request is not it: it waits behind the elder
        try:
            while True:
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    now_behind = bool(self.room_elders) and cancel not in self.room_elders
                    if now_behind != behind:
                        self.room_blocked += 1 if now_behind else -1
                        behind = now_behind
                    turn = (not behind
                            and (after_epoch is None or self.ctl_epoch > after_epoch
                                 or not self._others_can_go(entry)))
                    if turn and new and (ADMIT_SHORT_FIRST > 0 or self._rank_ordering() or self._prio_ordering()):
                        turn = self._admit_next() is entry
                    if turn and rank == ranks.RANK_MIN:
                        # SCHED-8: rank 0 runs in idle time only - admitted when no rank >= 1 request is active
                        # (a slot busy) or queued (a waiter of rank >= 1), and idle_grace_s
                        # (SAGUARO_PRIORITY_IDLE_S) has passed since the last rank >= 1 request ended.  Held,
                        # never refused: it waits here for idle time like any waiter.
                        turn = ranks.rank0_may_run(
                            [(e[4] if len(e) > 4 else None) for e in self.wait_lens if e is not entry],
                            any(self.slot_busy), time.monotonic() - self._last_rank_end)
                left = deadline - time.monotonic() if deadline is not None else 0.5
                if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    if new and (ADMIT_SHORT_FIRST > 0 or self._rank_ordering() or self._prio_ordering()):
                        with self.slot_cv:              # a higher-ranked one came while this one waited in acquire()
                            first = self._admit_next() is entry
                        if not first:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if rank == ranks.RANK_MIN:
                        # SCHED-8's recheck after the acquire (the ordering recheck's rank-0 counterpart): a
                        # rank >= 1 request that started while this one waited in acquire() holds the lines -
                        # give them back and wait for idle time again.  The first admission AND a re-admission
                        # (#656's give-way re-queues here): the gate-to-acquire window is closed for either, so
                        # a rank >= 1 starting in it never finds a rank-0 one on the lines.
                        with self.slot_cv:
                            may = ranks.rank0_may_run(
                                [(e[4] if len(e) > 4 else None) for e in self.wait_lens if e is not entry],
                                any(self.slot_busy), time.monotonic() - self._last_rank_end)
                        if not may:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if cancel.is_set():
                    return False
                if self._client().heartbeat_due(beat):  # a heartbeat every 10 s, as the engine's own wait; it
                    beat = time.monotonic()             #  carries the engine's last pause/wait reason
                    yield None                          #  (self.last_pause, ARCH 1.2 / SCHED-11)
        finally:
            with self.slot_cv:
                if behind:
                    self.room_blocked -= 1
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    def _rank_ordering(self):
        """P5 item 4 (SCHED-5): whether rank ordering is in play for the current waiters - some waiter carries an
        explicit rank other than the default 5 (serve/ranks.ordering_active).  The lock is taken here (the callers
        hold slot_cv or not; slot_cv is a Condition over an RLock, so nesting is safe).  All default (or no rank
        at all): the plain order stands - the feature is neutral when every request is rank 5."""
        with self.slot_cv:
            return ranks.ordering_active([(e[4] if len(e) > 4 else None) for e in self.wait_lens])

    def _prio_ordering(self):
        """P4 (SAGUARO_PRIORITY_READS): whether the queue-level ordering is in play for the current waiters - the
        flag on and some waiter carries a level.  The lock is taken here (the callers hold slot_cv or not; slot_cv
        is a Condition over an RLock, so nesting is safe).  Off, or the flag on but no request named a level: the
        plain order stands - the feature is neutral when the flag is off, and when it is on but every waiter is a
        caller that named no level."""
        with self.slot_cv:
            if not priority_reads_on():
                return False
            return any(len(e) > 5 and e[5] is not None for e in self.wait_lens)

    def _kept_waiting(self, e) -> bool:
        """The waiter cannot take the control lines now, whatever its place: it is behind a room elder, or its read
        gave way and nobody was admitted since.  The caller holds slot_cv."""
        return (bool(self.room_elders) and len(e) > 3 and e[3] not in self.room_elders) or \
            (len(e) > 6 and e[6] is not None and self.ctl_epoch <= e[6])

    def _others_can_go(self, entry) -> bool:
        """Whether a read that gave way has somebody to wait for.  A rank-0 waiter is nobody: it runs only when no
        higher rank waits.  The caller holds slot_cv."""
        return any(e is not entry and not self._kept_waiting(e)
                   and not (len(e) > 4 and e[4] == ranks.RANK_MIN) for e in self.wait_lens)

    def _admit_next(self):
        """Who takes the control lines next (the caller holds slot_cv).  P5 item 4 (SCHED-5, D-032): when some
        waiter carries an explicit rank other than the default 5, the highest EFFECTIVE rank first - aged +1 per
        60 s of waiting, capped at base + 3 and at 9, rank 0 never ages - FIFO within a rank; admission order
        only, a request once admitted is at its BASE rank.  Next, P4 (SAGUARO_PRIORITY_READS, when some waiter
        carries a queue level): the highest level first, FIFO inside one level - a high request's read goes before
        the normals and lows waiting behind it.  Otherwise SAGUARO_ADMIT_SHORT_FIRST=<tokens>: the new
        request whose prompt is at most that long (it reads little) before a longer one, in arrival order within
        each; a longer one that has waited SAGUARO_ADMIT_MAX_WAIT_S counts as short (it is never held back for
        good).  Off (unset or 0) and no ranks or levels in play: whoever gets the lock first, as before.  Only the
        order changes, never what is read.  New waiters only, as SAGUARO_ADMIT_SHORT_FIRST's: a resumed read's
        place is the epoch's (`after_epoch` - the requests waiting when it gave way go first), and the level order
        never demotes a high read.  A waiter that cannot go now (_kept_waiting) is never named: the others would wait
        for it, and it for them."""
        now = time.monotonic()
        waiters = [e for e in self.wait_lens if not self._kept_waiting(e)]
        if ranks.ordering_active([(e[4] if len(e) > 4 else None) for e in self.wait_lens]):
            return min(waiters, default=None,
                       key=lambda e: (-ranks.effective_rank(e[4] if len(e) > 4 else None, now - e[1]), e[1]))
        if priority_reads_on() and any(len(e) > 5 and e[5] is not None for e in self.wait_lens):
            ordered = [e for e in waiters if len(e) > 2 and e[2]]
            if not ordered:
                return None
            return min(ordered, key=lambda e: (-(e[5] if len(e) > 5 and e[5] is not None else PRIO_NORMAL), e[1]))
        ordered = [e for e in waiters if len(e) > 2 and e[2]]
        if not ordered:
            return None
        return min(ordered, key=lambda e: (0 if e[0] <= ADMIT_SHORT_FIRST or now - e[1] >= ADMIT_MAX_WAIT_S else 1,
                                           e[1]))

    def _shorter_waiting(self, plen: int) -> bool:
        """#656: someone waits for the control lines with a prompt under half this one's: worth giving way to.
        (PLAN-room-wait-bound: one waiting behind an elder for room is not - it cannot go on anyway.)"""
        with self.slot_cv:
            def going_on(e):
                return not (self.room_elders and len(e) > 3 and e[3] not in self.room_elders)
            return any(e[0] * 2 <= plen and not (len(e) > 4 and e[4] == ranks.RANK_MIN)   # (rank 0: idle time only)
                       for e in self.wait_lens if going_on(e))

    def _high_waiting(self) -> bool:
        """P4 (SAGUARO_PRIORITY_READS): a high-priority request waits for the control lines (and is not held back
        by a room elder for one - it cannot go on anyway, as #656's rule): the arrival that makes a lower-priority
        read in flight give way at its next chunk boundary, keeping what it read (the brief: paused, keeping what
        it read, when a high request arrives)."""
        with self.slot_cv:
            def going_on(e):
                return not (self.room_elders and len(e) > 3 and e[3] not in self.room_elders)
            return any(len(e) > 5 and e[5] == PRIO_HIGH and going_on(e) for e in self.wait_lens)

    def _remember_turn(self, prompt, out, gen0, ids, sampling, cancel) -> None:
        """PLAN-port-conv-reuse: remember one answered turn, by its tokens - the prompt as sent and every
        token the engine made for the reply (`out[gen0:]`; the slot's own held stream is that less the last
        one).  Both sites that see a finished answer call this: the BDONE branch (the consumer drained to
        BDONE) and the finally's EOS path (the consumer broke on the stop token and closed, so the BDONE
        branch never ran - turn-reuse-stop-142).  The rule is the same at both: nothing is remembered while
        the request is cancelled, or without the server's `_turn` messages; a cut or partial answer reaches
        neither site."""
        if cancel.is_set():
            return
        turn = (sampling or {}).get("_turn")
        if turn is None:
            return
        # (the boundary's base: a call that went on after earlier segments - or made a hand-back itself -
        #  has the original prompt plus what they wrote, and the generation prompt is no longer at its end;
        #  the server names the original length (_turn_hist), a hand-back this call made leaves it at `ids`.
        #  A call that ran whole needs neither, and remember derives the boundary.)
        hist = (sampling or {}).get("_turn_hist")
        if not isinstance(hist, int) or isinstance(hist, bool) or not 0 < hist <= len(prompt):
            hist = len(ids) if len(prompt) > len(ids) else None
        self.turn_reuse.remember(list(prompt), list(out[gen0:]) if gen0 is not None else [],
                                 (sampling or {}).get("_gen_tail"), turn, hist)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Every request goes to a slot from its first token (PLAN-solo-mode-flag): a BGEN that names no
        slot - the engine places it (PLAN-p5-conv-identity item 5, D-003: it answers BPLACE <slot> <mode> <tier>
        [conv=<id>], and a BGEN it cannot place is answered ERR BGEN:, which this request takes as a wait for
        capacity, never a refusal), then the slot's own BT lines until
        BDONE.  A slot left alone decodes at solo speed in place, on its own sessions, so there is no solo-vs-slot split and no copy between the two homes
        either way.  PLAN-solo-loop-removal step 4: the main context's solo leg is gone with the engine's decode
        loop - an admission a slot could not hold (BRA 0 ram / solo) waits for a running request to end, or for
        the engine's own give to complete (paul-kv-giveway-164k-2, RCA item C: it is never failed for memory -
        ContextTooLong and device faults are the only request-time refusals left), and tries a slot again.  Several
        requests run at once; the
        control lines (prompt reading, admission) are taken one request at a time - and a long prompt read gives way
        at a chunk boundary to a waiting request with a much shorter prompt (#656: `BYIELD <slot>`; the part read
        waits in a slot and the read goes on after).  A consumer that stops early leaves the engine in step: an
        admission to its BQ, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self._next_pass.spill = None                    # (a pass's spill is read right after it, never by a later one)
        self._next_pass.collect = False
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.progress_new = self.progress_read_ms = self.read_done = None   # (per-request read stats, per request)
        born = self.gen                                 # the engine process this request is sent to
        keys = self.sampling_keys(sampling or {})
        rank = sampling.get("_rank") if isinstance(sampling, dict) else None   # (P5 item 4, SCHED-4: the
        if not (isinstance(rank, int) and not isinstance(rank, bool)             #  request's rank, or None
               and ranks.RANK_MIN <= rank <= ranks.RANK_MAX):                    #  = the default 5)
            rank = None
        prio = sampling.get("_priority") if isinstance(sampling, dict) else None   # (P4: the request's queue level -
        if not (isinstance(prio, int) and not isinstance(prio, bool)              #  what Service.check_request
                and PRIO_LOW <= prio <= PRIO_HIGH):                               #  resolved; None = none named)
            prio = None
        out: list[int] = []
        pending: list[int] = []
        prompt, left = list(ids), int(max_new)
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        ok = yield from self._take_control(cancel, len(prompt), new=True, rank=rank, prio=prio)
        if not ok:
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        sq = None                       # this placement's own slot queue (BPLACE's: the pump made it at that line) -
        #  the slot's lines read from it only, and the slot's tables are touched only while it is still the slot's
        live = None                     # this request's slot_live record: the BPLACE branch stamps live["slot"] with
        #  the row the engine placed, so the finally can give a claim back even when the consumer left before
        #  generate_batched read _bplace (the local `slot` is assigned only after _control returns)
        phase = "none"            # (admit -> queued -> slot)
        stop_sent = False
        memory_end: list[str] = []
        yields, refused = 0, 0
        again = False       # ... or waited for room and tries a slot again
        room_tries = 0      # PLAN-room-wait-bound: how many times a slot refused this request's memory ...
        room_since = 0.0    # ... and when it first waited for room (after ROOM_ELDER_TRIES / ROOM_ELDER_WAIT_S
                            # whichever is first, new requests wait behind it)
        room_idle = [0, 0.0]   # wait-forever-refusal: [0]: the refusals IN A ROW with nothing running to give memory
                            # back, [1]: since when memory was said to be on its way with nothing running
                            # (_leave_slot bumps [0]; a running request ending - memory coming back - resets it.  Past
                            # ROOM_IDLE_REFUSALS_MAX the need is past everything this engine can ever free: the
                            # request ends with the numbers instead of waiting for ever - the int-14a hang)
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        cut_epoch = None    # P4: the engine cut this read for a high one (BRA 0 yield): the waiters then go first
        try:
            while True:   # every request goes to a slot (BGEN) from its first token (PLAN-solo-mode-flag): an
                          # admission a slot could not hold waits for room and tries a slot again (PLAN-solo-loop-removal
                          # step 4: the main context's solo leg is gone with the engine's decode loop)
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt), after_epoch=cut_epoch, rank=rank,
                                                       prio=prio)
                    cut_epoch = None
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                direct = False      # SAGUARO_SLOT_ADMIT: this admission was read beside the slots
                while True:
                    if slot is None:
                        # PLAN-p5-conv-identity item 5 (D-003, SCHED-3): the engine places - this request's BGEN
                        # names no slot and the driver no longer picks a row (pick_slot is gone).  What the driver
                        # waits for here is room only: a slot the engine can place into.  The busy mirror is the
                        # engine's own word (BPLACE claims it, the release paths give it back), so "some slot looks
                        # free" is the capacity signal; the engine has the last say - a BGEN it cannot place is
                        # answered ERR BGEN: below, and this request waits for a slot to free and tries again.
                        # With no room the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        while True:
                            deadline = getattr(cancel, "_strata_queue_deadline", None)
                            if deadline is not None and time.monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            with self.slot_cv:
                                # PLAN-room-wait-bound: an elder waits for room and this request is not it - a
                                #  request that has not started waits behind the elder, even with a slot free
                                behind = bool(self.room_elders) and cancel not in self.room_elders
                                room = any(not self.slot_busy[b] for b in range(self.batch))
                                if not behind and room:
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    break
                                if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                    admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                    self.admitting += 1
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                room = any(not self.slot_busy[b] for b in range(self.batch))
                                if not room:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[saguaro] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if not room or behind:
                                    wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                    self.slot_cv.wait(timeout=min(1.0, max(0, wait_remaining)))
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt), rank=rank, prio=prio)
                                if not ok:
                                    return
                                holding, born = True, self.gen
                    if slot is not None and self._yielded is not None:   # it gave way: the others waiting then go first
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch, rank=rank,
                                                           prio=prio)
                        if not ok:
                            return
                        holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    # PLAN-p5-conv-identity item 5 (D-003): the request names no slot - the engine places it and
                    # answers BPLACE <slot> <mode> <tier> [conv=<id>] on the control lines.  The per-slot bookkeeping
                    # (slot_busy / claims, slot_live, slot_conv, the stale queue drain, slot_held) rides that line,
                    # in _control's BPLACE branch over what this request stashes below; the reused figure rides the
                    # lines that report the read (RESUME, BRA's reused=, BDONE) - the driver's G10 booking of it is
                    # gone with the routing that needed it.
                    # P4 (SAGUARO_PRIORITY_READS): the request's queue level rides the line as prio=<0|1|2> - the
                    # engine's read scheduling cuts a low or normal read for a queued high one (BRA 0 yield, below)
                    # and never gives a high read's turn away.  Off: no key, the line exactly as before.  Past
                    # YIELDS_MAX cuts the level is not sent again (the read is not cut once more).
                    pk = (f" prio={prio if prio is not None else PRIO_NORMAL}"
                          if priority_reads_on() and yields < self.YIELDS_MAX else "")
                    head = f"BGENI {left}{keys}{pk} {embeddings}" if embeddings else f"BGEN {left}{keys}{pk}"
                    live = {"slot": None, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0, "generated": 0,
                            "started": time.time(), "first_token": None}
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    self._bplace = None                     # (this send's answer; an ERR BGEN: leaves it None)
                    self._adm_live, self._adm_conv = live, (sampling or {}).get("_conv_id")
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into (the engine's -
                        nonlocal asked   # BPLACE's; a read only gives way once it has started, so none yet: no BYIELD)
                        sl = slot if slot is not None else (self._bplace["slot"] if self._bplace else None)
                        if asked or sl is None or embeddings or yields >= self.YIELDS_MAX:
                            return
                        lvl = prio if prio is not None else PRIO_NORMAL
                        gated = priority_reads_on()
                        # P4 (SAGUARO_PRIORITY_READS): a lower-priority read gives way at its next chunk boundary -
                        # keeping what it read (the slot's hold; the resend continues there), the brief's "paused,
                        # keeping what it read, when a high request arrives" - when a high request waits for the
                        # lines.  A high read never gives way (the brief: never lowered or paused), so with the flag
                        # on #656's shorter-waiter rule stands for it no more either; normal vs low keeps today's
                        # rule (#656).  Off: #656 alone, as before.
                        if (gated and lvl != PRIO_HIGH and self._high_waiting()) or \
                                ((not gated or lvl != PRIO_HIGH) and self._shorter_waiting(len(prompt))):
                            self._send(f"BYIELD {sl}")
                            asked = True

                    def note_progress():
                        # the terminal layer's live prompt counter (the batch admission path)
                        if self.progress and live["state"] == "reading":
                            live["prompt_read"] = self.progress[0]
                    try:
                        for x in self._control(cancel, pending.append, on_quiet=lambda: (ask(), note_progress())):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                note_progress()
                                yield None
                    except ValueError as e:
                        # #1994 / PLAN-p5-conv-identity item 5 (SCHED-3): the engine answered ERR BGEN: - it has no
                        # free slot for this request (its BGEN names no row, D-003: the refusal is the engine's
                        # capacity speaking), or the line was malformed.  That is not the request's fault and nothing
                        # was read: wait for a slot to free at the loop head and try again - never a 400 for the
                        # conversation.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[saguaro] parallel: the engine has no free slot ({e}); waiting for one to free "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if slot is not None:   # a previous attempt's slot: its bookkeeping goes back (the engine
                            #  places now - there is no slot to park, and the loop head waits for room)
                            with self.slot_cv:
                                if self._owns_slot(slot, sq):
                                    self.slot_live[slot] = None
                                    self.slot_held[slot] = []
                                    self.slot_busy[slot] = False
                                    self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                        phase = "none"
                        self._ctl_erred = False
                        slot = None
                        if refused > self.BGEN_REFUSALS_MAX:
                            # ERR-8 (D-038, Ken 12-15): gpu_busy is gone - the slots not being free right now is a
                            # wait, not a refusal (the old GpuBusy's 503): heartbeats out for the moment the old
                            # Retry-After said, then the slot hunt goes on and the refusal count starts over.
                            print("[saguaro] parallel: the engine's batch slots are not free right now; "
                                  "waiting (heartbeats out) and trying again", flush=True)
                            until = time.monotonic() + 5.0
                            while time.monotonic() < until:
                                if cancel.is_set():
                                    return
                                yield None
                                time.sleep(0.5)
                            refused = 0
                        continue
                    if self._bplace is None:
                        raise EngineDied("the engine answered a BGEN without a BPLACE: it places no request "
                                         "(PLAN-p5-conv-identity needs the engine's BGEN intake)")
                    slot = self._bplace["slot"]
                    sq = live.get("q")
                    if not 0 <= slot < len(self.slot_busy):
                        # the booking side ignores a row outside the batch (_book_bplace_line books only
                        #  0 <= sl < len(slot_busy)); the use side taking the row as given would IndexError the
                        #  request thread instead of a clean EngineDied - the two guards agree (REVIEW-RESULT
                        #  F4).  The engine cannot emit one (it places only its own rows); the finally's drain
                        #  still reads this admission's control lines to its BQ, leaving the channel clean
                        raise EngineDied(f"the engine placed this request on slot {slot}, which this engine "
                                         f"does not have (it has {len(self.slot_busy)})")
                    if self._ctl_result and self._ctl_result[0] == "queued":
                        # SAGUARO_SLOT_ADMIT: the engine reads this prompt into the slot beside the decoding slots and
                        # answers on the slot's lines; the control lines are the next request's meanwhile
                        phase = "queued"
                        self.ctl.release()
                        holding = False
                        try:
                            adm = yield from self._admission_wait(slot, cancel, live)
                        except (ValueError, EngineDied):
                            phase = "none"                  # refused (BRE) or gone: the engine holds nothing here
                            raise
                        cont = adm["start"]
                        phase = "slot" if cont else "none"
                        direct = True
                        if cont:
                            live["_room"] = "held"           # (_leave_slot: a running request, not an attempt)
                            self._room_elder_leave(cancel)   # PLAN-room-wait-bound: answered in a slot now - the
                            #                                 requests waiting behind it go on
                            self.last = adm["figures"]
                            # G10: the engine's own figure wins over the booked kept= (a slot taken over in the
                            #  meantime or a prompt read again from 0 must not leave the continue line of
                            #  Service._sliced logging the stale booking as "reused")
                            self.reused = int(adm["figures"].get("reused") or 0)
                        elif adm.get("why") == "nonfinite":
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        elif adm.get("why") in ("ram", "solo"):
                            # no slot memory for this prompt, nothing of it read: it waits for room, then a slot
                            gone, slot, gen0, again = slot, None, None, True
                            room_tries += 1
                            room_since = room_since or time.monotonic()
                            yield from self._leave_slot(gone, adm["why"], cancel, left,
                                                              room_tries, room_since, len(prompt), room_idle, q=sq,
                                                              rank=rank, more=bool(adm.get("more")),
                                                              lack=adm.get("lack"))
                        elif adm.get("why") == "yield" and not cancel.is_set():
                            # P4: the engine cut this read at a chunk boundary for a queued high request (prio=); it
                            # kept its part in the slot (kept=<n>).  It goes again: the placement routes the same
                            # prompt back to that slot and the read goes on there, nothing re-read.
                            gone, slot, gen0, again = slot, None, None, True
                            yields += 1
                            with self.slot_cv:
                                if self._owns_slot(gone, sq):
                                    self.slot_held[gone] = list(prompt[:adm.get("kept", 0)])
                                    self.slot_live[gone] = None
                                    self.slot_busy[gone] = False
                                    self.slot_claims.discard(gone)
                                cut_epoch = self.ctl_epoch
                                self.slot_cv.notify_all()
                        elif adm.get("kept"):
                            # G10: the stopped read kept its part in this slot (`BRA 0 cancel kept=<n>`): book it as
                            # what the slot holds, so this prompt's next BGEN is routed back and continues the read.
                            self.slot_held[slot] = list(prompt[:adm["kept"]])
                        break
                if again:
                    again = False
                    if cancel.is_set():
                        return
                    continue                                # the loop head: the main-context leg, or a slot
                if holding:
                    self.ctl.release()
                    holding = False
                if not cont:
                    return
                live.update(state="decoding", first_token=None if direct else time.time(), generated=len(out))
                # the admission's own token: the slot feeds it first (read beside the slots: its first BT is the first)
                gen0 = len(out) if direct else len(out) - 1
                if direct and cancel.is_set() and not stop_sent:   # (a BSTOP while it was queued may have come too late)
                    self._send(f"BSTOP {slot}")
                    stop_sent = True
                while True:
                    try:
                        line = (sq or self.slot_q[slot]).get(timeout=10.0)
                    except queue.Empty:
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        yield None                        # a heartbeat every 10 s: a paused or quiet slot never
                        continue                          #  times out by itself (SCHED-11: no server default
                                                          #  deadline - the client's deadline ended a wait before
                                                          #  its BGEN went out, and is cleared then)
                    if line is None:
                        phase = "none"
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if live.get("first_token") is None:
                            live["first_token"] = time.time()
                        if cancel.is_set():
                            if not stop_sent:
                                self._send(f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                    elif line.startswith(f"BWAIT {slot} memory_end "):   # the figures of the memory end that follows
                        memory_end = line.split()[3:]
                    elif line.startswith(PAUSE_LINES):  # P3's interim pause/wait lines (ARCH 1.2): a heartbeat
                        yield None                       #  carrying the reason; the slot stays reserved until
                                                         #  its BDONE (Q8: BPAUSE does not free the slot record)
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        if f[3:4] == ["memory"]:    # (D-054: nothing could make room; the server says it in the answer)
                            self.last = {**self.last, "memory_end": memory_end_note(memory_end)}
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        mine = self._owns_slot(slot, sq)        # (placed again already: the new request's tables)
                        if mine:
                            self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:             # #879: the engine dropped the slot's state
                            if mine:
                                self.slot_held[slot] = []
                            raise_bad_finish(f[3])
                        # (p3-refusals-row6: the `vram` / `ram` ends are gone from the engine - it holds and
                        #  retries for memory (BWAIT heartbeats) and never ends a slot for it, so no branch here
                        #  reads those words any more.  D-053: the memory classes are the last resort only -
                        #  _leave_slot's bound - and a finish word is not that site.)
                        self._remember_turn(prompt, out, gen0, ids, sampling, cancel)
                        left = int(max_new) - len(out)
                        # (PLAN-solo-mode-flag: a slot left alone decodes at solo speed in place, so the request is never moved back to the solo path mid-reply;
                        #  PLAN-solo-loop-removal step 4: the main context is no longer a home at all)
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            # P5 item 4 (SCHED-8): whatever ended it, this request's end is when the rank >= 1 traffic stopped -
            # the rank-0 idle rule's clock (a rank-0 waiter counts its grace from here; None counts as the
            # default 5, which is rank >= 1).
            if rank != ranks.RANK_MIN:
                self._last_rank_end = time.monotonic()
            # SAGUARO_BATCH_WRAP_SPILL: a next pass follows (a budget's wrap-up): collect what the engine ran past the stop
            #  - or a cut answer's tail (collect_tail): the tokens past the consumer's last, for its resume
            wrap = BATCH_WRAP_SPILL and getattr(self._next_pass, "on", False)
            spill = [] if wrap or getattr(self._next_pass, "collect", False) else None
            self._next_pass.collect = False
            try:
                if phase == "admit" and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase == "admit" and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "admit":
                    line = self._drain_control("BQ", born=born)
                    if line and line.startswith("BQ ") and line.split()[2:3] == ["1"]:
                        phase = "queued"
            except EngineDied:
                pass
            if slot is None and live is not None and live.get("slot") is not None:
                slot, sq = live["slot"], live.get("q")     # the engine placed this request (BPLACE claimed the slot) but _control had
                #  not returned yet: the consumer left mid-admission.  The claim must be given back below.
            bdone_in = False
            if phase == "slot" and slot is not None and out and out[-1] in self.eos_ids and self.gen == born:
                bd = self._bdone_after_eos(slot, q=sq)            # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    bdone_in = True
                # (turn-reuse-stop-142: the answer ended by itself - the EOS token - but the consumer closed
                #  before the BDONE branch ran.  Remember it here, on the EOS alone when no BDONE came in
                #  time; a nonfinite BDONE dropped the slot's state, so it remembers nothing.)
                if bd is None or bd.split()[3:4] != ["nonfinite"]:
                    self._remember_turn(prompt, out, gen0, ids, sampling, cancel)
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            self._room_elder_leave(cancel)             # PLAN-room-wait-bound: whatever ended it, the requests
            #                                          waiting behind it go on
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            if reserved is not None:
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None:
                # the engine may have placed another request on this slot already (after this one's terminal line):
                #  then the slot's tables are that request's - this one reads its own queue to its end and leaves them
                mine = self._owns_slot(slot, sq)
                if mine:
                    self.slot_live[slot] = None
                if getattr(self._next_pass, "on", False):
                    self._next_pass.on = False
                    if mine:
                        with self.slot_cv:
                            self.slot_kept[slot] = (threading.get_ident(), time.monotonic() + self.SLOT_KEEP_S)
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    with self.slot_cv:
                        if mine:
                            self.slot_held[slot] = stream[:-1] if stream else []     # as the BDONE wait leaves it
                            self.slot_busy[slot] = False
                            self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()
                elif phase in ("slot", "queued"):
                    if mine:
                        self.slot_held[slot] = []
                    # G10's queued-phase stream/wait ride on slot_keepread: an older engine's kept read does not
                    #  exist, and there the consumer that left mid-read must return at once as before (no 2 s
                    #  BRA 0 wait, no spill figure for a keep that never happens).
                    stream = (list(prompt) + out[gen0:] if phase == "slot" and gen0 is not None and len(out) > gen0
                              else list(prompt) if phase == "queued" and self.slot_keepread else None)
                    # G10: a read the priority preemption cut (or a client that left mid-read): wait briefly for its
                    # BRA 0 kept=<n> here - the cut request re-queues behind the one it stepped aside for and comes
                    # back; the engine's placement routes the same prompt to the slot that holds what the read kept
                    # (PLAN-p5-conv-identity: its table matches the conversation, its held streams serve it).
                    t_wait = time.monotonic()
                    after = self._release_slot_when_done(
                        slot, stream, q=sq,
                        sync_s=10.0 if spill is not None and stream
                        else 2.0 if self.slot_keepread and phase == "queued" and cancel.is_set() else 0.0)
                    #  freed at its BDONE (or, queued: at its BRA 0)
                    if wrap and stream:
                        print(f"[saguaro] wrap spill: waited {(time.monotonic() - t_wait) * 1000:.0f} ms for slot {slot}'s "
                              f"BDONE ({'none: background wait' if after is None else f'{len(after)} tokens'})", flush=True)
                        with self.slot_cv:              # the keep runs from the wait's end, not from before it
                            if slot in self.slot_kept:
                                self.slot_kept[slot] = (self.slot_kept[slot][0], time.monotonic() + self.SLOT_KEEP_S)
                    if after is not None and spill is not None:
                        self._next_pass.spill = after
                    if mine:
                        self.slot_claims.discard(slot)            # (the BDONE wait owns it now)
                else:
                    with self.slot_cv:
                        if self._owns_slot(slot, sq):
                            self.slot_busy[slot] = False
                            self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()

    # PLAN-solo-loop-removal step 4: the main context's solo leg is gone with the engine's decode loop - a request
    # lives in a slot from its first token, and an admission a slot could not hold waits for room and tries a slot
    # again (the engine's own admission rests the parked conversations and shrinks the cache before it refuses:
    # step 1).  What is left of the old fallback:

    ROOM_ELDER_TRIES = 3      # PLAN-room-wait-bound: a request no slot has memory for becomes an elder after this
    ROOM_ELDER_WAIT_S = 60.0  # many refusals, or after this long waiting for room - whichever is first
    NO_ROOM_WAIT_S = 2.0      # paul-kv-giveway-164k-2 (RCA item C): with nothing running, how long a request waits
                              # for the engine's own give to complete before a slot is tried again
    ROOM_MORE_WAIT_S = 300.0  # how long an engine may say "memory is on its way back" (a disk that hangs says it for ever)
    ROOM_IDLE_REFUSALS_MAX = 2  # wait-forever-refusal (D-053's last resort - the one site a memory refusal is
                              # allowed, and only where the engine's own state says no give-way can run): the room
                              # refusals IN A ROW with nothing running to give
                              # memory back (the engine's synchronous give ran inside each admission before its BRA)
                              # past which waiting for a slot cannot answer the request: it ends with a clear error
                              # carrying the numbers, the way ContextTooLong ends one that cannot fit even alone.
                              # The int-14a hang is the shape this bounds: a need past everything the card can ever
                              # free (the fake's 1 MiB card vs a 128-token prompt's 1966080 B) refused every BGEN
                              # for ever - 319 identical retries.  Item C's wait (NO_ROOM_WAIT_S) says the give
                              # completes by the retry, so the first idle refusal waits and retries; a second is the
                              # card's "all it can" once more; the third ends the request - the wait never runs past
                              # ROOM_IDLE_REFUSALS_MAX + 1 of them.

    def _room_elder_set(self, cancel) -> None:
        """PLAN-room-wait-bound: this request has waited for room long enough (or too many times): from now on new
        requests that have not started wait behind it, so the running ones end and it gets the room.
        Idempotent; it leaves with _room_elder_leave when the request is answered or ends."""
        with self.slot_cv:
            if cancel not in self.room_elders:
                self.room_elders.add(cancel)
                self.slot_cv.notify_all()

    def _room_elder_leave(self, cancel) -> None:
        """This request is answered or has ended: the requests waiting behind it go on."""
        with self.slot_cv:
            if cancel in self.room_elders:
                self.room_elders.discard(cancel)
                self.slot_cv.notify_all()

    def _leave_slot(self, slot: int, why: str, cancel, left: int, tries: int = 0, since: float = 0.0,
                    plen: int = 0, room_idle=None, q=None, rank=None, more: bool = False, lack=None):
        """A slot has no memory for its request: the slot is freed, and the request waits until one of the requests
        that was running ends - that gives its memory back - yielding None heartbeats, then a slot is tried again.
        With nothing running the engine's own give may still be completing (a settle parking conversations, the RAM
        tier giving, a card still busy), so the request waits NO_ROOM_WAIT_S for that course - heartbeats out - and
        is then handed back for another slot try: one refusal is never the end (paul-kv-giveway-164k-2, RCA item C:
        the engine's give completes by the retry, and a conversation within --max-context is answered).  But
        ROOM_IDLE_REFUSALS_MAX refusals IN A ROW with nothing running to give memory back end it with a clear error
        carrying the numbers (wait-forever-refusal; D-053's last resort - the one site a memory refusal is allowed,
        and only where the engine's own state says no give-way can run): past that the need is past everything this
        engine can ever free and waiting for a slot cannot answer it - the int-14a hang's shape (the engine's
        synchronous give ran inside each admission before its BRA, so an idle refusal is the card's own "all it
        can", twice over).  Always
        returns False otherwise: a slot is tried again - the main context is no longer a home (PLAN-solo-loop-
        removal step 4).  `tries`: how many times a slot has refused this request's memory, `since`: when it first
        waited for room - after ROOM_ELDER_TRIES refusals or ROOM_ELDER_WAIT_S seconds (whichever is first) the
        request becomes an elder: new requests that have not started wait behind it (_room_elder_set), so the running
        ones end and it gets the room.  `plen`: the prompt's tokens - a conversation that cannot fit the context even
        alone (PLAN-room-wait-bound) is refused at once with its sizes, not waited for.  `room_idle`: the caller's
        [count] of the refusals in a row with nothing running - bumped here, reset when a running request ends (its
        memory is back: the wait is making progress).  Call it without the control lines; the slot is the caller's no
        more.  `q`: the refused placement's queue - a slot placed again since is the new request's, left alone.
        `more`: the engine says memory is on its way back (a save landing, a card busy): a slot is tried again after
        NO_ROOM_WAIT_S whatever runs, and for ROOM_MORE_WAIT_S with nothing running such refusals do not count
        towards the last resort (room_idle[1]: since when).
        `lack`: what the engine said it was short of (short_mib / available_mib / reserve_mib)."""
        with self.slot_cv:
            if self._owns_slot(slot, q):
                if self.slot_live[slot] is not None:
                    self.slot_live[slot]["_room"] = "refused"   # (who waits for this slot sees no memory come back)
                self.slot_live[slot] = None
                self.slot_busy[slot] = False
                self.slot_claims.discard(slot)
            self.slot_cv.notify_all()
            before = {b: self.slot_live[b] for b, v in enumerate(self.slot_busy) if v}
        if cancel.is_set() or left <= 0:
            return False                              # (the old memory refusal at this guard is gone - D-053: a
                                                      #  memory refusal only where nothing could make the request
                                                      #  viable, and this is not that site; the caller's cancel
                                                      #  check ends a cancelled request)
        ctx = getattr(self, "max_context", 0)
        if plen and 0 < ctx and plen + left > ctx:      # PLAN-room-wait-bound: it can never be answered - waiting
            raise ContextTooLong(                       #  for a slot cannot help (it does not fit even alone)
                f"maximum context length is {ctx:,} tokens; this conversation's prompt ({plen:,} tokens) and the "
                f"{left:,} tokens still allowed do not fit it even alone, so waiting for a slot cannot answer it; "
                "requests are never truncated")
        coming = more
        if any((live or {}).get("_room") == "held" for live in before.values()) and room_idle is not None:
            room_idle[1] = 0.0
        elif more and not before and room_idle is not None:
            room_idle[1] = room_idle[1] or time.monotonic()
            more = time.monotonic() - room_idle[1] < self.ROOM_MORE_WAIT_S
            if more:
                room_idle[0] = 0                         # (the refusals in a row start over)
        if not before and room_idle is not None and not more:
            # wait-forever-refusal (D-053, Ken 12-18): a memory refusal is allowed ONLY when nothing could make the
            # request viable - every give-way exhausted and the only other outcome an OOM kill.  The engine's own
            # state says that here: its admission's synchronous give ran inside every refusal that led here (it
            # parks the idle conversations and shrinks the expert cache to its working minimum before each BRA),
            # `before` is empty - nothing is running that will finish and give memory back - and the refusals in a
            # row are past what that give can ever do.  While any of those could still run the request waits (the
            # count never starts while something runs, and a running request ending resets it); past them the need
            # is past everything this engine can ever free and the request ends with the numbers, as ContextTooLong
            # ends one that cannot fit the context even alone - not a wait for ever (the int-14a hang).
            room_idle[0] += 1
            giveway_exhausted = room_idle[0] > self.ROOM_IDLE_REFUSALS_MAX   # D-053's condition, named: the
            #  engine's own state says no give-way can run (its give ran to its end inside every admission that
            #  refused, nothing is running that will give memory back) - the one site a memory refusal is allowed.
            if giveway_exhausted:
                k = lack or {}
                ram = " (no RAM to pin its context" + (
                    f": at least {k['short_mib']:,} MiB more is needed, {k.get('available_mib', 0):,} MiB are available "
                    f"and {k.get('reserve_mib', 0):,} MiB of them are kept free for the system" if "short_mib" in k else "") + ")"
                raise (EngineOutOfRam if why == "ram" else EngineOutOfVram)(
                    f"the engine refused this conversation's memory {room_idle[0]} times in a row with nothing "
                    f"running to give memory back and its give-way exhausted - "
                    + (f"the memory on its way did not come within {self.ROOM_MORE_WAIT_S:.0f} s" if coming else
                       "no idle conversation or save holds RAM any more" if why == "ram" else
                       "the expert cache at its working minimum, the idle conversations parked")
                    + (ram if why == "ram" else
                       " (no VRAM / no slot budget: the card's give-way gave all it can)")
                    + f": waiting for a slot cannot answer it - this conversation's prompt ({plen:,} tokens) and "
                    f"the {left:,} tokens still allowed need more memory than this engine can free"
                    + (f" within the {ctx:,}-token context" if ctx else "")
                    + "; send a shorter conversation, run fewer at once, or start the engine with more memory")
        print(f"[saguaro] slot {slot} could not hold this conversation"
              f" ({'no RAM' if why == 'ram' else 'no VRAM / no slot budget'}): it "
              + ("waits for memory that is on its way back, then tries a slot again" if more else
                 f"waits for one of {len(before)} running requests to end" if before else
                 f"waits for the engine's own give to complete, then tries a slot again (one refusal alone never "
                 f"ends a conversation that fits the context; room refusals with nothing running: "
                 f"{room_idle[0] if room_idle is not None else 0}/{self.ROOM_IDLE_REFUSALS_MAX + 1} - the last "
                 "ends the request with the numbers, not a wait for ever)"), flush=True)
        self.no_room += 1
        try:
            beat = time.monotonic()
            short = more or not before      # (nothing ran when this wait began, or room is coming: item C's wait)
            idle_since = time.monotonic()
            while not cancel.is_set():
                if not self.alive():                    # (exit_code() waits for the end of a running one)
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                if rank != ranks.RANK_MIN and (    # (rank 0 waits for idle time: nobody waits behind it)
                        tries >= self.ROOM_ELDER_TRIES
                        or (since and time.monotonic() - since >= self.ROOM_ELDER_WAIT_S)):
                    self._room_elder_set(cancel)        # new requests wait behind it from here on
                retry = False
                with self.slot_cv:
                    ended = [live for b, live in before.items()
                             if not self.slot_busy[b] or self.slot_live[b] is not live]
                    if ended:
                        # wait-forever-refusal: a request ended - its memory is back, the wait makes progress,
                        #  the refusals in a row start over.  One that was itself refused gave nothing back: two
                        #  that both do not fit would start each other's count over for ever
                        if room_idle is not None and any((live or {}).get("_room") != "refused" for live in ended):
                            room_idle[:] = [0, 0.0]
                        return False                    # a slot is tried again
                    if short:
                        # paul-kv-giveway-164k-2 (RCA item C): nothing is running, but the engine's own give may
                        # still be completing - the request waits its course here (heartbeats out below), then the
                        # caller tries a slot again and the engine's give has completed.  It is never failed for
                        # memory: ContextTooLong and device faults are the only request-time refusals left.
                        if time.monotonic() - idle_since >= self.NO_ROOM_WAIT_S:
                            retry = True
                        else:
                            self.slot_cv.wait(timeout=0.2)
                    else:
                        self.slot_cv.wait(timeout=0.5)
                if retry:
                    yield None                          # a heartbeat on every retry: the wait never goes silent
                    return False
                if self._client().heartbeat_due(beat):
                    beat = time.monotonic()
                    yield None
            else:
                return False                            # cancelled: the caller's cancel check ends the request
        finally:
            self.no_room -= 1

    def _admission_wait(self, slot: int, cancel, live: dict):
        """SAGUARO_SLOT_ADMIT: an admission the engine queued (`BQ <slot> 1`), up to its start, yielding None heartbeats.
        Returns {"start": True, "figures": ...} at `BRA <slot> 1`, {"start": False, "why": ...} at `BRA <slot> 0 <why>`;
        `BRE <slot> <why>` (refused) raises ValueError.  A cancel sends BSTOP once (the engine drops a queued admission
        or stops its read at the next chunk, and answers BRA 0 - G10: a read that had read something keeps its part in
        its slot and says `kept=<n>` on that line, and the returned dict carries it as "kept").  It reads the
        placement's own queue (live["q"], the BPLACE booking's), never whatever the slot's queue is by now."""
        q = live.get("q") or self.slot_q[slot]
        beat = time.monotonic()
        stopped = False
        while True:
            if cancel.is_set() and not stopped:
                self._send(f"BSTOP {slot}")
                stopped = True
            try:
                line = q.get(timeout=0.5)
            except queue.Empty:
                if self._client().heartbeat_due(beat):
                    beat = time.monotonic()
                    yield None
                continue
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            f = line.split()
            if line.startswith("BRP "):                      # BRP <slot> <done> <total> <ms> <tok/s>
                if len(f) >= 4 and f[2].isdigit():
                    live["prompt_read"] = int(f[2])
                if self._client().heartbeat_due(beat):
                    beat = time.monotonic()
                    yield None
            elif line.startswith("BRA "):                    # BRA <slot> 1 prompt=N reused=R read_ms=M wait_ms=W
                bra = parse_bra_line(line)
                if bra is None and (len(f) < 3 or f[2] not in ("0", "1")):
                    # as before the parse_bra_line extraction: any flag other than "1" (including a short
                    # line) is a refusal, not a reason to keep waiting for a BRA that will not come
                    return {"start": False, "why": f[3] if len(f) > 3 else ""}
                if bra is None:
                    yield None
                    continue
                if not bra["start"]:
                    out = {"start": False, "why": bra["why"]}
                    if "kept" in bra:                          # G10: the stopped read kept its part in the slot
                        out["kept"] = bra["kept"]              #  - the driver books it, the next BGEN continues there
                    if bra.get("more"):                        # a memory refusal while memory is on its way back
                        out["more"] = True
                    if bra.get("lack"):
                        out["lack"] = bra["lack"]
                    return out
                return {"start": True,
                        "figures": {"generated": 0, "prompt_tokens": bra["prompt"],
                                    "prompt_ms": bra["read_ms"] + bra["wait_ms"],
                                    "decode_ms": 0.0, "finish": "length", "reused": bra["reused"],
                                    "prompt_read": max(0, bra["prompt"] - bra["reused"])}}
            elif line.startswith("RHB "):                    # U5 read heartbeat: the slot's read ~four times a
                kv = dict(x.partition("=")[::2] for x in f[1:] if "=" in x)   #  pump kept read_live's copy current)
                try:
                    live["prompt_read"] = int(kv.get("reused") or 0) + int(kv.get("done") or 0)
                except ValueError:
                    pass
                yield None
            elif line.startswith(PAUSE_LINES):          # P3's interim pause/wait lines (ARCH 1.2): a heartbeat
                yield None                               #  carrying the reason (the pump recorded it)
            elif line.startswith("BRE "):
                raise engine_refusal(" ".join(f[2:]) or "the engine refused the admission")

    # PLAN-p5-conv-identity item 5 (D-003): pick_slot and its helpers (_held_prefix, _held_of, _edited_prefix,
    # SLOT_PREFIX_MIN, EDIT_KEEPS, TURN_ID) are gone - the engine places each request at its BGEN intake
    # (conv_identity.hpp's decide(), generate.cpp's conv_place) and answers BPLACE; what a slot's held stream
    # serves is the engine's figure to report (BRA's reused=, RESUME, BDONE), not the driver's to book.

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "prompt_read": r.get("prompt_read") if r["state"] == "reading" else None,
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def slot_states(self) -> dict:
        """/metrics' aggregate: how many slots are idle, reading, decoding, held (claimed with no request running in
        them: a read that gave way waits there, or a BDONE is awaited) or parked (free, keeping a conversation)."""
        n = {"idle": 0, "reading": 0, "decoding": 0, "held": 0, "parked": 0}
        for b in range(self.batch):
            r = self.slot_live[b] if b < len(self.slot_live) else None
            if r is not None:
                n["decoding" if r.get("state") == "decoding" else "reading"] += 1
            elif b < len(self.slot_busy) and self.slot_busy[b]:
                n["held"] += 1
            elif b < len(self.slot_held) and self.slot_held[b]:
                n["parked"] += 1
            else:
                n["idle"] += 1
        return n

    def holds_conversation(self, conv_id) -> bool:
        """PLAN-context-panel-held: the engine still holds this conversation's K/V now.  A batch slot keeps it (its
        slot_held, read together with the conversation id booked when the request's prompt went in; every request
        is a slot's, PLAN-p3-delete-solo-session).  False once the engine gave the place back (BIDLE empties
        slot_held).  The Monitor's Context panel
        counts a held conversation's context in Used and fills its row's Cache column; a released one is the
        engine's not to claim."""
        if conv_id is None:
            return False
        for b in range(min(len(self.slot_conv), len(self.slot_held))):
            if self.slot_conv[b] == conv_id and self.slot_held[b]:
                return True
        return False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        self.drained = []        # tokens the engine sent after a STOP (its session holds them)
        # PLAN-p3-delete-solo-session (LIFE-I2, SCHED-1): every request is a BGEN into a batch slot - parallel_args
        # gives --batch 1 at least and the engine pins one slot under --serve; the main context's GEN is no request's
        if not getattr(self, "batch", 0):
            raise EngineDied("the engine runs no batch slot (INFO batch_slots=0); this request was not sent")
        yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)

    def _activity(self) -> tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes) the engine process has used so far, or None when they cannot be read."""
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s of silence
        compares: no CPU and no I/O in all that time -> the engine is ended (EngineSilent); work going on -> one warning."""
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "SAGUARO_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[saguaro] the engine has said nothing for {age:.0f} s but is still working; it is not ended (the "
                      "limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.", flush=True)
        else:
            state["next"] = float("inf")   # no reading (psutil missing): nothing to decide on

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to github.com/Niko1221/Strata/issues/481.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def session_file(self, action: str, path: str) -> dict:
        """Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (the caller holds the service FIFO).
        -> {"tokens", "bytes", "ms"}.  SessionRefused (kind, published) when the engine refused or failed the file and
        is still in step (`SERR <kind> <0|1> <reason>`).  Any line this exchange does not allow - an unknown or
        malformed one, a bare ERR, an answer with negative counts or a non-finite time - means the two sides lost
        step: the engine is ended (EngineDied) and the next request starts it again.  EngineDied also when it ended
        by itself (a restore transfer that failed after the device state changed ends it on purpose: FATAL), and
        EngineSilent (#481) when it printed nothing valid for engine_silence_s - a SESSION progress line (one per
        block of the file moved, at most 16 MiB) counts only when its numbers are.  `SWAIT <phase> <seconds>` announces
        a step that blocks in one call (a flush, the device transfer): until the next line the wait is that step's
        explicit allowance (at most SESSION_WAIT_MAX_S) when it is longer than engine_silence_s - no more, so a step
        that never ends is still ended."""
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        try:
            self.proc.stdin.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: STOP + QUIT first (the engine saves its conversations and frees its memory itself),
        waited for SAGUARO_SHUTDOWN_S (15 s, P125d) - and, once the engine says what its exit save holds (INFO
        exit_save_s=, issue #4), for that budget plus the time to free the memory it holds (release_budget_s of its
        RSS), however long that is.  When the wait runs out, SIGKILL, waited for at least ENGINE_KILL_WAIT_S and as
        long as freeing its memory takes, with a line every 10 s.  No terminate step: the engine ignores SIGTERM under
        --serve by design.  Raises EngineStuck (one plain line, the caller decides) when it still runs after that."""
        if self.proc is None:
            return
        t0 = time.monotonic()
        grace = min(float(ENGINE_QUIT_WAIT_S), shutdown_budget_s())
        pid = self.proc.pid
        try:
            if self.proc.poll() is None:
                try:
                    # STOP first: a request still running ends at its next step instead of being waited for (the
                    # engine reads stdin on its own thread; QUIT behind a long answer would sit in its queue)
                    print(f"[saguaro] stopping the engine: STOP + QUIT, {grace:.0f} s of grace "
                          f"(SAGUARO_SHUTDOWN_S; longer when it says it is saving)", flush=True)
                    self.proc.stdin.write("STOP\nQUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown
                    deadline, said = t0 + grace, None
                    while True:
                        note = self.__dict__.get("exit_save")
                        if grace > 0 and note and note["at"] >= t0 and said is not note:
                            said = note
                            release = release_budget_s(process_rss_bytes(pid))
                            deadline = max(deadline, note["at"] + note["s"] + release)
                            print(f"[saguaro] waiting up to {deadline - time.monotonic():.0f} s for the engine: its "
                                  f"save ({note['s']:.0f} s) and freeing its memory (~{release:.0f} s)", flush=True)
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise subprocess.TimeoutExpired("QUIT", grace)
                        try:
                            self.proc.wait(timeout=min(left, 1.0))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    print(f"[saguaro] the engine ended on QUIT after {time.monotonic() - t0:.1f} s", flush=True)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    # terminate would be a no-op (the engine SIG_IGNs SIGTERM in --serve, engine_args) - go straight
                    # to what works; the kernel then frees its memory, unpinning what was pinned (seconds a GiB)
                    rss = process_rss_bytes(pid)
                    kill_wait = max(float(ENGINE_KILL_WAIT_S), release_budget_s(rss))
                    print(f"[saguaro] QUIT did not end the engine after {time.monotonic() - t0:.1f} s: killing it, "
                          f"then up to {kill_wait:.0f} s while the system frees its {rss / 2**30:.1f} GiB", flush=True)
                    try:
                        self.proc.kill()
                    except OSError:
                        # Windows: TerminateProcess raises PermissionError (WinError 5) when a child is already
                        # stuck in ExitProcess (STATUS_PROCESS_IS_TERMINATING) or exited concurrently - wait for
                        # it either way (upstream basalt c9b7991e5)
                        pass
                    t_kill = time.monotonic()
                    while True:
                        try:
                            self.proc.wait(timeout=min(10.0, max(0.1, t_kill + kill_wait - time.monotonic())))
                            print(f"[saguaro] the engine was killed and reaped after {time.monotonic() - t0:.1f} s",
                                  flush=True)
                            break
                        except (subprocess.TimeoutExpired, OSError):
                            if time.monotonic() >= t_kill + kill_wait:
                                print(f"[saguaro] the engine still runs {time.monotonic() - t_kill:.0f} s after SIGKILL: "
                                      f"the system is still freeing its memory ({process_rss_bytes(pid) / 2**30:.1f} "
                                      "GiB left); it ends by itself", flush=True)
                                raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it "
                                                  "exits") from None
                            print(f"[saguaro] killed {time.monotonic() - t_kill:.0f} s ago; the system is freeing its "
                                  f"memory ({process_rss_bytes(pid) / 2**30:.1f} GiB left)", flush=True)
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                    self.pump.join(timeout=2)
                err = getattr(self, "err_pump", None)
                if err is not None and err.ident is not None:
                    err.join(timeout=2)                 # its last lines reach the log before the log goes
                # the engine is gone, but on Windows a pipe can outlive it (a helper child that inherited the
                # write end holds it) and a reader thread can still block on one: closing such a stream under
                # the thread hangs the close, so a live reader's streams are left to it (upstream basalt 720f7f35c)
                pump_alive = self.pump is not None and self.pump.is_alive()
                err_alive = err is not None and err.is_alive()
                try:
                    self.proc.stdin.close()             # buffered data may flush again after the engine has exited
                except OSError:
                    pass
                if not pump_alive:
                    self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL) and not pump_alive and not err_alive:
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0

IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)
def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")

def vision_log_tail(log=None, limit: int = 16384) -> str:
    """The last `limit` bytes of the encoder's stderr file (`log` is the file object it was started with; "" when there
    is none or it cannot be read)."""
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - limit))
                return f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    return ""

# What the CUDA / HIP runtimes print when the reader has no code for the card it runs on (a binary built without that
# architecture: #3669, the Windows cuda12 package's reader on a Pascal card).
_VISION_ARCH_SIGNS = ("device kernel image is invalid", "no kernel image is available", "im2col failed",
                      "unsupported gpu architecture", "invalid device function", "unknown gpu architecture")
def vision_start_error(line: str, log=None, code: int | None = None, waited: float | None = None) -> str:
    """The message when the image encoder answered something other than READY.  #1445: a card in the Exclusive_Process
    compute mode (or one another process holds) refuses the encoder's CUDA context with "busy or unavailable"; that
    cause is named instead of leaving the user the first line of a traceback.  `log` is the encoder's stderr file, whose
    tail is searched too (the CUDA error is printed there).  An encoder that dies before it prints anything (#3645, #3444,
    #3669, #3697) used to give a blank sentence: now the last lines of its stderr, its exit status (`code`) and, for a
    kernel-image error, the card/architecture hint come with it.  `waited`: it said nothing for that many seconds."""
    text = line.strip()
    tail = vision_log_tail(log)
    both = (text + chr(10) + tail).lower()
    if "busy or unavailable" in both:
        return ("the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) "
                "is/are busy or unavailable\"). This is usually the compute mode Exclusive_Process: only one process "
                "may use the card, and the engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode "
                "--format=csv; set it back with: sudo nvidia-smi -c DEFAULT (or run the encoder on another card). "
                "First line from the encoder: " + (text or "(none)"))
    lines = [x.strip() for x in tail.splitlines() if x.strip()]
    if any(sign in both for sign in _VISION_ARCH_SIGNS):
        evidence = next((x for x in reversed(lines) if any(sign in x.lower() for sign in _VISION_ARCH_SIGNS)), text)
        return ("the vision encoder did not start: it has no code for this graphics card (a kernel-image error: the "
                "picture reader in this engine package was built for other card generations than yours). Update the "
                "engine, or read pictures on the CPU (Models, Read pictures, Image encoder device: CPU; or run setup "
                "again with --vision cpu). From the encoder: " + evidence[:300])
    if text:
        msg = "the vision encoder did not start: " + text
    elif waited is not None:
        msg = f"the vision encoder did not start: it said nothing for {waited:g} s (it never reported READY)"
    else:
        msg = "the vision encoder did not start: it ended without saying anything"
    extra = []
    if code is not None:
        words = engine_exit_words(code)
        if words:
            extra.append(words)
    shown = [x for x in lines[-3:] if x != text]
    if shown:
        extra.append("last lines of its log: " + " | ".join(x[:200] for x in shown))
    if extra:
        msg += " (" + "; ".join(extra) + ")"
    return msg

class Vision:
    """The resident image encoder: `vision-qfn` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="saguaro-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="saguaro-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        args = self.reader_args(cfg)
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        # AMD: the GPU reader (vision-qfn-hip) has the CPU reader (vision-qfn, same program, no GPU runtime) to
        # fall back on when it does not start; _start switches to it by itself
        cpu = vision_reader.cpu_fallback(cfg)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.sources: dict[bytes, str] = {}             # an image as it came (its hash) -> its key in the cache
        # opt-in (the vision section's "elastic": true, with the engine lending its room): the encoder starts with the
        # first picture and stops after elastic_idle_s without one (VRAM back at once, VLEND/VRECLAIM); its weight
        # files stay hot in the OS file cache for elastic_keep_s after that, so the next restart loads from RAM -
        # the cheap-restart state costs no VRAM, so it may outlive the idle stop (0: off)
        self.max_tokens = self.token_limit(cfg)
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = int(cfg.get("elastic_mib") or 2048)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 30)
        self.elastic_keep_s = float(600 if cfg.get("elastic_keep_s") is None else cfg.get("elastic_keep_s"))
        self.weights = [p if os.path.isabs(p) else os.path.abspath(p) for p in (cfg.get("mmproj"), cfg.get("model")) if p]
        if not lazy and not self.elastic:
            self._start()

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old, hand-edited or migrated
    # config without vision.max_tokens left the reader unclamped, and #3690 saw one picture become 93,700 image tokens (I7).  A key that is
    # there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}

    @staticmethod
    def token_limit(cfg: dict) -> int:
        """The --max-tokens of a reader config: its max_tokens, else the default of its kind (GPU 1024, CPU 300)."""
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        g = cfg.get("gpu")
        return Vision.DEFAULT_MAX_TOKENS["gpu" if g is True or (isinstance(g, int) and not isinstance(g, bool))
                                         else "cpu"]

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        vgpu = cfg.get("gpu")
        if vgpu is True or (isinstance(vgpu, int) and not isinstance(vgpu, bool)):   # "gpu": <n>: still --gpu
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        limit = Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("no_pad_resize"):                    # Qwen4: pictures stretched to the smart_resize size, not padded
            args.append("--no-pad-resize")
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        if cfg.get("elastic") is True:                  # a cold picture waits on this start: warm up after the first one
            args.append("--warmup-lazy")
        return args

    def _ensure_dir(self):
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded; the next
        start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in it are gone."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()

    def _start(self):
        """Start the reader.  When a GPU reader that has a CPU reader to fall back on does not start (the GPU runtime does not
        load, the card is not in its build, the card is busy), the CPU reader is started instead, for good, with one log line
        and no question."""
        try:
            self._start_reader()
        except (RuntimeError, OSError) as e:
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            print(f"[saguaro] the GPU picture reader did not start ({why}); pictures are read on the CPU", flush=True)
            self.spawn, self.fallback = fallback, None
            self._start_reader()

    def _start_reader(self):
        args, log, env = self.spawn
        self._ensure_dir()
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        self.proc = popen("the image encoder", args, role="vision", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, env=env,
                          cwd=self.dir)
        try:
            line = self._readline(VISION_READY_S, "the vision encoder did not start")
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            if VISION_READY_S:
                raise RuntimeError(vision_start_error("", log, waited=VISION_READY_S)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None   # an encoder that died by itself has its status already
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if code is None:
                code = getattr(proc, "returncode", None)
            if "--warmup-lazy" in args and (code == 2 or "unknown argument" in line):
                # a picture reader from before --warmup-lazy exists (unknown argument, exit 2): start it without,
                # so an elastic encoder is never held hostage by the older binary
                print("[saguaro] the picture reader does not know --warmup-lazy; it warms up before READY again", flush=True)
                a2, l2, e2 = self.spawn
                self.spawn = ([a for a in a2 if a != "--warmup-lazy"], l2, e2)
                self._start_reader()
                return
            raise RuntimeError(vision_start_error(line, log, code))
        self.stopped = False

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    def keep_hot(self):
        """After the idle stop: hold the encoder's weight files in the OS file cache for elastic_keep_s, so the next
        start loads them from RAM.  A cheap stand-by inside the reader is not something vision-qfn can do - its
        protocol is READY / ENC / QUIT and mtmd's only release is mtmd_free (all or nothing) - so the cheap-restart
        state is the hot page cache itself, and it costs no VRAM."""
        if not self.elastic or self.elastic_keep_s <= 0:
            return
        keeper = getattr(self, "_hot", None)
        if keeper is not None and keeper.is_alive():
            return
        def hold():
            end = time.monotonic() + self.elastic_keep_s
            while time.monotonic() < end and not self.alive():
                for p in self.weights:
                    self._touch_weights(p)
                time.sleep(min(60.0, max(1.0, self.elastic_keep_s / 4.0)))
        self._hot = threading.Thread(target=hold, daemon=True)
        self._hot.start()

    @staticmethod
    def _touch_weights(path):
        """Ask the OS to keep one weight file's pages (no read when they are cached): fadvise where it exists, a
        plain re-open elsewhere (Windows caches what it has just read)."""
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            if hasattr(os, "posix_fadvise"):
                n = os.fstat(fd).st_size
                for at in range(0, n, 1 << 20):
                    os.posix_fadvise(fd, at, min(1 << 20, n - at), os.POSIX_FADV_WILLNEED)
        except OSError:
            pass
        os.close(fd)

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats vision-qfn's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow)."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            kind = data[8:12].decode("latin-1") if data[4:8] == b"ftyp" else data[:8].hex()   # HEIC: ftyp heic/mif1
            raise ValueError(f"the image could not be read ({e}; {len(data)} bytes, starts {kind!r})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def cached(self, raw: bytes) -> tuple[Path, int] | None:
        """The answer known() noted for an image as it came (before normalize and the scaling, 0.4 s for a full-HD
        screenshot), without the encoder running; else None."""
        with self.lock:
            key = self.sources.get(hashlib.sha256(raw).digest())
            hit = self.cache.pop(key, None)
            if hit is None or not hit[0].is_file():
                return None
            self.cache[key] = hit                                      # most recently used last
            return hit

    def known(self, raw: bytes, item: tuple[Path, int]):
        """`raw`, an image as it came, encodes to `item` (encode()'s answer)."""
        with self.lock:
            self.sources[hashlib.sha256(raw).digest()] = item[0].stem
            while len(self.sources) > 4096:
                self.sources.pop(next(iter(self.sources)))

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            self._ensure_dir()
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            if self.proc is None or self.proc.stdin is None:           # an elastic encoder not started yet, or one that was unloaded
                raise ValueError("the picture reader is not running")
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                   # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            self.warn_if_over_limit(self.cache[key][1])
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):                               # oldest first, but never one still in use
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has them (the reader's own
        stderr has the warm-up line).  A reader built before the limit was enforced inside it (vision-qfn refuses these now) still lets them by."""
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[saguaro] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'saguaro vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)

def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    roles, _ = gpu_roles.saved_roles(cfg)       # "gpu_roles" (Main / Helper / Off per card) wins unless "gpu" was edited by hand
    if roles is not None:
        legacy = _gpu_numbers(cfg.get("gpu"))
        return legacy if legacy else gpu_roles.engine_order(roles)     # Main LAST; Off cards left out; [] when every card is Off
    return _gpu_numbers(cfg.get("gpu"))

def _gpu_numbers(g) -> list[int]:
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]

def gpu_roles_active(cfg: dict) -> bool:
    """True when the run settings carry usable "gpu_roles": the card order is the person's (Main last), never re-sorted by speed."""
    return gpu_roles.saved_roles(cfg)[0] is not None

def gpu_all_off(cfg: dict) -> bool:
    """Every card is set to Off ("gpu_roles" with no card on, or "gpu_none": true)."""
    roles, _ = gpu_roles.saved_roles(cfg)
    return roles is not None and not any(r != "off" for r in roles.values())

def engine_binary(exe: str, cfg: dict | None = None) -> str:
    """The file that holds the engine's own option strings, for a feature check that reads it.  The Intel launcher
    (sycl/serve/strata-sycl.sh) is a shell script that runs its repo's SAGUARO_SYCL_BIN (default build-sycl-aot/strata)
    in a container, so the check reads that binary, not the script.  Any other `exe` is the engine itself."""
    p = Path(exe)
    if p.name == "strata-sycl.sh":
        rel = ((cfg or {}).get("env") or {}).get("SAGUARO_SYCL_BIN") or os.environ.get("SAGUARO_SYCL_BIN") \
            or "build-sycl-aot/strata"
        b = p.resolve().parents[2] / rel
        if b.is_file():
            return str(b)
    return exe

def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[saguaro] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    print("[saguaro] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]

def engine_silence_s(cfg: dict) -> float:
    """#481: the config's "engine_silence_s" - seconds an engine may print nothing during a request before the server
    ends it (default ENGINE_SILENCE_S; 0 = wait forever).  ValueError for anything but a number >= 0."""
    v = cfg.get("engine_silence_s")
    if v is None:
        return ENGINE_SILENCE_S
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0 (0 = no limit), not {v!r}')
    return float(v)

def layer_split_value(cfg: dict) -> str:
    """#644: the config's "layer_split" as the engine's --layer-split value: "auto" (the default), or the FIRST LAYER of
    each later GPU's share - one rising number per GPU after the first, e.g. "24,36,42" for 4 GPUs (layers 0-23 on the
    first card, 24-35, 36-41, 42 to the end) - as a string or a JSON list ([24, 36, 42]).  ValueError with the format
    and an example for anything else, such as per-card layer counts ("24,16,12,12")."""
    v = cfg.get("layer_split")
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
        return "auto"
    n = len(gpu_list(cfg))
    items = v if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, (str, int)) else None
    vals = []
    for x in items or []:
        try:
            if isinstance(x, bool) or isinstance(x, float):
                raise ValueError
            vals.append(int(str(x).strip()))
        except ValueError:
            vals = None
            break
    want = max(n - 1, 1)
    example = ",".join(str(round(48 * (i + 1) / (want + 1))) for i in range(want))
    hint = (f'"layer_split" is the first layer of each later GPU, one rising number per GPU after the first '
            f'({want} for {n} GPUs), not a count of layers per card - e.g. "{example}" (or [{example.replace(",", ", ")}])'
            f' for an even share of 48 layers, or "auto" (the default) to place them by each card\'s free VRAM')
    if not vals:
        raise ValueError(f"{hint}; got {v!r}")
    if n > 1 and len(vals) != n - 1:
        raise ValueError(f"{hint}; got {len(vals)} number(s) ({v!r}) for {n} GPUs")
    if vals[0] < 2 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"{hint}; got {v!r}, which does not rise from 2 or more")
    return ",".join(str(x) for x in vals)

def apply_ready_timeout(cfg: dict) -> None:
    """The config's "engine_ready_s": how long a start may take before READY (default ENGINE_READY_S, 900).  A model of 300+ GB read
    from a slow disk (DeepSeek-V4.1-Flash: setup writes 3600) needs more.  ValueError for anything but a number > 0."""
    global ENGINE_READY_S
    v = cfg.get("engine_ready_s")
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f'"engine_ready_s" must be a number of seconds above 0, not {v!r}')
    ENGINE_READY_S = float(v)

def layer_split_of(cfg: dict) -> bool:
    """Several GPUs in the config are a layer split, unless the args put the later card(s) to another use: with
    --peer-device the second card is an expert-cache tier, and the engine refuses that beside --layer-split (#665);
    with --split-gpus the runtime driver (a dense Qwen4) splits the layers itself and takes no --layer-split."""
    return len(gpu_list(cfg)) > 1 and "--peer-device" not in cfg["args"] and "--split-gpus" not in cfg["args"]

_CARD_CLASS: list = []
def drafting_card_class() -> str:
    """The class of this computer's graphics card for the drafter table (strata_control/drafting.py), looked up once."""
    if not _CARD_CLASS:
        archs: list[str] = []
        try:
            from strata_control import engine_component
            archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        except Exception:                                    # noqa: BLE001 - an unknown card is the "other" class, never an error
            pass
        _CARD_CLASS.append(drafting.card_class(archs))
    return _CARD_CLASS[0]

def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32"; see
    layer_split_value)."""
    args = list(cfg["args"])
    # "user_args" (strata_control/user_args.py): the options the person set by hand, over the generated ones at every start,
    # so a setup run or the app rewriting "args" cannot undo them (#3216 #3215 #3270)
    if cfg.get("user_args"):
        args = user_args.merge(args, cfg["user_args"])
    # "drafting": auto | mtp | dflash2 | off (strata_control/drafting.py; the Models screen and `strata launch --drafting` write it): which drafter
    # guesses ahead. A choice that cannot be applied starts the MTP and says why in the engine's /metrics ("drafting_note").
    if cfg.get("drafting") is not None or drafting.suggest(drafting_card_class()) != "mtp":
        shaped = {**cfg, "args": args}
        decision = drafting.apply(shaped, klass=drafting_card_class(), data_dir=drafting.data_dir_of(args))
        args = shaped["args"]
        drafting.remember_note(decision.note)
        if decision.note:
            print(f"[saguaro] drafting: {decision.note}", flush=True)
        elif decision.flags:
            print(f"[saguaro] drafting: DFlash2 ({' '.join(decision.flags[:2])})", flush=True)
    # "mtp": false (the Models settings, `strata launch --mtp off`, or by hand): no draft layer, whatever the args say.  A setup run
    # that writes --mtp back into the args cannot undo it, because this is applied at every start.
    if draft_layer.is_off(cfg):
        args, removed = draft_layer.strip(args)
        if removed:
            print(f'[saguaro] "mtp": false - starting without the draft layer ({" ".join(removed)} left out)', flush=True)
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited by
    # hand) advertised images and then refused every picture ("this engine was started without --vision").  The section
    # says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a GPU encoder
    # (only when the config has no reserve of its own).
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "added --vision"
        vgpu = cfg["vision"].get("gpu")
        if (vgpu is True or (isinstance(vgpu, int) and not isinstance(vgpu, bool))) \
                and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[saguaro] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if layer_split_of(cfg) and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    if "--session-dir-exit-s" not in args:              # issue #4: the config's exit save budget
        args += exit_save_timeout_arg(cfg)
    # opt-in: an auto split runs on the first card alone when it holds every profiled expert and the KV
    if layer_split_of(cfg) and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
        args.append("--split-skip-if-fits")
    # #533 (opt-in): "vram_elastic": true - the expert cache in segments, so POST /v1/vram can give VRAM back to other
    # programs and take it back; "vram_segment_mib" sets the segment size (the engine's default: 512)
    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    args += repeatable_args(cfg, args)
    args += parallel_args(cfg, args)
    args += pool_cores_args(cfg, args)
    args = learned_profile_args(cfg, args)
    args = machine_tuning_args(cfg, args)
    return repeatable_sanitize(cfg, args)

def machine_tuning_args(cfg: dict, args: list[str]) -> list[str]:
    """CFG-6 / D-024 (P11 item 4): this card set's machine tuning profile (var/tuning/<device-key>.toml, written by
    tools/calibrate_driver.py) at load - after the compiled tuning row, before the config's own args and env, each
    value said with the source that set it; a stale profile (tuning ABI / driver major, S-16) is ignored with one
    line.  ignore_machine_profile and --repeatable leave the args alone."""
    return machine_profile.tuning_args("qfn", cfg, args, repeatable=repeatable_on(cfg),
                                       say=lambda line: print(line, flush=True))

def repeatable_env_on(value) -> bool:
    """The engine's SAGUARO_REPEATABLE switch rule (saguaro_qfn/program/repeatable.hpp's repeatable_env): set and non-zero
    - a leading integer as C's atoi reads it, anything else 0 (off).  serve reads the switch the same way the engine
    does, so it knows the mode the engine will run and keeps the settings the engine refuses beside the mode out of
    the args (repeatable_sanitize)."""
    if value is None:
        return False
    m = re.match(r"\s*[+-]?\d+", str(value), re.ASCII)   # atoi stops at the first non-ASCII digit; \d alone would read Unicode digits the engine reads as off
    return m is not None and int(m.group()) != 0

def repeatable_on(cfg: dict) -> bool:
    """bl33's --repeatable TESTING mode is on - by the config's "repeatable": true, or by SAGUARO_REPEATABLE set and
    non-zero in this process's environment (the engine reads the same switch off its own environment, which
    child_env fills from os.environ plus the config's "env", so the config's value wins as it does for the engine).
    Both are the documented ways to turn the mode on; serve honours each the same way."""
    if cfg.get("repeatable") is True:
        return True
    env = cfg.get("env") or {}
    value = env.get("SAGUARO_REPEATABLE")
    if value is None:
        value = os.environ.get("SAGUARO_REPEATABLE")
    return repeatable_env_on(value)

def repeatable_args(cfg: dict, args: list[str]) -> list[str]:
    """bl33 (opt-in): the engine's --repeatable TESTING mode, on by the config's "repeatable": true OR
    SAGUARO_REPEATABLE=1 in the environment (int-134b: the env switch is the engine's own, read the same way).  The
    mode pins the knobs a greedy answer would otherwise depend on (static residency, no adaptive tier, no PCIe reads,
    a fixed prompt chunk, the one batch slot), so the same prompt gives the same tokens on every start.  Production is
    unchanged (off unless asked).  "parallel" is not passed on (the mode runs the one slot in turn); the settings
    the engine refuses beside the mode that a config carries anyway are kept out of the args repeatable_sanitize
    builds - each said, never silently dropped."""
    if "--repeatable" in args:
        return []
    if cfg.get("repeatable") is True:
        print('[saguaro] "repeatable": true - the engine runs the repeatable testing mode (the same prompt gives the '
              "same tokens on every start)", flush=True)
    elif repeatable_on(cfg):
        print("[saguaro] SAGUARO_REPEATABLE is set - the engine runs the repeatable testing mode (the same prompt "
              "gives the same tokens on every start)", flush=True)
    else:
        return []
    return ["--repeatable"]

REPEATABLE_PREFILL = "2048"   # the fixed --prefill a config's auto form becomes under the mode: the engine's own
                              # fallback chunk (generate.cpp's "nothing to lend" 2048), fixed and small enough for any card
def repeatable_sanitize(cfg: dict, args: list[str]) -> list[str]:
    """int-134b: under the mode the engine refuses an explicitly conflicting setting (exit 2, naming it), and the
    documented entry points must start on a config that carries those settings anyway - a setup run writes
    --prefill auto, "parallel" writes --batch, a hand config may carry --adapt-every.  So serve keeps them out of the
    args it hands the engine, saying each so (the mode never silently overrides): --batch / --slots above 1 and
    --adapt-every are left out (the mode pins batch 1 - the one slot every request answers in turn - and static
    residency, and the engine refuses --adapt-every beside --repeatable even at 0; --batch 1 itself is what the mode
    pins, so it stays), and an auto --prefill becomes a fixed --prefill 2048 (the auto chunk is sized
    from the lendable VRAM and varies run to run; 2048 is the engine's own fixed fallback).  The engine still refuses
    the settings this does not name (--adapt-async, --expert-profile-save, --pcie-frac, --prefill-pipe auto) by its
    own message - bl33's design, left as it is."""
    if not repeatable_on(cfg):
        return args
    out: list[str] = []
    dropped: list[str] = []
    i = 0
    prefill_fixed = False
    while i < len(args):
        a = args[i]
        if a in ("--batch", "--slots") and i + 1 < len(args) and _leading_int(args[i + 1]) > 1:
            dropped.append(f"{a} {args[i + 1]}")
            i += 2
            continue
        if a == "--adapt-every" and i + 1 < len(args):
            dropped.append(f"{a} {args[i + 1]}")
            i += 2
            continue
        if a == "--prefill" and i + 1 < len(args):
            v = args[i + 1]
            if v == "auto" or v.startswith("auto:"):
                out += ["--prefill", REPEATABLE_PREFILL]
                prefill_fixed = True
                i += 2
                continue
        out.append(a)
        i += 1
    if dropped:
        print("[saguaro] under the repeatable mode, left out of the engine args: " + ", ".join(dropped)
              + " (the mode pins batch 1 and static residency; the engine refuses them beside --repeatable)",
              flush=True)
    if prefill_fixed:
        print(f"[saguaro] under the repeatable mode, --prefill auto becomes --prefill {REPEATABLE_PREFILL} (the auto "
              "chunk is sized from the lendable VRAM and varies run to run; the mode needs a fixed chunk)", flush=True)
    return out

def _leading_int(value: str) -> int:
    """C's atoi: the leading integer of a string, 0 when there is none (the engine reads --batch / --slots this way)."""
    m = re.match(r"\s*[+-]?\d+", str(value))
    return int(m.group()) if m else 0

PARALLEL_MAX = 8      # the engine's batch window holds at most 8 rows (kVerifyMaxT); --batch-mtp waves more through it
def parallel_args(cfg: dict, args: list[str]) -> list[str]:
    """#465 (opt-in): "parallel": N in the config - up to N requests decode together in the engine's batch slots
    (--batch N); more wait their turn.  PLAN-solo-loop-removal step 3: with no --batch / --slots and "parallel" absent,
    false or 1, the args now carry --batch 1 - the one slot answers every request in turn, the same path every install
    runs (the main context's solo loop is gone).  A value the engine cannot use is said and passed on: the engine warns
    and adjusts (recommend, never force)."""
    if repeatable_on(cfg):      # bl33: the repeatable mode pins the one slot itself - "parallel" is not passed on
        n = cfg.get("parallel")
        if isinstance(n, int) and not isinstance(n, bool) and n > 1:
            src = '"repeatable": true' if cfg.get("repeatable") is True else "SAGUARO_REPEATABLE"
            print(f'[saguaro] "parallel": {n} - ignored under {src} (the engine pins its one slot, so the same prompt '
                  "gives the same tokens on every start)", flush=True)
        return []
    if "--batch" in args or "--slots" in args:
        return []
    n = cfg.get("parallel")
    if n is None or n is False:
        return ["--batch", "1"]
    if isinstance(n, bool) or not isinstance(n, int):
        print(f'[saguaro] "parallel" must be a whole number of requests (2..{PARALLEL_MAX}), not {n!r}: ignored',
              flush=True)
        return ["--batch", "1"]
    if n <= 1:
        return ["--batch", "1"]
    if n > PARALLEL_MAX and "--batch-mtp" not in args and os.environ.get("SAGUARO_BATCH_MTP", "0") in ("", "0"):
        print(f'[saguaro] "parallel": {n} - a batch window holds {PARALLEL_MAX} rows: on a layer split the engine runs '
              f"more in pipelined groups (it says how many it uses), on one GPU at most {PARALLEL_MAX}", flush=True)
    return ["--batch", str(n)]

_POOL_CORES_OK = re.compile(r"^[0-9]+(-[0-9]+(:[0-9]+)?)?(,[0-9]+(-[0-9]+(:[0-9]+)?)?)*$")
def pool_cores_args(cfg: dict, args: list[str]) -> list[str]:
    """Experimental, off by default: "pool_cores": "0,2,4,6" (or "2-14:2", or a list of numbers) in the config pins the CPU
    expert workers to exactly those logical processors (--pool-cores; docs/DETAILS.md, "Which logical processors the CPU
    workers use").  The engine warns about two entries on one core or the host's own and leaves out processors the process may
    not use; a text this cannot read is said here and ignored (recommend, never force).  An engine option already in the args wins."""
    value = cfg.get("pool_cores")
    if value is None or value is False or value == "" or value == []:
        return []
    if "--pool-cores" in args:
        return []
    if isinstance(value, list) and value and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        text = ",".join(str(v) for v in value)
    elif isinstance(value, str):
        text = value.replace(" ", "")
    else:
        text = ""
    if not _POOL_CORES_OK.match(text):
        print(f'[saguaro] "pool_cores" must be logical processor numbers like "0,2,4,6" or "2-14:2", not {value!r}: ignored '
              "(the CPU workers keep their default placement)", flush=True)
        return []
    return ["--pool-cores", text]

def profile_shape(path: str) -> tuple[int, int] | None:
    """An expert profile's (layers, experts per layer), from its header (tools/make_profile.py's format), or None
    when the file is missing, is not one or is shorter than the pairs its header promises."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack("<5I", head[4:])
    return (nl, ne) if size >= 24 + 4 * n else None

def learned_profile_args(cfg: dict, args: list[str]) -> list[str]:
    """#477 (opt-in): "expert_profile_save": "<path>" in the config has the engine (0.1.36+) save what its adaptive
    tier learned there - on QUIT and every "expert_profile_save_every" minutes (10 by default, 0 = at QUIT only) -
    and the next start begins from it instead of the config's --expert-profile, when it is a profile of the same
    model (its header's layers and experts match); otherwise from the config's own, as before.  A relative path is
    the engine's (the config's "cwd").  Without the key, the arguments are the config's, unchanged."""
    save = cfg.get("expert_profile_save")
    if not isinstance(save, str) or not save.strip() or "--expert-profile-save" in args:
        return args
    args = args + ["--expert-profile-save", save]
    every = cfg.get("expert_profile_save_every")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and every >= 0:
        args += ["--expert-profile-save-every", str(every)]
    if "--expert-profile" in args[:-1]:
        i = args.index("--expert-profile") + 1
        here = cfg.get("cwd") or "."
        learned = profile_shape(save if os.path.isabs(save) else os.path.join(here, save))
        base = profile_shape(args[i] if os.path.isabs(args[i]) else os.path.join(here, args[i]))
        if learned is not None and learned == base:
            args[i] = save
    return args

def hip_visible(cfg: dict) -> list[int]:
    """AMD: the devices the engine should see, as the HIP runtime numbers them (HIP_VISIBLE_DEVICES).

    On Linux setup's KFD order is HIP's order, so the config's "gpu" is it.  On Windows setup finds the cards in the
    display-adapter order, and an integrated Radeon that HIP also enumerates takes ordinal 0 and pushes the discrete
    card to 1 (#325): setup records the ordinal `strata-device --list-devices` gave the card as "hip_ordinal", which
    wins for a one-card config.  Without it (a config from before), the config's "gpu"."""
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        try:
            return [int(str(ordinal).strip())]
        except ValueError:
            pass
    return ordered_gpus(cfg)

def gpu_speed_scores(indices: list[int]) -> dict[int, float] | None:
    """Multiprocessors x max clock for each NVIDIA card, numbered as nvidia-smi numbers them (the CUDA driver API,
    which every driver ships: no toolkit needed); None when it cannot say for every one of them."""
    code = (
        "import ctypes,sys,os\n"
        "os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'\n"
        "lib=ctypes.CDLL('nvcuda.dll' if os.name=='nt' else 'libcuda.so.1')\n"
        "assert lib.cuInit(0)==0\n"
        "n=ctypes.c_int()\n"
        "assert lib.cuDeviceGetCount(ctypes.byref(n))==0\n"
        "for i in range(n.value):\n"
        "    d=ctypes.c_int()\n"
        "    assert lib.cuDeviceGet(ctypes.byref(d),i)==0\n"
        "    sm=ctypes.c_int(); mhz=ctypes.c_int()\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(sm),16,d)\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(mhz),13,d)\n"
        "    print(i,sm.value,mhz.value)\n")
    try:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, env=env)
        got = {}
        for line in r.stdout.splitlines():
            i, sm, khz = (int(x) for x in line.split())
            got[i] = float(sm) * float(khz)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return got if all(i in got and got[i] > 0 for i in indices) else None

def hip_speed_scores(indices: list[int], root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, float] | None:
    """AMD on Linux: SIMDs x max engine clock of each card, from the KFD topology (the order setup and the engine use
    for "gpu" there: the GPU nodes in node order).  None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted((int(n) for n in os.listdir(root) if n.isdigit()))
    except OSError:
        return None
    cards = []
    for n in nodes:
        try:
            props = dict(line.split() for line in open(os.path.join(root, str(n), "properties")) if len(line.split()) == 2)
            simd, clk = int(props.get("simd_count", 0)), int(props.get("max_engine_clk_fcompute", 0))
        except (OSError, ValueError):
            continue
        if simd > 0:
            cards.append(float(simd) * float(clk or 1))
    got = dict(enumerate(cards))
    return got if all(i in got for i in indices) else None

def engine_nice(env: dict | None = None, archs: dict[int, str] | None = None, platform: str | None = None) -> int:
    """Linux only: the nice value the engine starts with.  The engine's CPU pool spins at 100% on every physical core but one and its host
    thread on another; with the desktop drawn by a built-in Radeon (HIP_IGPU_ARCHS: Strix Halo and the other APUs) the compositor then
    competes with them for the CPU, which reads as a frozen screen.  +5 gives the desktop its share and costs nothing when nothing else
    runs.  SAGUARO_ENGINE_NICE=N sets it (0 = off, also for any PC without such a chip).  Not on Windows / macOS."""
    if not (platform or sys.platform).startswith("linux"):
        return 0
    asked = (env or os.environ).get("SAGUARO_ENGINE_NICE")
    if asked is not None and str(asked).strip() != "":
        try:
            return max(0, min(19, int(str(asked).strip())))
        except ValueError:
            return 0
    ar = archs if archs is not None else hip_gpu_archs()
    return 5 if ar and any(a in HIP_IGPU_ARCHS for a in ar.values()) else 0

def hip_gpu_archs(root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, str] | None:
    """AMD on Linux: {HIP ordinal: "gfx1151"} from the KFD topology (GPU nodes in node order, as hip_speed_scores and setup number them).
    None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted(int(n) for n in os.listdir(root) if n.isdigit())
    except OSError:
        return None
    out: dict[int, str] = {}
    for n in nodes:
        try:
            props = dict(line.split() for line in open(os.path.join(root, str(n), "properties")) if len(line.split()) == 2)
            ver, simd = int(props.get("gfx_target_version", 0)), int(props.get("simd_count", 0))
        except (OSError, ValueError):
            continue
        if simd > 0 and ver > 0:
            out[len(out)] = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    return out or None

def igpu_cards(indices: list[int], archs: dict[int, str] | None) -> set[int]:
    """The cards of `indices` that are integrated (their memory is the system RAM, and they usually draw the desktop)."""
    return {i for i in indices if archs and archs.get(i) in HIP_IGPU_ARCHS}

def gpu_vram_mib(indices: list[int], hip: bool = False) -> dict[int, int] | None:
    """Total VRAM of each card in MiB (NVML / amdgpu sysfs); None when any of them cannot be read."""
    try:
        from serve.telemetry import gpu_reader
    except ImportError:
        return None
    out = {}
    for i in indices:
        g = gpu_reader(i, amd=hip)
        if not g.ok():
            return None
        total = g.read().get("mem_total")
        if total is None:
            return None
        out[i] = int(total) >> 20
    return out

def ordered_gpus(cfg: dict, scores=None, vrams=None, archs=None) -> list[int]:
    """#1352: the cards of a layer split in the order the engine stages them.  With "layer_split": "auto" (the
    default) the faster card goes LAST - the last stage runs the head, the draft layer and the verify, and a prompt
    chunk waits on it (the reporter's 4070 Ti SUPER + 5060 Ti: a 6K prompt took 50 s one way round and 15 s the
    other); "faster" is multiprocessors x max clock.  Equal cards - scores within 5% - keep the config's order, and
    so does anything we cannot measure.  "gpu_order": "as_given" keeps the config's order whatever the cards.  A
    manual "layer_split" ("24") also keeps it: the user placed the layers.  #1576: the reorder is skipped when it
    would land the last stage on a card with less total VRAM than the one the config put there - that stage's head,
    draft and verify have a floor the smaller card cannot afford.  scores/vrams: {index: value} (tests); None asks
    the driver - injected scores without injected vrams means no VRAM check (a test seam is a test seam)."""
    gl = gpu_list(cfg)
    if len(gl) < 2 or cfg.get("gpu_order") == "as_given" or gpu_roles_active(cfg):
        return gl
    args = cfg.get("args") or []
    if "--peer-device" in args or "--layer-split" in args or layer_split_value(cfg) != "auto":
        return gl
    hip = cfg.get("backend") == "hip"
    if hip:
        # An integrated Radeon (Strix Halo beside an R9700) is never the LAST stage: that stage runs the head, the draft layer and the
        # check of the guesses, and the iGPU usually draws the desktop.  Its "VRAM" is the BIOS carve-out (up to 96 GB), which made the
        # #1576 memory guard below keep it last.  It goes first, the cards with memory of their own follow in speed order.
        # archs: {index: "gfx1151"} (tests); None asks the KFD topology, unless scores were injected (a test seam).
        ar = archs if archs is not None else (hip_gpu_archs() if scores is None else None)
        ig = igpu_cards(gl, ar)
        if ig and len(ig) < len(gl):
            sc0 = scores if scores is not None else hip_speed_scores(gl)
            rest = [i for i in gl if i not in ig]
            if sc0 and all(i in sc0 for i in rest):
                rest = sorted(rest, key=lambda i: sc0[i]) if max(sc0[i] for i in rest) >= 1.05 * min(sc0[i] for i in rest) else rest
            out = [i for i in gl if i in ig] + rest
            if out != gl:
                print(f"[saguaro] layer split: card order {','.join(map(str, out))} (GPU {','.join(str(i) for i in sorted(ig))} is built-in "
                      f"graphics: it takes the first layers, never the last stage; \"gpu_order\": \"as_given\" keeps {','.join(map(str, gl))})",
                      flush=True)
            return out
    sc = scores if scores is not None else (hip_speed_scores(gl) if hip else gpu_speed_scores(gl))
    if not sc or any(i not in sc for i in gl):
        return gl
    if max(sc[i] for i in gl) < 1.05 * min(sc[i] for i in gl):
        return gl     # #1760: cards within 5% of each other are the same card (two 5070 Ti read 1.2% apart on the clock): keep the order
    out = sorted(gl, key=lambda i: sc[i])
    if out != gl:
        vram = vrams if vrams is not None else (None if scores is not None else gpu_vram_mib(gl, hip))
        if vram is not None and all(i in vram for i in gl) and vram[out[-1]] < vram[gl[-1]]:
            print(f"[saguaro] layer split: keeping card order {','.join(map(str, gl))} - the faster card has "
                  f"less VRAM than the one the split ends on ({vram[out[-1]]} vs {vram[gl[-1]]} MiB, #1576)",
                  flush=True)
            return gl
        print(f"[saguaro] layer split: card order {','.join(map(str, out))} (the faster card last; "
              f'"gpu_order": "as_given" keeps {",".join(map(str, gl))}, #1352)', flush=True)
    return out

#: AMD chips that share the system memory (an iGPU): never preferred over a card that has memory of its own.
HIP_IGPU_ARCHS = ("gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c")
def parse_hip_devices(text: str) -> list[dict]:
    """`strata-device --list-devices`: [{"index", "name", "arch", "vram_gb", "integrated", "cannot_run"}], numbered as the HIP runtime numbers them."""
    found: list[dict] = []
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"device\s+(\d+):\s*(.*)$", s)
        if m:
            found.append({"index": int(m.group(1)), "name": m.group(2).strip(), "arch": "", "vram_gb": 0.0, "integrated": False, "cannot_run": None})
            continue
        if not found:
            continue
        a = re.match(r"arch\s+(gfx[0-9a-f]+)\s*,\s*([\d.]+)\s*GiB(.*)$", s)
        if a and not found[-1]["arch"]:
            found[-1]["arch"], found[-1]["vram_gb"] = a.group(1), float(a.group(2))
            found[-1]["integrated"] = "integrated" in a.group(3)      # a newer engine says so itself
        elif s.startswith("cannot run:"):
            found[-1]["cannot_run"] = s[len("cannot run:"):].strip()
    for d in found:
        d["integrated"] = d["integrated"] or d["arch"] in HIP_IGPU_ARCHS
    return found

def hip_no_card_message(devices: list[dict]) -> str:
    """The plain line when the engine has code for none of the computer's cards."""
    cards = ", ".join(f"{d['name'] or 'graphics card'} ({d['arch'] or 'unknown'}{', integrated' if d['integrated'] else ''})" for d in devices)
    built = next((m.group(1) for d in devices for m in [re.search(r"compiled for \(([^)]*)\)", d["cannot_run"] or "")] if m), "")
    text = f"[saguaro] none of this computer's graphics cards has code in this Strata engine{f' (it is built for {built})' if built else ''}. Cards found: {cards}."
    note = engine_component.no_package_note([d["arch"] for d in devices])
    return text + (f" {note}" if note else "")

def pick_hip_devices(devices: list[dict]) -> tuple[list[int] | None, str | None]:
    """Which card an "Automatic" start runs on: (HIP_VISIBLE_DEVICES to set, or None to leave the runtime's own order; a plain problem or
    None).  Cards this engine has no code for are skipped, and so are integrated chips while a card of its own can run (#3203: a mini PC's
    Radeon 760M is HIP's device 0 and the engine died on it; the RX 6800 XT behind it was never tried).  When device 0 is already the right
    kind nothing changes."""
    if not devices:
        return None, None
    runnable = [d for d in devices if not d["cannot_run"]]
    if not runnable:
        return None, hip_no_card_message(devices)
    pool = [d for d in runnable if not d["integrated"]] or runnable
    if devices[0] in pool:
        # (device 0 is right: still hide the chips this build has no code for - a 9800X3D's display Radeon (gfx1036) beside a
        # 9070 XT. Setup compiles for every chip it finds worth running on, so a chip with code stays visible - a laptop's or a
        # Strix Halo's integrated GPU may be the best device; its reported memory (a share of system RAM) cannot tell them apart.)
        keep = runnable
        if len(keep) == len(devices):
            return None, None
        return [d["index"] for d in keep], None
    best = max(pool, key=lambda d: (round(d["vram_gb"]), -d["index"]))
    return [best["index"]], None

def hip_auto_devices(cfg: dict, env: dict) -> list[int] | None:
    """HIP_VISIBLE_DEVICES for a start that names no card (see pick_hip_devices), asked of the engine package's own `strata-device`.
    None leaves everything as it was: a card the config or the environment names, no probe next to the engine, or a probe that fails.
    SystemExit with the plain line when no card of this computer can run."""
    if cfg.get("backend") != "hip" or gpu_list(cfg) or gpu_all_off(cfg) or str(cfg.get("hip_ordinal") if cfg.get("hip_ordinal") is not None else "").strip() \
            or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return None
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or engine_component.is_reference(exe):
        return None
    probe = Path(exe).with_name("strata-device.exe" if os.name == "nt" else "strata-device")
    if not probe.is_file():
        return None
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, text=True, timeout=60, cwd=str(probe.parent), env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    devices = parse_hip_devices(done.stdout)
    visible, problem = pick_hip_devices(devices)
    if problem:
        raise SystemExit(problem)
    if visible:
        # int-1311d N7: name EVERY visible card, not only the first's - the old line listed the indices but showed
        # just the first card's name/arch with ", ..." for the rest, so a second card chosen was never named.
        cards = ", ".join(
            f"GPU {i} ({(next(x for x in devices if x['index'] == i)['name'] or 'graphics card')}, "
            f"{next(x for x in devices if x['index'] == i)['arch'] or 'unknown'})"
            for i in visible)
        print(f"[saguaro] automatic GPU choice: {cards}; "
              f"the engine skips cards it has no code for and integrated chips while a card of its own can run", flush=True)
    return visible

DS41_SLOT_KEEP_DEFAULT = "1"      # the engine keeps a displaced conversation in RAM and in the slot folder (see below)
DS41_SLOT_GB_DEFAULT = "auto"     # the folder's cap: the disk decides (Ken 12-05: every engine's save cap is auto; a number caps)
def deepseek_slot_env(env: dict, cfg: dict) -> None:
    """DeepSeek-V4.1 only.  The engine sets a conversation aside when another request takes the model and takes it back
    at its checkpoints (agents and sub-agents that take turns do not read their prompts again).  SAGUARO_DS4_SLOT_KEEP
    switches it (the default above; a config's env or the shell wins); the folder is `ds4-slots` next to the run log, in
    Strata's data folder (SAGUARO_DS4_SLOT_DIR names another), and the engine caps it (SAGUARO_DS4_SLOT_GB, auto: the disk decides) and
    removes what is older than a week or not this model's.  On by default; SAGUARO_DS4_SLOT_KEEP=0 turns it off."""
    env.setdefault("SAGUARO_DS4_SLOT_KEEP", DS41_SLOT_KEEP_DEFAULT)
    env.setdefault("SAGUARO_DS4_SLOT_GB", DS41_SLOT_GB_DEFAULT)
    log = cfg.get("log")
    if "SAGUARO_DS4_SLOT_DIR" not in env and log:
        env["SAGUARO_DS4_SLOT_DIR"] = str(Path(log).parent / "ds4-slots")

def child_env(cfg: dict, *, offline: bool = False) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_all_off(cfg):                             # every card Off: the engine sees none (a CPU engine runs; the others say so at start)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
    elif hip_visible(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (hip_visible)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_visible(cfg))
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    if (cfg.get("arch") or "") == "deepseek41":      # (only this engine reads these; Qwen's environment is untouched)
        deepseek_slot_env(env, cfg)
    # Strict offline reaches children through the environment, because a tool subprocess or a model
    # loader is code this server does not own. Applied last so a profile's own `env` cannot remove
    # the policy by naming the same variable.
    if offline:
        try:
            from strata_control import offline as offline_policy
            env.update(offline_policy.OFFLINE_ENV)
        except ImportError:
            # The policy module is part of the application; without it, refuse rather than silently
            # running a child with network access under a flag that promised otherwise.
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
        auto = hip_auto_devices(cfg, env)
        if auto:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in auto)
    return env

def _dir_writable(p: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=p):
            return True
    except OSError:
        return False

def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    """#654: two things in an AMD user's environment that crash the HIP runtime before it prints a line.  (1) HIP_PATH,
    HIP_DEVICE_LIB_PATH or LLVM_PATH naming a folder that is gone (a ROCm build that was deleted): the bundled runtime
    follows them.  They are dropped, and only when the folder does not exist.  (2) A TEMP / TMP / TMPDIR the engine cannot
    create a file in: the runtime's comgr JIT builds its blit kernels through temporary files and the first call
    crashes in amdhip64 (0xC0000005).  A writable folder next to the engine's log takes its place.  Returns what it
    changed (said once, on stderr); a healthy environment is left exactly as it was."""
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"saguaro serve: AMD: {line}", file=sys.stderr, flush=True)
    return said

def vision_card_off_igpu(env: dict, archs: dict[int, str] | None = None) -> int | None:
    """AMD: the picture reader is a separate program that sees the engine's HIP_VISIBLE_DEVICES and runs on the FIRST visible card.  With a
    layer split that starts on a built-in Radeon (Strix Halo beside an R9700) that is the iGPU: the card that draws the desktop and whose
    memory is the RAM the experts live in.  Returns the HIP ordinal of the last visible card with memory of its own (the Main stage), or
    None when nothing needs changing (one card, no integrated chip among them, or the topology is unknown)."""
    vis = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip().isdigit()]
    if len(vis) < 2:
        return None
    idx = [int(x) for x in vis]
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(idx, ar)
    own = [i for i in idx if i not in ig and ar and i in ar]
    if not ig or not own:
        return None
    print(f"[saguaro] the picture reader runs on GPU {own[-1]}, not on the built-in graphics (GPU {','.join(str(i) for i in sorted(ig))}) "
          "that draws the desktop; \"vision\": {\"gpu\": N} chooses another card", flush=True)
    return own[-1]

def vision_env(cfg: dict, env: dict, archs: dict[int, str] | None = None) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section pins its own card -
    "gpu": <n> (numbered like nvidia-smi, the pin serve/server.py's vision_plan reads; QFN's own older name for
    the same thing is "cuda_device": N) - then the encoder runs on that card alone, so a spare GPU can hold it
    while the engine keeps all of its own cards' VRAM (#408, Efs-O).  Without it, nothing changes."""
    v = cfg.get("vision") or {}
    dev = v.get("gpu")
    if not (isinstance(dev, int) and not isinstance(dev, bool)):
        dev = v.get("cuda_device")
    if dev is None and cfg.get("backend") == "hip":
        dev = vision_card_off_igpu(env, archs)
    if dev is None:
        return env
    env = dict(env)
    if cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return env

# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}

