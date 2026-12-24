"""tools/card_hold.py - a real card hold (PLAN card-hold, Ken 12-21): while a test has the GPUs, the production start
path refuses to start, instead of loading into the test's cards.

A hold is one small JSON file, <token>.json in the platform's hold folder (HOLD_DIR_NAME, hold_dirs()) - one file
per hold, so two tests on disjoint cards (mangonel's 2+2) hold side by side and each ends only its own:

    {"who": "release-gate", "reason": "the 1.4.0-rc1 gate", "cards": "all" | [0, 1],
     "set_at": "2026-12-21T18:30:00-08:00", "until": "2026-12-21T20:45:00-08:00",
     "token": "...", "pid": 12345, "host": "mangonel"}

  * The production start (saguaro.sh --config ... -> saguaro.py's start, and serve/server.py's main and its
    reload after an idle unload) calls check_start(cards) BEFORE any GPU / CUDA / HIP / Metal work and before the
    engine binary starts: a live hold covering its cards -> the start ends at once with refusal_words() on stderr
    and EXIT_HELD.  Under llama-swap that is a load that fails within a second ("upstream command exited
    prematurely"), nothing touches VRAM.
  * A hold is live while now < until AND, when it names a pid, that process still runs: a test that crashed (even
    SIGKILL) gives the cards back at once, and an expiry caps every hold - a stuck test never strands production.
    An expired / dead-pid / unreadable hold is ignored, and the start says so in one line.
  * The holder's own starts pass: a process whose environment carries TOKEN_ENV = the hold's token (the test
    tools put it into their children's environment) is the test, not production.
  * cards: "all", or the GPU numbers (nvidia-smi's) the test uses; a start whose cards are not known (a config
    naming no "gpu") counts as using all of them.

The CLI is ./saguaro.sh --hold-cards / --release-cards / --hold-status (saguaro.py); the test tools take a hold
with ProcessHold (release on exit, Ctrl+C and SIGTERM included).  Plain files, no GPU, no network.
"""
from __future__ import annotations

import atexit
import contextlib
import datetime as dt
import json
import os
import re
import secrets
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path

HOLD_DIR_NAME = "cards.hold.d"
DIR_ENV = "SAGUARO_HOLD_DIR"       # one folder instead of the platform's (tests; an unusual box)
TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
TOKEN_ENV = "SAGUARO_HOLD_TOKEN"   # the holder's own processes: their starts pass the hold
EXIT_HELD = 75                     # EX_TEMPFAIL: "try again later" - a supervisor reports it as a failed start
MARGIN_S = 15 * 60                 # the tools' default expiry: their own timeout + this
DEFAULT_FOR_S = 2 * 3600           # the CLI's expiry when neither --until nor --for is given
MAX_HOLD_S = 24 * 3600             # no hold lasts longer (review L1): a typo'd --until never strands production


class HeldError(RuntimeError):
    """A hold could not be taken: another live hold has the cards (its words are the message)."""


# ------------------------------------------------------------------------------------------- where the file is
def hold_dirs(env=None) -> list[Path]:
    """Every folder a hold can be in, in the order a writer tries them.  SAGUARO_HOLD_DIR: that one only.  Linux:
    /run/saguaro/cards.hold.d (tmpfs, gone at reboot; /run/saguaro needs root once - the setup's tmpfiles.d line),
    then /tmp/saguaro/cards.hold.d where /run/saguaro cannot be made.  macOS: /tmp/saguaro/cards.hold.d (the shared
    /private/tmp, not the per-user $TMPDIR).  Windows: %ProgramData%\\Saguaro\\cards.hold.d (every account's)."""
    env = os.environ if env is None else env
    if env.get("SAGUARO_HOLD_DIR"):                               # (DIR_ENV)
        return [Path(env.get("SAGUARO_HOLD_DIR"))]
    if os.name == "nt":
        base = Path(env.get("ProgramData") or env.get("ALLUSERSPROFILE") or r"C:\ProgramData")
        return [base / "Saguaro" / HOLD_DIR_NAME]
    if sys.platform == "darwin":
        return [TMP_BASE / HOLD_DIR_NAME]
    # (review L2: /tmp only where /run/saguaro is not set up - one folder, never a squattable second one beside it)
    return [RUN_DIR / HOLD_DIR_NAME] if RUN_DIR.is_dir() else [TMP_BASE / HOLD_DIR_NAME]


RUN_DIR = Path("/run/saguaro")
TMP_BASE = Path("/tmp/saguaro")


def fallback_note(path) -> str | None:
    """Review R2: a hold in the /tmp folder binds only starts by its own account or root (the owner check: the
    folder is not root's) - said where it is taken and in --hold-status.  None for any other folder."""
    if os.name == "nt" or path is None:
        return None
    p = Path(path)
    if TMP_BASE != p and TMP_BASE not in p.parents:
        return None
    try:
        import getpass
        me = getpass.getuser()
    except Exception:
        me = "this account"
    return (f"this hold is in {p.parent if p.suffix else p}: it binds only starts by {me} or root" +
            ("; the setup's /run/saguaro step makes it bind every account" if sys.platform.startswith("linux")
             else ""))
TMPFILES_CONF = Path("/etc/tmpfiles.d/saguaro.conf")
TMPFILES_LINE = "d /run/saguaro 1777 root root -"
# (review R6: readers look in one folder only - a hold taken before the step is no longer seen after it)
FOLDER_MOVE_NOTE = ("once /run/saguaro exists, a hold still live in /tmp/saguaro/cards.hold.d stops counting: "
                    "take it again (./saguaro.sh --hold-cards) after this step")


def folder_setup_lines() -> list[str]:
    """Linux: the one root step that makes /run/saguaro (tmpfiles.d keeps it across reboots), as commands - empty
    when it is there (or not Linux).  The setup runs them as root, else prints them."""
    if os.name == "nt" or sys.platform != "linux" or RUN_DIR.is_dir():
        return []
    return [f"echo '{TMPFILES_LINE}' | sudo tee {TMPFILES_CONF}", f"sudo systemd-tmpfiles --create {TMPFILES_CONF}"]


def _trusted_owner(path: Path, st=None) -> bool:
    """POSIX: a hold counts when root or this user wrote it, or it sits in a root-made sticky folder (the setup's
    /run/saguaro: only the box's own accounts write there) - a hold another account planted in a /tmp folder does
    not stop production (review L2).  Root trusts every hold.  Windows: %ProgramData% (no check)."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        return True
    me = os.getuid()
    if me == 0:
        return True
    try:
        st = st or (path.stat() if path.exists() else path.parent.stat())
        if st.st_uid in (0, me):
            return True
        base = path.parent.parent.stat()                          # (/run/saguaro, above cards.hold.d)
        return base.st_uid == 0 and bool(base.st_mode & 0o1000)
    except OSError:
        return False


def hold_files(d: Path) -> list[Path]:
    """The hold files in one folder (<token>.json; a writer's temporary files are not ones)."""
    try:
        return sorted(p for p in Path(d).iterdir() if p.suffix == ".json" and not p.name.startswith("."))
    except OSError:
        return []


# ------------------------------------------------------------------------------------------- time words
def _now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def _iso(t: dt.datetime) -> str:
    return t.astimezone().isoformat(timespec="seconds")


def _parse_time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.astimezone()


def clock_words(t: dt.datetime) -> str:
    """"19:30 PST" - the local clock and its zone (a bare time is ambiguous across the hosts' zones)."""
    t = t.astimezone()
    return f"{t:%H:%M} {t.tzname() or ''}".strip()


def parse_for(s: str) -> float:
    """"2h", "90m", "45s", "1h30m", "3600" -> seconds; ValueError with the accepted forms."""
    text = str(s).strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m(?:in)?)?\s*(?:(\d+(?:\.\d+)?)s)?", text)
    if not text or not m or not any(m.groups()):
        raise ValueError(f"--for {s!r}: a length like 2h, 90m, 1h30m or 3600 (seconds)")
    h, mi, se = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + se


def parse_until(s: str, now: dt.datetime | None = None) -> dt.datetime:
    """"HH:MM" -> the next time the local clock shows it (today, else tomorrow); a full ISO time as written."""
    now = now or _now()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(s).strip())
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            raise ValueError(f"--until {s!r}: an HH:MM time of day (00:00 - 23:59)")
        t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        return t if t > now else t + dt.timedelta(days=1)
    t = _parse_time(s)
    if t is None:
        raise ValueError(f"--until {s!r}: HH:MM (local time) or an ISO time like 2026-12-21T19:30-08:00")
    return t


# ------------------------------------------------------------------------------------------- the cards
def parse_cards(s) -> str | list[int]:
    """"all" / None -> "all"; "0,1" or [0, 1] -> [0, 1]; ValueError on anything else."""
    if s is None or (isinstance(s, str) and s.strip().lower() in ("", "all")):
        return "all"
    items = s if isinstance(s, (list, tuple)) else str(s).split(",")
    try:
        out = sorted({int(str(x).strip()) for x in items if str(x).strip() != ""})
    except ValueError:
        raise ValueError(f"--cards {s!r}: GPU numbers as nvidia-smi shows them, e.g. 0,1 - or all") from None
    if not out or any(c < 0 for c in out):
        raise ValueError(f"--cards {s!r}: GPU numbers as nvidia-smi shows them, e.g. 0,1 - or all")
    return out


def cards_of_config(cfg: dict) -> list[int] | None:
    """The GPUs a run config starts on (its "gpu": 2, [0, 2] or "0,2"); None when it names none - such a start
    counts as using every card."""
    g = (cfg or {}).get("gpu")
    if g is None or g == "" or isinstance(g, bool):
        return None
    try:
        return parse_cards(g if isinstance(g, (list, tuple)) else str(g))
    except ValueError:
        return None


def covers(hold: dict, cards) -> bool:
    """Does the hold cover a start on `cards` (None: unknown = all)?"""
    held = hold.get("cards", "all")
    if held == "all" or cards is None or cards == "all":
        return True
    try:
        return bool(set(int(c) for c in held) & set(int(c) for c in cards))
    except (TypeError, ValueError):
        return True                       # (a hold whose card list cannot be read holds them all)


def covers_all(held, cards) -> bool:
    """Does a hold on `held` cover EVERY card in `cards` (not just one of them)?"""
    if held == "all":
        return True
    if cards in (None, "all"):
        return False
    return set(int(c) for c in cards) <= set(int(c) for c in held)


def cards_words(cards) -> str:
    return "all GPUs" if cards in (None, "all") else ("GPU " if len(cards) == 1 else "GPUs ") + ",".join(map(str, cards))


# ------------------------------------------------------------------------------------------- the process check
def pid_alive(pid) -> bool:
    """Does process `pid` still run on this machine?  (Windows: OpenProcess - os.kill(pid, 0) would END it there.)"""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32                              # type: ignore[attr-defined]
        h = k32.OpenProcess(0x1000, False, pid)                   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259                     # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                                               # (another user's process: it runs)
    except OSError:
        return False
    return True


def proc_start(pid) -> str | None:
    """Process `pid`'s start time as a stable word (review M2: the hold stores it, so a pid the system gave to
    another process after the holder died is not the holder): Linux /proc/<pid>/stat's starttime, Windows
    GetProcessTimes' creation time, macOS ps's lstart.  None when it cannot be told (the pid check alone then)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.windll.kernel32                          # type: ignore[attr-defined]
            h = k32.OpenProcess(0x1000, False, pid)
            if not h:
                return None
            try:
                t = [wintypes.FILETIME() for _ in range(4)]
                if not k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
                    return None
                return str((t[0].dwHighDateTime << 32) | t[0].dwLowDateTime)
            finally:
                k32.CloseHandle(h)
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists():
            return stat.read_text().rsplit(")", 1)[1].split()[19]
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            return " ".join(out.split()) or None
    except (OSError, IndexError, ValueError, AttributeError):
        return None
    return None


def _zombie(pid: int) -> bool:
    """A child that ended but was not reaped still answers os.kill(pid, 0): it is no holder (Linux)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in ("Z", "X")
    except (OSError, IndexError):
        return False


def holder_alive(hold: dict) -> bool:
    """Does the process the hold names still run, and is it the one that took it (its start time)?"""
    pid = hold.get("pid")
    if not pid_alive(pid) or _zombie(int(pid)):
        return False
    want = hold.get("pid_start")
    if want:
        now = proc_start(pid)
        if now is not None and str(now) != str(want):
            return False
    return True


# ------------------------------------------------------------------------------------------- reading
def read_one(path: Path, now: dt.datetime | None = None) -> tuple[dict | None, str | None]:
    """One hold file -> (the live hold, None) or (None, why it is not one: expired, its process gone, garbage) or
    (None, None) when there is no file."""
    now = now or _now()
    try:
        st = Path(path).stat()
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, None
    except OSError as e:
        return None, f"the card hold {path} cannot be read ({e.strerror or e}) - ignored"
    if not _trusted_owner(Path(path), st):
        return None, (f"the card hold {path} belongs to another account (uid {st.st_uid}), not you or root, in a "
                      "folder anyone can write - ignored; the setup's /run/saguaro makes every local account's "
                      "hold count")
    try:
        hold = json.loads(text)
        if not isinstance(hold, dict):
            raise ValueError("not an object")
    except ValueError:
        return None, f"the card hold {path} is not a hold (unreadable JSON) - ignored; remove it"
    until = _parse_time(hold.get("until"))
    if until is None:
        return None, f"the card hold {path} names no valid 'until' - ignored (every hold must end); remove it"
    who = hold.get("who") or "?"
    try:                                          # (the file's own time: a set_at written ahead does not stretch it)
        written = dt.datetime.fromtimestamp(Path(path).stat().st_mtime).astimezone()
    except OSError:
        written = now
    set_at = _parse_time(hold.get("set_at")) or written
    if until > min(set_at, written) + dt.timedelta(seconds=MAX_HOLD_S):
        return None, (f"the card hold by {who} would last past {MAX_HOLD_S // 3600} h (until {_iso(until)}) - "
                      "ignored; a hold that long is a mistake")
    if now >= until:
        return None, f"the card hold by {who} expired at {clock_words(until)} - ignored"
    pid = hold.get("pid")
    if pid not in (None, "") and str(hold.get("host") or socket.gethostname()) == socket.gethostname() \
            and not holder_alive(hold):
        return None, f"the card hold by {who} is over: its process {pid} has ended - ignored"
    hold["_path"] = str(path)
    return hold, None


def live_holds(env=None, now=None) -> tuple[list[dict], list[str]]:
    """Every live hold in hold_dirs() - all of them together: each test's own file - and the notes on the files
    that are not live ones."""
    holds, notes = [], []
    for d in hold_dirs(env):
        for p in hold_files(d):
            h, note = read_one(p, now)
            if h is not None:
                holds.append(h)
            if note:
                notes.append(note)
    return holds, notes


def refusal_words(hold: dict) -> str:
    """The one line a refused start prints: "cards held for testing by <who> until <HH:MM>: <reason>"."""
    until = _parse_time(hold.get("until"))
    return (f"cards held for testing by {hold.get('who') or '?'} until "
            f"{clock_words(until) if until else '?'}: {hold.get('reason') or '(no reason given)'} "
            f"({cards_words(hold.get('cards', 'all'))}; the hold: {hold.get('_path')}; "
            f"./saguaro.sh --hold-status shows it, --release-cards ends it)")


def check_start(cards, env=None, now=None) -> tuple[str | None, list[str]]:
    """The production start's question: (refusal line or None, notes).  A live hold covering `cards` refuses -
    unless this process's environment carries that hold's token (the test's own start).  Notes: the expired /
    ended / unreadable holds that were ignored (the start logs them)."""
    env = os.environ if env is None else env
    holds, notes = live_holds(env, now)
    mine = env.get("SAGUARO_HOLD_TOKEN") or ""                    # (TOKEN_ENV)
    for h in holds:
        if mine and h.get("token") == mine:
            continue
        if covers(h, cards):
            return refusal_words(h), notes
    return None, notes


# ------------------------------------------------------------------------------------------- writing
_WINDOWS = os.name == "nt"


def _replace(tmp, path, tries: int = 40) -> None:
    """os.replace, tried again for ~2 s on Windows while a reader has the old file open (a sharing violation is a
    PermissionError there - review L4)."""
    import time
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if not _WINDOWS or i == tries - 1:
                raise
            time.sleep(0.05)


def _write(path: Path, hold: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.", suffix=".part", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(hold, f, indent=1)
            f.write("\n")
        os.chmod(tmp, 0o644)
        _replace(tmp, path)              # (atomic: a reader sees the old hold or the new one, never half)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@contextlib.contextmanager
def _dir_lock(d: Path):
    """The folder's take lock (review M1): a take reads the live holds and writes its own under it, so two tools
    starting together cannot both see the cards free.  POSIX flock / Windows msvcrt.locking on <dir>/.lock."""
    if not d.is_dir():
        d.mkdir(parents=True, exist_ok=True)
        if d.parent == RUN_DIR:
            try:
                os.chmod(d, 0o1777)                               # (every local account adds its own hold here)
            except OSError:
                pass
    if not _trusted_owner(d / HOLD_DIR_NAME):             # (the folder as a file in it would be: same rule)
        raise OSError(f"the card hold folder {d} belongs to another account (uid {d.stat().st_uid}) in a folder "
                      "anyone can write - not used")
    fd = os.open(str(d / ".lock"), (os.O_RDWR if os.name == "nt" else os.O_RDONLY) | os.O_CREAT, 0o666)
    try:
        if os.name == "nt":
            import msvcrt
            import time
            for _ in range(600):                                    # (60 s: a take holds it for milliseconds)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise OSError(f"the card hold folder {d} stays locked")
            try:
                yield
            finally:
                os.lseek(fd, 0, 0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def default_who() -> str:
    user = os.environ.get("USER") or os.environ.get("USERNAME") or "someone"
    return f"{user}@{socket.gethostname()}"


def take(reason: str, *, who: str | None = None, cards="all", until: dt.datetime | None = None,
         for_s: float | None = None, token: str | None = None, pid: int | None = None, env=None,
         now: dt.datetime | None = None) -> dict:
    """Write a hold and return it (its "token" is what the holder's own starts carry in SAGUARO_HOLD_TOKEN).
    A live hold by another token on overlapping cards -> HeldError with its words; the same token -> the hold
    is renewed (a nested tool of the same run).  No folder of hold_dirs() writable -> OSError with the fix."""
    now = now or _now()
    if until is None:
        until = now + dt.timedelta(seconds=DEFAULT_FOR_S if for_s is None else max(1.0, float(for_s)))
    if until <= now:
        raise ValueError(f"the hold would end at {clock_words(until)}, which is not in the future")
    if until > now + dt.timedelta(seconds=MAX_HOLD_S):
        raise ValueError(f"a card hold lasts at most {MAX_HOLD_S // 3600} h (this one would end {_iso(until)}); "
                         "take a new one when it ends")
    cards = parse_cards(cards)
    token = token or secrets.token_hex(8)
    if not TOKEN_RE.fullmatch(token):
        raise ValueError(f"the hold token {token!r}: letters, digits, - and _ only (it names the hold's file)")
    hold = {"who": who or default_who(), "reason": str(reason or "").strip() or "(no reason given)",
            "cards": cards, "set_at": _iso(now), "until": _iso(until), "token": token,
            "pid": int(pid) if pid else None, "pid_start": proc_start(pid) if pid else None,
            "host": socket.gethostname()}
    errs = []
    for d in hold_dirs(env):
        p = Path(d) / f"{token}.json"
        try:
            with _dir_lock(Path(d)):
                for h in live_holds(env, now)[0]:        # (under the lock: the check and the write are one step)
                    if h.get("token") != token and covers(h, None if cards == "all" else cards):
                        raise HeldError(refusal_words(h))
                _write(p, hold)
        except OSError as e:
            errs.append(f"{d}: {e.strerror or e}")
            continue
        hold["_path"] = str(p)
        return hold
    raise OSError("no folder for the card hold can be written (" + "; ".join(errs) + ") - fix: "
                  "sudo install -d -m 1777 /run/saguaro (the setup's tmpfiles.d line keeps it), "
                  f"or set {DIR_ENV} to a folder every Saguaro start on this machine can read")


def release(token: str | None = None, env=None) -> list[dict]:
    """Remove the hold(s): with a token only the one carrying it (a tool never ends someone else's hold), without
    one every hold file (the CLI's --release-cards: a person's explicit act).  -> the holds removed, and those that
    could not be (another account's) with "_error" saying how."""
    gone = []
    for p in [f for d in hold_dirs(env) for f in hold_files(d)]:
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        try:
            h = json.loads(text)
            h = h if isinstance(h, dict) else {}
        except ValueError:
            h = {}
        if token is not None and h.get("token") != token:
            continue
        h["_path"] = str(p)
        try:
            p.unlink()
        except FileNotFoundError:
            continue
        except OSError as e:                  # (review R1: another account's hold in the shared folder)
            try:
                uid = p.stat().st_uid
            except OSError:
                uid = "?"
            h["_error"] = (f"{h.get('who') or '?'}'s hold belongs to uid {uid} ({e.strerror or e}): "
                           f"sudo rm {p}")
        gone.append(h)
    return gone


def status_lines(env=None, now=None) -> list[str]:
    """--hold-status: each live hold in words (with its token, for a hand-run test inside it), and the notes."""
    holds, notes = live_holds(env, now)
    if not holds:
        lines = ["no card hold: production starts normally (looked in " +
                 ", ".join(str(p) for p in hold_dirs(env)) + ")"]
    else:
        lines = []
        for h in holds:
            lines.append(refusal_words(h))
            lines.append(f"  set at {h.get('set_at')}" + (f" by process {h['pid']}" if h.get("pid") else "") +
                         f"; a test inside it runs with {TOKEN_ENV}={h.get('token')}")
            fb = fallback_note(h.get("_path"))
            if fb:
                lines.append(f"  warning: {fb}")
    return lines + [f"note: {n}" for n in notes]


# ------------------------------------------------------------------------------------------- a tool's own hold
class ProcessHold:
    """A test tool's hold for as long as this process runs: take() writes it with this pid (so a crash, even a
    SIGKILL, ends it at once) and an expiry of the tool's own timeout + 15 min (none known: DEFAULT_FOR_S + 15
    min), puts its token into os.environ (the tool's children - its test servers - pass the hold), and release()
    runs at exit, on Ctrl+C and on SIGTERM.  A hold the environment already names (a parent tool's: release_gate
    -> a card test) is used as it is and never released here.  Taking is idempotent per instance."""

    def __init__(self, who: str, reason: str, *, cards="all", timeout_s: float | None = None, env=None):
        self.who, self.reason, self.cards, self.timeout_s = who, reason, cards, timeout_s
        self.env = os.environ if env is None else env
        self.hold: dict | None = None
        self.inherited = False
        self._lock = threading.Lock()

    def take(self) -> dict:
        with self._lock:
            if self.hold is not None:
                return self.hold
            mine = self.env.get("SAGUARO_HOLD_TOKEN")             # (TOKEN_ENV: a parent run's hold)
            if mine:
                for h in live_holds(self.env)[0]:
                    if h.get("token") == mine:
                        self.hold, self.inherited = h, True     # (the parent run's hold covers this one)
                        return h
            span = min((self.timeout_s if self.timeout_s is not None else DEFAULT_FOR_S) + MARGIN_S,
                       MAX_HOLD_S - 60)                  # (the cap: a longer run renews nothing - 24 h is plenty)
            self.hold = take(self.reason, who=self.who, cards=self.cards, for_s=span, pid=os.getpid(),
                             env=self.env)
            self.env[TOKEN_ENV] = self.hold["token"]
            atexit.register(self.release)
            _install_signal_release()
            _ACTIVE.append(self)
            return self.hold

    def cover(self, cards) -> dict:
        """Take the hold, or widen this process's own hold to `cards` too (a second test server on other GPUs):
        the same token, the union of the cards, the same expiry rule."""
        h = self.take()
        cards = parse_cards(cards) if cards is not None else "all"
        with self._lock:
            if self.inherited or covers_all(h.get("cards", "all"), cards):
                return h
            union = "all" if cards == "all" else sorted(set(h["cards"]) | set(cards))
            span = min((self.timeout_s if self.timeout_s is not None else DEFAULT_FOR_S) + MARGIN_S,
                       MAX_HOLD_S - 60)                  # (the cap: a longer run renews nothing - 24 h is plenty)
            self.hold = take(self.reason, who=self.who, cards=union, for_s=span, pid=os.getpid(),
                             token=h["token"], env=self.env)
            return self.hold

    def release(self) -> None:
        with self._lock:
            if self.hold is None or self.inherited:
                return
            release(self.hold["token"], env=self.env)
            if self.env.get(TOKEN_ENV) == self.hold["token"]:
                self.env.pop(TOKEN_ENV, None)
            self.hold = None


_ACTIVE: list[ProcessHold] = []
_SIGNALS_SET = False


def _install_signal_release() -> None:
    """SIGTERM / SIGHUP end the process through SystemExit, so atexit releases the hold (Ctrl+C's
    KeyboardInterrupt does that already).  A handler the tool set itself is kept and called after the release."""
    global _SIGNALS_SET
    if _SIGNALS_SET or threading.current_thread() is not threading.main_thread():
        return
    _SIGNALS_SET = True
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            prev = signal.getsignal(sig)
        except (OSError, ValueError):
            continue
        if prev is signal.SIG_IGN:
            continue

        def on_signal(signum, frame, prev=prev):
            for h in list(_ACTIVE):
                h.release()
            if callable(prev):
                prev(signum, frame)
            raise SystemExit(128 + signum)
        try:
            signal.signal(sig, on_signal)
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------------------------------- who asked
def asker_words(headers, client: str | None) -> str:
    """The request a start serves first, in words: "model X from 10.0.0.5 (User-Agent ..., X-Title ...)" - the
    log's answer to "who made production start" (llama-swap passes the request through, with X-Forwarded-For)."""
    def h(name):
        try:
            v = headers.get(name) if headers is not None else None
        except Exception:
            v = None
        return " ".join(str(v).split())[:120] if v else ""
    fwd = h("X-Forwarded-For").split(",")[0].strip()
    who = fwd or client or "?"
    extra = [f"{n} {h(n)!r}" for n in ("User-Agent", "X-Title", "HTTP-Referer") if h(n)]
    return f"from {who}" + (f" via {client}" if fwd and client and fwd != client else "") + \
        (f" ({', '.join(extra)})" if extra else "")


# ------------------------------------------------------------------------------------------- the scripts' CLI
def main(argv=None) -> int:
    """python tools/card_hold.py take --reason R [--who W] [--cards 0,1] [--for 2h | --until HH:MM] [--pid N]
    (prints the token alone on stdout: a script exports it as SAGUARO_HOLD_TOKEN) | release [--token T] | status |
    check [--cards N | --config X] (exit 0 free, 75 held) | guard [--cards N | --config X] -- CMD... (exec CMD when
    free: a supervisor's non-Saguaro start, e.g. llama-swap's llama-server profiles).
    The shell card tests' helper (tools/card_tests/health.sh card_hold_take) - stdlib only, no Saguaro import;
    the user's CLI is ./saguaro.sh --hold-cards."""
    import argparse
    ap = argparse.ArgumentParser(prog="card_hold.py", description="the card hold (PLAN card-hold)")
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    t = sub.add_parser("take")
    t.add_argument("--reason", required=True)
    t.add_argument("--who")
    t.add_argument("--cards", default="all")
    g = t.add_mutually_exclusive_group()
    g.add_argument("--for", dest="for_", metavar="LENGTH")
    g.add_argument("--until")
    t.add_argument("--pid", type=int, help="the hold ends with this process (a script: $$)")
    t.add_argument("--token")
    r = sub.add_parser("release")
    r.add_argument("--token")
    sub.add_parser("status")
    for name in ("check", "guard"):
        c = sub.add_parser(name)
        c.add_argument("--cards", help="the GPUs this start uses (default: CUDA_VISIBLE_DEVICES's, else all)")
        c.add_argument("--config", help="a Saguaro run config: its \"gpu\" names the cards")
        if name == "guard":
            c.add_argument("cmd", nargs=argparse.REMAINDER, help="-- the command to run when no hold covers it")
    a = ap.parse_args(argv)
    if a.cmd_name in ("check", "guard"):
        return _check_or_guard(a)
    if a.cmd_name == "status":
        print("\n".join(status_lines()))
        return 0
    if a.cmd_name == "release":
        rc = 0
        for h in release(a.token):
            if h.get("_error"):
                print(f"card hold NOT ended: {h['_error']}", file=sys.stderr)
                rc = 1
            else:
                print(f"card hold ended: {h.get('who') or '?'} - {h['_path']}", file=sys.stderr)
        return rc
    try:
        h = take(a.reason, who=a.who, cards=a.cards, for_s=parse_for(a.for_) if a.for_ else None,
                 until=parse_until(a.until) if a.until else None, pid=a.pid, token=a.token)
    except (ValueError, HeldError, OSError) as e:
        print(f"could not hold the cards: {e}", file=sys.stderr)
        return 1
    print(f"cards held: {cards_words(h['cards'])} for {h['who']} until {clock_words(_parse_time(h['until']))} "
          f"({h['reason']}) - {h['_path']}", file=sys.stderr)
    if fallback_note(h["_path"]):
        print(f"warning: {fallback_note(h['_path'])}", file=sys.stderr)
    print(h["token"])
    return 0


def start_cards(cards_arg=None, config=None, env=None):
    """The cards a non-Saguaro start uses: --cards, a config's "gpu", CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES
    when they are plain numbers, else None (all)."""
    env = os.environ if env is None else env
    if cards_arg:
        c = parse_cards(cards_arg)
        return None if c == "all" else c
    if config:
        try:
            return cards_of_config(json.loads(Path(config).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        v = (env.get(name) or "").strip()
        if v and re.fullmatch(r"\d+(,\d+)*", v):
            return parse_cards(v)
    return None


def _check_or_guard(a) -> int:
    """check: exit 0 when no live hold covers the start's cards, else EXIT_HELD with the refusal on stderr (a
    shell line's `card_hold.py check --config X || exit 75` before a clock lock or a server).  guard: the same,
    then exec's the command after `--` (review H2.1: a llama-server or any other program a supervisor starts
    passes the same hold Saguaro's starts do)."""
    cmd = list(getattr(a, "cmd", None) or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if a.cmd_name == "guard" and not cmd:
        print("card_hold.py guard: the command to run goes after --", file=sys.stderr)
        return 2
    try:
        cards = start_cards(a.cards, a.config)
    except ValueError as e:
        print(f"card_hold.py: {e}", file=sys.stderr)
        return 2
    why, notes = check_start(cards)
    for n in notes:
        print(f"[card hold] {n}", file=sys.stderr)
    if why:
        print(f"does not start: {why}", file=sys.stderr, flush=True)
        return EXIT_HELD
    if a.cmd_name == "check":
        return 0
    sys.stdout.flush()
    if os.name == "nt":
        import subprocess
        return subprocess.call(cmd)
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        print(f"card_hold.py guard: {cmd[0]}: {e.strerror or e}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main())
