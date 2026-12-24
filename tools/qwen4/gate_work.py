"""tools/qwen4/gate_work.py - the gate steps' work folders: on disk, and removed when the run ends.

The release gate's served steps (long-ctx, long-answer, served smoke, vision smoke/pair, crosscheck, the prepared
session) each start a test server with a work folder holding its log and, where the config saves conversations,
its --session-dir.  /tmp is tmpfs (RAM) on the hosts, and a 1M long-ctx run's saved conversations are tens of GB
(12-18: 61 GB left in /tmp/longctx-* got mangonel's production engine OOM-killed); on the Mac the folders the
steps left behind filled $TMPDIR (~44 GB since 12-13: qwen4-long-*, qwen4-served-*, qwen4-vision-*,
qwen4-longctx-*), so every folder a run makes is removed when the run ends - the plan tools-tmp-cleanup:

  - default_work(root, prefix): the folder is <root>/var/gate-work/<prefix><time>-XXXX, under the install being
    gated (var/ is git-ignored), never /tmp;
  - run_main(main): every folder the run made (default_work's) is removed whole - the saved conversations and the
    small files (server.log, server.out, the copied config) with it - on every exit path: a return, a failure, an
    exception, Ctrl-C, SIGTERM / SIGHUP.  --keep-work keeps them for debugging and prints their paths then;
  - register(work): a folder the caller gave (--work) is the caller's own: its sessions/ are removed on every
    exit path like the run's own, the folder itself stays.
"""
from __future__ import annotations

import pathlib
import shutil
import signal
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORK: list[pathlib.Path] = []      # the caller's --work folders: their sessions/ go at the end, the folder stays
_OWNED: list[pathlib.Path] = []     # the run's own folders (default_work): they go whole at the end, unless kept
KEEP = False                        # --keep-work: the run's own folders survive the run (their paths print)


def register(work: pathlib.Path) -> pathlib.Path:
    """A folder the caller gave (--work), whose sessions/ run_main removes at the end (the folder stays - the
    caller owns it).  A folder default_work made is already registered as the run's own; registering it again
    changes nothing."""
    work = pathlib.Path(work)
    if work not in _WORK and work not in _OWNED:
        _WORK.append(work)
    return work


def default_work(root: pathlib.Path | None, prefix: str) -> pathlib.Path:
    """The run's own work folder: <root>/var/gate-work/<prefix><time>-XXXX, registered to go whole when the run
    ends (unless --keep-work kept it)."""
    base = pathlib.Path(root or ROOT) / "var" / "gate-work"
    base.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix=prefix + time.strftime("%Y%m%d-%H%M%S-"), dir=base))
    if work not in _OWNED:
        _OWNED.append(work)
    return work


def set_keep(keep: bool = True) -> None:
    """--keep-work: the run's own work folders survive run_main for debugging; their paths print then."""
    global KEEP
    KEEP = bool(keep)


def remove_sessions() -> None:
    for work in _WORK:
        shutil.rmtree(work / "sessions", ignore_errors=True)
    _WORK.clear()


def remove_owned() -> None:
    """The run's own folders: whole - the saved conversations and the logs with them - unless --keep-work kept
    them, and then they stay and their paths print."""
    for work in _OWNED:
        if KEEP:
            print(f"kept for debugging: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    _OWNED.clear()


def _raise(signum, _frame):
    raise SystemExit(128 + signum)


def run_main(main) -> int:
    """main() with the cleanup on every exit path (SIGTERM / SIGHUP become SystemExit, so the finally runs)."""
    old = {}
    for name in ("SIGTERM", "SIGHUP"):
        s = getattr(signal, name, None)
        if s is not None:
            try:
                old[s] = signal.signal(s, _raise)
            except (ValueError, OSError):
                pass
    try:
        return main()
    finally:
        try:
            remove_sessions()
        finally:
            try:
                remove_owned()
            finally:
                for s, h in old.items():
                    signal.signal(s, h)
