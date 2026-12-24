"""tools/saguaro_top/keys.py - the live keys (CLI3).

    q quit    c cycle the colour level    g cycle the graph mode
    p pause the refresh    ? the keys' help line

Any other key (including the pieces of an escape sequence) does nothing; Ctrl+C still
interrupts, because cbreak keeps ISIG on.

Raw input, stdlib only: termios + tty + select on POSIX, msvcrt on Windows.  When stdin is
not a terminal (a pipe, --plain, a test) nothing is touched and poll() never returns a key.

apply_key is the keypress itself - a pure function over the view's live state dict - so the
cycling is testable without a terminal.
"""
from __future__ import annotations

import os
import sys
import time

from .caps import COLOR_LEVELS, GRAPH_MODES


def apply_key(state: dict, ch: str) -> bool:
    """One keypress against {"color", "graph", "paused", "help"}: cycle or toggle the state;
    True means quit (q).  Unknown keys are ignored."""
    c = ch.lower()
    if c == "q":
        return True
    if c == "c":
        i = COLOR_LEVELS.index(state["color"])
        state["color"] = COLOR_LEVELS[(i + 1) % len(COLOR_LEVELS)]
    elif c == "g":
        i = GRAPH_MODES.index(state["graph"])
        state["graph"] = GRAPH_MODES[(i + 1) % len(GRAPH_MODES)]
    elif c == "p":
        state["paused"] = not state["paused"]
    elif c == "?":
        state["help"] = not state["help"]
    return False


class Keys:
    """Non-blocking key reads from a terminal stdin; a no-op on anything else."""

    def __init__(self, inp=None):
        self.inp = inp if inp is not None else sys.stdin
        self._fd: int | None = None
        self._saved = None          # the POSIX termios settings, to put back
        self._eof = False

    def start(self) -> None:
        try:
            fd = self.inp.fileno()
        except (AttributeError, OSError, ValueError):    # StringIO, a closed pipe
            return
        if not os.isatty(fd):
            return
        if os.name == "nt":
            self._fd = fd                                 # msvcrt needs no mode change
            return
        import termios
        import tty
        self._saved = termios.tcgetattr(fd)               # cbreak: keys come at once, echo
        tty.setcbreak(fd)                                 #  off; Ctrl+C (ISIG) still works
        self._fd = fd

    def stop(self) -> None:
        if self._saved is not None:
            import termios
            try:
                termios.tcsetattr(self._fd, termios.TCSAFLUSH, self._saved)
            except OSError:
                pass
            self._saved = None
        self._fd = None

    def poll(self, timeout: float = 0.0) -> str | None:
        """One keypress, waiting up to `timeout` seconds; None when none came."""
        if self._fd is None or self._eof:
            if timeout > 0:                               # no keyboard: just take the nap
                time.sleep(timeout)
            return None
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + timeout
            while True:
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.05)
        import select
        try:
            ready = select.select([self._fd], [], [], timeout)[0]
        except OSError:
            self._eof = True
            return None
        if not ready:
            return None
        try:
            raw = os.read(self._fd, 1)
        except OSError:
            self._eof = True
            return None
        if not raw:                                       # stdin reached EOF (a closed pipe)
            self._eof = True
            return None
        return raw.decode("utf-8", "replace")
