"""tools/saguaro_top/screen.py - the screen driver (CLI1 step 4).

Alternate screen, cursor hidden, full redraw from the cursor home so nothing flickers, resize
picked up from SIGWINCH + get_terminal_size, clean restore on exit (atexit, Ctrl+C, SIGTERM).

--vt100 mode speaks only what a real VT100 understands: ESC [ 2J, ESC [ H, ESC [ K, ESC [ J are
its own erase/home codes; there is no alternate screen and no hide-cursor code, so the driver
stays on the main screen and leaves the cursor alone.
"""
from __future__ import annotations

import atexit
import shutil
import signal
import sys


class Screen:
    def __init__(self, out=None, vt100: bool = False):
        self.out = out if out is not None else sys.stdout
        self.vt100 = vt100
        self.active = False
        self._resized = True
        self._old_winch = None
        self._old_term = None

    # ---- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        if self.active:
            return
        if not self.vt100:
            self._write("\x1b[?1049h")          # alternate screen (xterm's, kept on exit)
            self._write("\x1b[?25l")            # cursor off; the VT100 has no such code, skipped
        self._write("\x1b[2J\x1b[H")            # clear and home: codes the VT100 does have
        self.active = True
        atexit.register(self.stop)
        if hasattr(signal, "SIGWINCH"):
            self._old_winch = signal.signal(signal.SIGWINCH, self._on_winch)
        self._old_term = signal.signal(signal.SIGTERM, self._on_term)

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        if not self.vt100:
            self._write("\x1b[?25h\x1b[?1049l")  # cursor back, leave the alternate screen
        self._write("\x1b[m" if self.vt100 else "\x1b[0m")   # attributes off, back to the owner
        self._flush()
        if self._old_winch is not None and hasattr(signal, "SIGWINCH"):
            signal.signal(signal.SIGWINCH, self._old_winch)
        if self._old_term is not None:
            signal.signal(signal.SIGTERM, self._old_term)

    def _on_winch(self, signum, frame) -> None:      # stays signal-safe: only sets a flag
        self._resized = True

    def _on_term(self, signum, frame) -> None:
        raise KeyboardInterrupt                       # the run loop exits, stop() restores

    # ---- drawing ----------------------------------------------------------------

    def size(self) -> tuple[int, int]:
        w, h = shutil.get_terminal_size((80, 24))
        return (max(w, 1), max(h, 1))

    def take_resize(self) -> bool:
        resized, self._resized = self._resized, False
        return resized

    def draw(self, lines: list[str]) -> None:
        """One full redraw, no flicker: home (full clear after a resize), write every line
        erasing to end of line, then erase whatever is left below."""
        buf = "\x1b[2J\x1b[H" if self.take_resize() else "\x1b[H"
        for ln in lines:
            buf += ln + "\x1b[K\r\n"
        buf += "\x1b[J"
        self._write(buf)
        self._flush()

    def _write(self, s: str) -> None:
        try:
            self.out.write(s)
        except (BrokenPipeError, ValueError):
            pass

    def _flush(self) -> None:
        try:
            self.out.flush()
        except (BrokenPipeError, ValueError):
            pass
