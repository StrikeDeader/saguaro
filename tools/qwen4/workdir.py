#!/usr/bin/env python3
"""tools/qwen4/workdir.py - the gate step tools' work folder (PLAN-gate-tool-fixes-1311 item 1): the 12-17
aborted rc1 gates left 63 GB (mangonel tmpfs) and 25 GB (mortar tmpfs) of session saves in /tmp/qwen4-*/ and
/tmp/longctx-*/, and the next gate's session folder cap then fell to ~0 - restart-saves and long-ctx failed.
The step's temp dir is removed on exit, on SIGINT/SIGTERM and on an exception: the run's logs are copied to
the gate's --out dir first, the session saves are deleted with the folder.  A --work folder the caller named
is never removed (its logs are still copied to --out when --out is given); a tool's own temp folder without
--out is kept with a NOTE (a manual run keeps its logs - the gate's steps always carry --out).

Stdlib only; no GPU is touched.  Used by served_smoke.py, vision_smoke.py, long_answer_check.py and
long_ctx_check.py; pinned by tools/test_qwen4_workdir.py (temp dirs + signal cleanup).
"""
from __future__ import annotations

import pathlib
import shutil
import signal
import sys

LOGS = ("server.log", "server.out")   # the run's logs: the engine's (the config's log) and the server's own output


class WorkFolder:
    """The step's work folder.  `own` says the tool made it (a tempfile.mkdtemp under /tmp - removed on
    cleanup); a folder --work named is kept.  cleanup(): copy the LOGS that exist into out/<folder name>/
    (when out is given), then remove the folder when own and out is given (without out the folder is kept -
    a manual run keeps its logs).  Idempotent (the signal handler and the finally may both run it).
    install() routes SIGINT/SIGTERM through cleanup() and exits 128+signum, so an interrupted gate leaves no
    session saves behind."""

    def __init__(self, work, own: bool, out=None):
        self.work = pathlib.Path(work)
        self.own = own
        self.out = pathlib.Path(out) if out else None
        self._done = False

    def install(self) -> "WorkFolder":
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._signal)
            except (ValueError, OSError):
                pass   # (not the main thread: the finally's cleanup still runs)
        return self

    def _signal(self, signum, _frame):
        self.cleanup()
        sys.exit(128 + signum)

    def cleanup(self):
        if self._done:
            return
        self._done = True
        if self.out is not None:
            try:
                dst = self.out / self.work.name
                dst.mkdir(parents=True, exist_ok=True)
                for name in LOGS:
                    src = self.work / name
                    if src.is_file():
                        shutil.copyfile(src, dst / name)
            except OSError:
                pass
        if self.own and self.out is not None:
            shutil.rmtree(self.work, ignore_errors=True)

    def kept(self) -> bool:
        """Whether the work folder survives cleanup (a --work folder, or one without --out)."""
        return not (self.own and self.out is not None)

    def where(self) -> str:
        """Where the logs live after cleanup: the out copy's folder when they were copied, the work folder
        otherwise."""
        if self.out is not None and self.own:
            return str(self.out / self.work.name)
        return str(self.work)