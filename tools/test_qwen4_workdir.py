"""tools/test_qwen4_workdir.py - the gate step tools' work folder (PLAN-gate-tool-fixes-1311 item 1,
tools/qwen4/workdir.py): the 12-17 aborted rc1 gates left 63 GB (mangonel tmpfs) and 25 GB (mortar tmpfs) of
session saves in /tmp/qwen4-*/ and /tmp/longctx-*/ - the step's temp dir is removed on exit, on SIGINT/SIGTERM
and on an exception, the run's logs copied to the gate's --out dir first and the session saves deleted with
the folder.  Pinned here: the cleanup (logs copied, folder removed, a --work folder kept, idempotent) and the
signal path (a real SIGTERM/SIGINT through a subprocess: the folder gone, the logs in --out, the exit code
128+signum).  No GPU and no ssh: the temp folders live under the worktree's scratch/.

    python -m unittest tools.test_qwen4_workdir -v
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qwen4")]
from workdir import WorkFolder  # noqa: E402

SCRATCH = ROOT / "scratch"


def under_scratch() -> Path:
    """A temp folder under the worktree's scratch/ (the run's own temp files stay inside the worktree)."""
    SCRATCH.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="workdir-test-", dir=str(SCRATCH)))


class Cleanup(unittest.TestCase):
    def test_the_own_folder_is_removed_and_the_logs_copied_to_out(self):
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / "qwen4-longctx-abc"
        (work / "sessions").mkdir(parents=True)
        (work / "sessions" / "conv-1.json").write_text("{}")
        (work / "server.log").write_text("engine lines")
        (work / "server.out").write_text("server lines")
        out = t / "gate-out"
        k = WorkFolder(work, own=True, out=out)
        k.cleanup()
        self.assertFalse(work.exists())                       # (the session saves went with it)
        self.assertEqual((out / work.name / "server.log").read_text(), "engine lines")
        self.assertEqual((out / work.name / "server.out").read_text(), "server lines")
        self.assertFalse((out / work.name / "sessions").exists())
        self.assertEqual(k.where(), str(out / work.name))
        self.assertFalse(k.kept())

    def test_a_named_work_folder_is_kept_and_its_logs_copied(self):
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / "my-work"
        work.mkdir()
        (work / "server.log").write_text("kept")
        out = t / "gate-out"
        k = WorkFolder(work, own=False, out=out)
        k.cleanup()
        self.assertTrue(work.exists())                        # (--work: never removed)
        self.assertEqual((out / work.name / "server.log").read_text(), "kept")
        self.assertEqual(k.where(), str(work))
        self.assertTrue(k.kept())

    def test_an_own_folder_without_out_is_kept_with_a_note(self):
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / "qwen4-served-x"
        work.mkdir()
        (work / "server.log").write_text("manual run")
        k = WorkFolder(work, own=True, out=None)
        k.cleanup()
        self.assertTrue(work.exists())                        # (a manual run keeps its logs)
        self.assertEqual((work / "server.log").read_text(), "manual run")
        self.assertEqual(k.where(), str(work))
        self.assertTrue(k.kept())

    def test_cleanup_is_idempotent(self):
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / "qwen4-vision-y"
        work.mkdir()
        (work / "server.out").write_text("once")
        out = t / "gate-out"
        k = WorkFolder(work, own=True, out=out)
        k.cleanup()
        k.cleanup()
        self.assertFalse(work.exists())
        self.assertEqual((out / work.name / "server.out").read_text(), "once")

    def test_a_missing_log_is_not_an_error(self):
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / "qwen4-long-z"
        work.mkdir()
        out = t / "gate-out"
        k = WorkFolder(work, own=True, out=out)
        k.cleanup()
        self.assertFalse(work.exists())
        self.assertTrue((out / work.name).is_dir())


CHILD = r'''
import pathlib, signal, sys, time
sys.path.insert(0, sys.argv[3])
from workdir import WorkFolder
work = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
(work / "sessions").mkdir(exist_ok=True)
(work / "sessions" / "conv.json").write_text("{}")
(work / "server.log").write_text("engine lines")
(work / "server.out").write_text("server lines")
WorkFolder(work, own=True, out=out).install()
print("READY", flush=True)
time.sleep(60)
'''


@unittest.skipIf(os.name == "nt",
                 "SIGTERM/SIGINT delivery and the 128+signum exit code are POSIX - on Windows "
                 "send_signal rejects SIGINT outright and SIGTERM does not yield 143")
class Signals(unittest.TestCase):
    """The interrupted gate leaves no session saves behind: SIGTERM/SIGINT run the same cleanup (logs copied
    to --out, the folder removed) and exit 128+signum.  A real signal through a real child process."""

    def _run(self, signum: int) -> tuple:
        t = under_scratch()
        self.addCleanup(lambda: __import__("shutil").rmtree(t, ignore_errors=True))
        work = t / ("qwen4-sig-%d" % signum)
        out = t / "gate-out"
        p = subprocess.Popen([sys.executable, "-c", CHILD, str(work), str(out),
                              str(ROOT / "tools" / "qwen4")],
                             stdout=subprocess.PIPE, text=True)
        try:
            line = p.stdout.readline()
            self.assertEqual(line.split()[0], "READY")
            p.send_signal(signum)
            rc = p.wait(timeout=30)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=30)
            if p.stdout is not None:
                p.stdout.close()
        return rc, work, out

    def test_sigterm_cleans_up_and_exits_143(self):
        rc, work, out = self._run(signal.SIGTERM)
        self.assertEqual(rc, 143)
        self.assertFalse(work.exists())
        self.assertEqual((out / work.name / "server.log").read_text(), "engine lines")
        self.assertFalse((out / work.name / "sessions").exists())

    def test_sigint_cleans_up_and_exits_130(self):
        rc, work, out = self._run(signal.SIGINT)
        self.assertEqual(rc, 130)
        self.assertFalse(work.exists())
        self.assertEqual((out / work.name / "server.out").read_text(), "server lines")


if __name__ == "__main__":
    unittest.main()