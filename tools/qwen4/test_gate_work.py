"""tools/qwen4/test_gate_work.py - the gate steps' work folders are on disk, not /tmp, and are removed whole when
the run ends (12-18: 61 GB of long-ctx sessions left in tmpfs /tmp got the production engine OOM-killed; on the
Mac the folders the steps left behind filled $TMPDIR, ~44 GB since 12-13 - the plan tools-tmp-cleanup).

A fake "server" (the --python the checker spawns serve/server.py with) writes a saved conversation into the
config's --session-dir and then fails the load, or hangs until the checker is sent SIGTERM.  CPU only.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import gate_work as GW  # noqa: E402

FAKE_SERVER = r'''import json, sys, time, pathlib
args = sys.argv[1:]
cfg = json.loads(pathlib.Path(args[args.index("--config") + 1]).read_text())
a = cfg["args"]
d = pathlib.Path(a[a.index("--session-dir") + 1])
d.mkdir(parents=True, exist_ok=True)
(d / "conv-1.bin").write_bytes(b"x" * 4096)          # (a saved conversation: what piled up in /tmp)
print(f"SESSIONS {d}", flush=True)
if "{mode}" == "hang":
    time.sleep(600)
time.sleep(3)                                         # (the fail mode's window: the session file is observable)
sys.exit(1)                                          # (the load fails: the server exits before /health answers)
'''


def config(d: pathlib.Path) -> pathlib.Path:
    p = d / "saguaro-qfn.json"
    p.write_text(json.dumps({"exe": "build/qfn/saguaro-qfn", "port": 8080, "installer": {"family": "qwen"},
                             "args": ["--max-context", "262144", "--session-dir", "/opt/llm/saguaro/sessions"]}))
    return p


def fake_python(base: pathlib.Path, mode: str) -> pathlib.Path:
    py = base / f"fake-python-{mode}"
    script = base / f"fake-server-{mode}.py"
    script.write_text(FAKE_SERVER.replace("{mode}", mode))
    py.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    os.chmod(py, 0o755)
    return py


def works_of(root: pathlib.Path) -> list:
    return list((root / "var" / "gate-work").glob("longctx-*"))


@unittest.skipIf(os.name == "nt", "the fake server is a POSIX script")
class TheLongCtxWorkFolder(unittest.TestCase):
    def setUp(self):
        base = ROOT / "scratch" if (ROOT / "scratch").is_dir() else None
        self.d = pathlib.Path(tempfile.mkdtemp(prefix="gate-work-test-", dir=base))
        self.root = self.d / "install"                   # (the install being gated: --root)
        (self.root / "serve").mkdir(parents=True)
        (self.root / "serve" / "server.py").write_text("")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)

    def cmd(self, mode: str) -> list:
        return [sys.executable, str(HERE / "long_ctx_check.py"), "--config", str(config(self.d)), "--root",
                str(self.root), "--python", str(fake_python(self.d, mode)), "--port", "18999", "--load-timeout", "60"]

    def test_a_failed_run_works_on_disk_and_goes_whole_at_the_end(self):
        p = subprocess.Popen(self.cmd("fail"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(ROOT),
                             start_new_session=True, text=True)
        seen = None
        try:
            t0 = time.time()
            while time.time() - t0 < 60:
                if p.poll() is not None:
                    break
                works = works_of(self.root)
                if works and (works[0] / "sessions" / "conv-1.bin").is_file():
                    seen = works[0]
                    break
                time.sleep(0.2)
            out = p.communicate(timeout=60)[0]
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            subprocess.run(["pkill", "-9", "-g", str(p.pid)], capture_output=True)   # (the fake server's group)
        self.assertNotEqual(p.returncode, 0, out[-800:])
        self.assertIsNotNone(seen, "the fake server never wrote its session")
        self.assertFalse(str(seen.resolve()).startswith("/tmp/"), seen)          # (on disk, under the install)
        self.assertTrue(seen.name.startswith("longctx-"), seen)
        self.assertFalse(seen.exists(), "the run's work folder must not outlive the run")
        self.assertEqual(works_of(self.root), [], "no entry of the run is left in the install's gate-work base")

    def test_sigterm_mid_run_removes_the_work_folder_too(self):
        p = subprocess.Popen(self.cmd("hang"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(ROOT),
                             start_new_session=True)
        try:
            t0 = time.time()
            work = None
            while time.time() - t0 < 60:
                works = works_of(self.root)
                if works and (works[0] / "sessions" / "conv-1.bin").is_file():
                    work = works[0]
                    break
                time.sleep(0.2)
            self.assertIsNotNone(work, "the fake server never wrote its session")
            p.send_signal(signal.SIGTERM)                # (the gate's own kill, or a Ctrl-C's cousin)
            p.wait(timeout=60)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            subprocess.run(["pkill", "-9", "-g", str(p.pid)], capture_output=True)   # (the fake server's group)
        self.assertFalse(work.exists(), "the run's work folder must not outlive the run")


class TheHelper(unittest.TestCase):
    def setUp(self):
        GW._WORK.clear()
        GW._OWNED.clear()
        GW.set_keep(False)
        self.addCleanup(GW._WORK.clear)
        self.addCleanup(GW._OWNED.clear)
        self.addCleanup(GW.set_keep, False)

    def test_default_work_is_under_the_root_and_run_main_removes_the_folder(self):
        base = ROOT / "scratch" if (ROOT / "scratch").is_dir() else None
        with tempfile.TemporaryDirectory(dir=base) as d:
            work = GW.default_work(pathlib.Path(d), "x-")
            self.assertEqual(work.parent, pathlib.Path(d) / "var" / "gate-work")
            (work / "sessions").mkdir()
            (work / "server.log").write_text("log")

            def boom():
                raise RuntimeError("the step failed")
            with self.assertRaises(RuntimeError):
                GW.run_main(boom)
            self.assertFalse(work.exists(), "the run's own folder goes whole - the logs with it")

    def test_keep_work_keeps_the_run_s_own_folder_and_prints_its_path(self):
        base = ROOT / "scratch" if (ROOT / "scratch").is_dir() else None
        with tempfile.TemporaryDirectory(dir=base) as d:
            work = GW.default_work(pathlib.Path(d), "x-")
            (work / "server.log").write_text("log")
            GW.set_keep(True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = GW.run_main(lambda: 0)
            self.assertEqual(rc, 0)
            self.assertTrue(work.is_dir(), "--keep-work keeps the run's own folder")
            self.assertTrue((work / "server.log").is_file())
            self.assertIn(str(work), buf.getvalue(), "the kept folder's path prints")

    def test_a_caller_given_work_folder_stays_and_loses_its_sessions(self):
        base = ROOT / "scratch" if (ROOT / "scratch").is_dir() else None
        with tempfile.TemporaryDirectory(dir=base) as d:
            work = pathlib.Path(d) / "caller"
            work.mkdir()
            GW.register(work)
            (work / "sessions").mkdir()
            (work / "server.log").write_text("log")
            GW.run_main(lambda: 0)
            self.assertFalse((work / "sessions").exists(), "the caller's folder loses its sessions/ too")
            self.assertTrue((work / "server.log").is_file(), "the caller's folder itself stays")


class TheTmpDirPin(unittest.TestCase):
    """The plan's pin (tools-tmp-cleanup): a run leaves no new entry in $TMPDIR.  The run's $TMPDIR is a fresh
    folder named for the tool's process (TMPDIR), so every tempfile call the tool or its server makes lands
    there; after the run it holds no new entry - the work folder went to var/gate-work under the install and
    left with the run."""

    @unittest.skipIf(os.name == "nt", "the fake server is a POSIX script")
    def test_a_run_leaves_no_new_entry_in_tmpdir(self):
        base = ROOT / "scratch" if (ROOT / "scratch").is_dir() else None
        with tempfile.TemporaryDirectory(prefix="tmpdir-pin-", dir=base) as outer:
            o = pathlib.Path(outer)
            t = o / "tmp"                        # (the run's $TMPDIR: fresh, watched)
            t.mkdir()
            d = o / "install"
            (d / "serve").mkdir(parents=True)
            (d / "serve" / "server.py").write_text("")
            cfg = config(o)                      # (outside t: whatever lands in t is the run's own doing)
            env = dict(os.environ, TMPDIR=str(t))
            r = subprocess.run([sys.executable, str(HERE / "long_ctx_check.py"), "--config", str(cfg),
                                "--root", str(d), "--python", str(fake_python(o, "fail")), "--port", "18998",
                                "--load-timeout", "60"],
                               capture_output=True, text=True, cwd=str(ROOT), timeout=120, env=env)
            self.assertNotEqual(r.returncode, 0, r.stdout[-800:])
            self.assertEqual(list(t.iterdir()), [], "a run leaves no new entry in $TMPDIR")


if __name__ == "__main__":
    unittest.main()
