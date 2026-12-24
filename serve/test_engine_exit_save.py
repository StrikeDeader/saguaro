"""serve/test_engine_exit_save.py - StrataEngine.close() waits on the engine's own exit-save estimate
(`INFO exit_save_s=<s> exit_save_bytes=<n>`, include/saguaro/program/exit_save.hpp) instead of its fixed
SAGUARO_ENGINE_QUIT_S, and still kills an engine that outlives it.

    python -m unittest serve.test_engine_exit_save -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine, exit_save_note  # noqa: E402

FAKE = textwrap.dedent('''\
    import os, sys, time
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        if line.strip() == "QUIT":
            s = os.environ.get("FAKE_EXIT_S")
            if s:
                print(f"INFO exit_save_s={s} exit_save_bytes=2000000000", flush=True)
            time.sleep(float(os.environ.get("FAKE_SAVE_TAKES", "0")))
            sys.exit(0)
    ''')


class Note(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(exit_save_note("INFO exit_save_s=12.5 exit_save_bytes=300\n"), {"s": 12.5, "bytes": 300})
        self.assertIsNone(exit_save_note("INFO exit_save_s=abc exit_save_bytes=1"))
        self.assertIsNone(exit_save_note("INFO exit_save_s=0 exit_save_bytes=1"))
        self.assertIsNone(exit_save_note("INFO other=1"))
        self.assertIsNone(exit_save_note(None))
        self.assertEqual(exit_save_note("INFO exit_save_s=3")["bytes"], 0)


class Close(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.exe = Path(self.dir.name) / "fake_engine.py"
        self.exe.write_text("#!" + sys.executable + "\n" + FAKE, encoding="utf-8")
        self.exe.chmod(0o755)

    def tearDown(self):
        self.dir.cleanup()

    def run_close(self, env):
        e = StrataEngine(str(self.exe), [], env={**os.environ, **env})
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {"SAGUARO_ENGINE_QUIT_S": "0.5"}), \
                mock.patch("serve.server.exit_release_s", return_value=0.0):
            e.close()
        return e.proc.returncode, time.monotonic() - t0

    def test_waits_for_the_estimate(self):
        # the save takes 2 s: past the fixed 0.5 s, inside the engine's 4 s - it ends on its own (exit 0, not killed)
        rc, took = self.run_close({"FAKE_EXIT_S": "4", "FAKE_SAVE_TAKES": "2"})
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(took, 1.8)

    def test_no_estimate_keeps_the_fixed_wait(self):
        rc, took = self.run_close({"FAKE_SAVE_TAKES": "5"})
        self.assertNotEqual(rc, 0)                     # killed after the fixed 0.5 s
        self.assertLess(took, 4.0)

    def test_estimate_overrun_is_killed(self):
        rc, took = self.run_close({"FAKE_EXIT_S": "1", "FAKE_SAVE_TAKES": "10"})
        self.assertNotEqual(rc, 0)
        self.assertLess(took, 6.0)


class EveryEngine(unittest.TestCase):
    """Each GEN/STOP engine says its exit save's estimate through the one helper (include/saguaro/program/exit_save.hpp)
    and notes its writes into the rate the estimate uses."""

    def test_each_engine_uses_the_helper(self):
        root = Path(__file__).resolve().parents[1]
        for src in ("src/program/generate.cpp", "src/mm3/mm3_main.cpp", "src/hy4/hy4_main.cpp", "src/ik2/ik2_main.cu",
                    "src/ling/ling_main.cu"):
            text = (root / src).read_text(encoding="utf-8")
            self.assertIn('#include "saguaro/program/exit_save.hpp"', text, src)
            self.assertIn("maya::exit_save::Exit ex(", text, src)
            # (Inkling's writes live in its kept-conversations table since bl12: src/ik2/ik2_convs.hpp)
            writes = text + ((root / "src/ik2/ik2_convs.hpp").read_text(encoding="utf-8") if "ik2" in src else "")
            self.assertTrue("exit_save::Timed" in writes or "exit_save::rate().note(" in writes, src)


if __name__ == "__main__":
    unittest.main()
