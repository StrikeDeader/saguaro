"""tools/test_qwen4_dayone.py - the day-one tool's Windows-side file handling: its build program names (Windows'
CMake build appends .exe, so --engine's default and quantize_bin() must ask for saguaro-qfn.exe /
llama-quantize.exe there and the bare names everywhere else - tools/qwen4_dayone.py's exe(), engine_default(),
quantize_bin()) and Plan.run's stdin (the curl --config token line goes to the child as bytes, so no OS
translates its newlines).  Both sides run on any host - the Windows side with sys.platform patched to win32, the
other with it patched to linux (the plan's technique; windows.yml discovers these tests on a Windows PC too) - so
neither asserts on the host's own platform.

    python -m unittest tools.test_qwen4_dayone -v
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import qwen4_dayone as QD  # noqa: E402


class Exe(unittest.TestCase):
    def test_bare_name_off_windows(self):
        with patch("sys.platform", "linux"):
            self.assertEqual(QD.exe("saguaro-qfn"), "saguaro-qfn")
            self.assertEqual(QD.exe("llama-quantize"), "llama-quantize")

    def test_dot_exe_on_windows(self):
        with patch("sys.platform", "win32"):
            self.assertEqual(QD.exe("saguaro-qfn"), "saguaro-qfn.exe")
            self.assertEqual(QD.exe("llama-quantize"), "llama-quantize.exe")


class EngineDefault(unittest.TestCase):
    def test_default_is_the_bare_engine_off_windows(self):
        with patch("sys.platform", "linux"):
            self.assertEqual(QD.engine_default(), str(QD.ROOT / "build" / "qfn" / "saguaro-qfn"))

    def test_default_is_the_exe_on_windows(self):
        with patch("sys.platform", "win32"):
            self.assertEqual(QD.engine_default(), str(QD.ROOT / "build" / "qfn" / "saguaro-qfn.exe"))


class QuantizeBin(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def _put(self, rel: str) -> Path:
        p = self.d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        return p

    def test_finds_the_build_qwen4_one(self):
        self._put("build-qwen4/bin/llama-quantize")
        with patch("sys.platform", "linux"):
            self.assertEqual(QD.quantize_bin(self.d), self.d / "build-qwen4" / "bin" / "llama-quantize")

    def test_finds_the_build_one_when_build_qwen4_has_none(self):
        p = self._put("build/bin/llama-quantize")
        with patch("sys.platform", "linux"):
            self.assertEqual(QD.quantize_bin(self.d), p)

    def test_windows_finds_the_exe(self):
        self._put("build-qwen4/bin/llama-quantize.exe")
        with patch("sys.platform", "win32"):
            self.assertEqual(QD.quantize_bin(self.d), self.d / "build-qwen4" / "bin" / "llama-quantize.exe")

    def test_windows_does_not_take_a_bare_name(self):
        self._put("build-qwen4/bin/llama-quantize")
        with patch("sys.platform", "win32"):
            self.assertEqual(QD.quantize_bin(self.d), self.d / "build-qwen4" / "bin" / "llama-quantize.exe")

    def test_falls_back_to_build_qwen4_with_nothing_there(self):
        with patch("sys.platform", "linux"):
            self.assertEqual(QD.quantize_bin(self.d), self.d / "build-qwen4" / "bin" / "llama-quantize")
        with patch("sys.platform", "win32"):
            self.assertEqual(QD.quantize_bin(self.d), self.d / "build-qwen4" / "bin" / "llama-quantize.exe")


class PlanRun(unittest.TestCase):
    def test_stdin_goes_as_bytes_unchanged(self):
        with patch.object(QD.subprocess, "run") as run:
            QD.Plan(False).run(["curl", "x"], stdin='header = "Authorization: Bearer t"\n')
        self.assertEqual(run.call_args.kwargs["input"], b'header = "Authorization: Bearer t"\n')

    def test_no_stdin_passes_none(self):
        with patch.object(QD.subprocess, "run") as run:
            QD.Plan(False).run(["curl", "x"])
        self.assertIsNone(run.call_args.kwargs["input"])

    def test_dry_run_runs_nothing(self):
        with patch.object(QD.subprocess, "run") as run:
            QD.Plan(True).run(["curl", "x"], stdin="a\n")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
