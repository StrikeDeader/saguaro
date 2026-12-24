"""tools/test_wire_cpp_replay.py - the C++ half of the wire replay tests (PLAN-p5-fuzz-replay
item 2; ref/SPEC-saguaro.md round 1 Q6: "Wire replay both sides"): compiles
runtime/wire/tests/wire_replay_test.cpp against runtime/wire/wire_gen.{hpp,cpp} and
runtime/wire/handshake.{hpp,cpp} with the HOST C++ compiler and runs it over the recorded fixture
wire/fixtures/replay-exchange.frames (recorded once by tools/wire/record_replay.py) - CPU only, no
CUDA/HIP, no engine build, no card touched (the same shape as tools/test_wire_cpp_codec.py).  The
Python half is serve/test_wire_replay.py.

    python -m unittest tools.test_wire_cpp_replay -v
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY_CPP = ROOT / "runtime" / "wire" / "tests" / "wire_replay_test.cpp"
CODEC_CPP = ROOT / "runtime" / "wire" / "wire_gen.cpp"
HANDSHAKE_CPP = ROOT / "runtime" / "wire" / "handshake.cpp"
FIXTURE = ROOT / "wire" / "fixtures" / "replay-exchange.frames"


def compiler() -> str | None:
    return shutil.which("c++") or shutil.which("g++")


@unittest.skipIf(compiler() is None, "a host C++ compiler is needed")
class WireCppReplay(unittest.TestCase):
    def test_replay(self):
        cxx = compiler()
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            exe = Path(d) / "wire_replay_test"
            build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    f"-I{ROOT / 'runtime' / 'wire'}",
                                    str(REPLAY_CPP), str(CODEC_CPP), str(HANDSHAKE_CPP),
                                    "-o", str(exe)],
                                   capture_output=True, text=True, timeout=300)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe), str(FIXTURE)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()