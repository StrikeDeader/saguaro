"""tools/test_wire_cpp_handshake.py - the C++ half of the two-stage handshake's tests
(PLAN-p5-handshake, P5 item 2): compiles runtime/wire/tests/wire_handshake_test.cpp against
runtime/wire/handshake.{hpp,cpp} and runtime/wire/wire_gen.{hpp,cpp} with the HOST C++ compiler and
runs it - CPU only, no CUDA/HIP, no engine build, no card touched (the same shape as
tools/test_wire_cpp_codec.py).  The Python half is serve/test_wire_handshake.py.

The test drives both handshake stages over a real pipe pair: the exchange (caps and settings come
back byte for byte), and either side's refusal of a proto or schema_hash mismatch as ONE line
carrying BOTH values (ERR-12).

    python -m unittest tools.test_wire_cpp_handshake -v
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_CPP = ROOT / "runtime" / "wire" / "tests" / "wire_handshake_test.cpp"
HS_CPP = ROOT / "runtime" / "wire" / "handshake.cpp"
CODEC_CPP = ROOT / "runtime" / "wire" / "wire_gen.cpp"


def compiler() -> str | None:
    return shutil.which("c++") or shutil.which("g++")


@unittest.skipIf(compiler() is None, "a host C++ compiler is needed")
class WireCppHandshake(unittest.TestCase):
    def test_two_stages_over_a_pipe_pair(self):
        cxx = compiler()
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            exe = Path(d) / "wire_handshake_test"
            build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    f"-I{ROOT / 'runtime' / 'wire'}",
                                    str(TEST_CPP), str(HS_CPP), str(CODEC_CPP), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=300)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()