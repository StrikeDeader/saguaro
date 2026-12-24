"""tools/test_wire_cpp_codec.py - the C++ half of the wire codecs' round-trip tests
(PLAN-p5-wire-schema item 1): compiles runtime/wire/tests/wire_gen_test.cpp against
runtime/wire/wire_gen.{hpp,cpp} with the HOST C++ compiler and runs it - CPU only, no CUDA/HIP, no
engine build, no card touched (the same shape as tools/engine_lines.py's fixtures).  The Python half
is serve/test_wire_codec.py.

    python -m unittest tools.test_wire_cpp_codec -v
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_CPP = ROOT / "runtime" / "wire" / "tests" / "wire_gen_test.cpp"
CODEC_CPP = ROOT / "runtime" / "wire" / "wire_gen.cpp"


def compiler() -> str | None:
    return shutil.which("c++") or shutil.which("g++")


@unittest.skipIf(compiler() is None, "a host C++ compiler is needed")
class WireCppCodec(unittest.TestCase):
    def test_round_trip(self):
        cxx = compiler()
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            exe = Path(d) / "wire_gen_test"
            build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    f"-I{ROOT / 'runtime' / 'wire'}",
                                    str(TEST_CPP), str(CODEC_CPP), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=300)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()