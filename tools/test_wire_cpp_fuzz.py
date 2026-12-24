"""tools/test_wire_cpp_fuzz.py - the bounded run of the C++ wire decoder's fuzz target
(PLAN-p5-fuzz-replay item 1): compiles runtime/wire/tests/wire_fuzz.cpp standalone (any host C++
compiler, -DSAGUARO_WIRE_FUZZ_MAIN - no libFuzzer, no clang, no CUDA/HIP, no engine build, no card)
and runs it for a bounded number of iterations - CPU only.  The long run is the tool: the same
binary takes SEED and ITERATIONS as argv (see the target's header for the libFuzzer build).

The target's contract (the plan's bar): every input either decodes - and then re-encodes - or fails
loudly with wire_error; a hello/hello_ack frame also goes through the handshake library's check
entries; any other exception escaping is a bug and fails the run.

    python -m unittest tools.test_wire_cpp_fuzz -v
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUZZ_CPP = ROOT / "runtime" / "wire" / "tests" / "wire_fuzz.cpp"
CODEC_CPP = ROOT / "runtime" / "wire" / "wire_gen.cpp"
HANDSHAKE_CPP = ROOT / "runtime" / "wire" / "handshake.cpp"


def compiler() -> str | None:
    return shutil.which("c++") or shutil.which("g++")


@unittest.skipIf(compiler() is None, "a host C++ compiler is needed")
class WireCppFuzz(unittest.TestCase):
    def test_bounded_run_is_clean(self):
        cxx = compiler()
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            exe = Path(d) / "wire_fuzz"
            build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    "-DSAGUARO_WIRE_FUZZ_MAIN",
                                    f"-I{ROOT / 'runtime' / 'wire'}",
                                    str(FUZZ_CPP), str(CODEC_CPP), str(HANDSHAKE_CPP),
                                    "-o", str(exe)],
                                   capture_output=True, text=True, timeout=300)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe), "1", "20000"], capture_output=True, text=True, timeout=600)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()