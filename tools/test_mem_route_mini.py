#!/usr/bin/env python3
"""tools/test_mem_route_mini.py - the mem_route wrapper test (p2-route-allocs; review F7).

Compiles tools/mem_route_mini/route_mini_test.cpp over the CUDA stub in the same directory (the stub's
cudaMalloc is std::malloc) and runs it at C++17 and C++20: the route's include-order / no-recursion
property (a cudaFree macro defined AFTER mem_route.hpp must not reach the wrappers' bodies - the
guarded_waits.hpp shape), the owner Scope tagging, the observe-only accounting through note_alloc /
note_free, the pass-through for a pointer the route never saw, and the F2 ordering - the un-record
runs before the raw free and a failed raw free re-tracks. CPU only, no GPU, no engine; skipped when
there is no C++ compiler.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(HERE, "mem_route_mini", "route_mini_test.cpp")
STUB = os.path.join(HERE, "mem_route_mini", "stub")
INCLUDES = [
    os.path.join(REPO, "engines", "qfn", "include"),
    os.path.join(REPO, "runtime", "mem", "include"),
    STUB,
]


def find_compiler():
    for cc in ("g++", "c++", "clang++"):
        path = shutil.which(cc)
        if path is not None:
            return path
    return None


def build_and_run(std):
    cc = find_compiler()
    with tempfile.TemporaryDirectory(prefix="mem_route_mini_") as tmp:
        exe = os.path.join(tmp, "route_mini_test")
        cmd = [cc, "-std=" + std, "-Wall", "-Wextra"]
        for inc in INCLUDES:
            cmd.append("-I" + inc)
        cmd += [SRC, "-o", exe]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if build.returncode != 0:
            raise AssertionError("compile failed (%s):\n%s" % (std, build.stderr))
        run = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        if run.returncode != 0 or "checks OK" not in run.stdout:
            raise AssertionError("run failed (%s), exit %d:\n%s\n%s"
                                 % (std, run.returncode, run.stdout, run.stderr))
        return run.stdout.strip()


class MemRouteMiniTest(unittest.TestCase):
    @unittest.skipIf(find_compiler() is None, "no C++ compiler")
    def test_cxx17(self):
        out = build_and_run("c++17")
        self.assertIn("checks OK", out)

    @unittest.skipIf(find_compiler() is None, "no C++ compiler")
    def test_cxx20(self):
        out = build_and_run("c++20")
        self.assertIn("checks OK", out)


if __name__ == "__main__":
    sys.exit(unittest.main())