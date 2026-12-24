"""tools/engine_lines.py - the host-compile harness for the engines' wire lines (P1 item 7, second half).

The engine-side pins of the source-text sweep (REPORT-p1-behaviour-tests-a.md's "remains for -b" rows)
asserted on the TEXT of the engines' C++/CUDA sources.  A behaviour conversion extracts the engine's own
statement - a printf, a classification expression, a small function - from that source, wraps it in a small
fixture that stubs only the statement's inputs, compiles it with the host C++ compiler (CPU only: no CUDA/HIP,
no engine build, no card touched) and RUNS it, asserting the exact line or figure the engine prints.  The
extract-by-anchor pattern is tools/test_ds4_prompt_skip.py's; each conversion keeps its rule's history in its
docstring (this tree carries no @rule tags yet - P0 item 1 has not landed).

A pin whose behaviour can only be seen with the engine RUNNING - its serve loop, its protocol lines end to end -
cannot convert today; it is left for P1 item 8's gpu::fake / models/fake / saguaro-fake and listed in
REPORT-p1-behaviour-tests-b.md.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compiler() -> str | None:
    """The host C++ compiler, or None (the caller skips: a CPU-only build needs one)."""
    return shutil.which("c++") or shutil.which("g++")


def between(src: str, start: str, end: str, from_: int = 0) -> str:
    """The engine source's own text from `start` through `end` (both included), searched from `from_`."""
    i = src.index(start, from_)
    j = src.index(end, i + len(start))
    return src[i:j + len(end)]


def line_with(src: str, anchor: str, from_: int = 0) -> str:
    """The engine source's own line containing `anchor` (leading and trailing whitespace stripped)."""
    i = src.index(anchor, from_)
    return src[i:src.index("\n", i)].strip()


def run_fixture(fixture: str, includes: tuple[str, ...] = (), timeout: int = 120,
                extra_flags: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    """Compile `fixture` with the host C++ compiler and run it; the build must be clean (-Werror) or it raises.

    Temp files live under scratch/ (gitignored).  CPU only: the host compiler, never nvcc/hipcc.  `extra_flags`
    are appended to the build (a fixture that runs a prefix of an engine's main() - whose locals main() reads
    later - may pass -Wno-unused-but-set-variable for exactly that reason)."""
    cxx = compiler()
    if cxx is None:
        raise RuntimeError("a host C++ compiler is needed")
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        p = Path(d)
        src, exe = p / "fixture.cpp", p / "fixture"
        src.write_text(fixture, encoding="utf-8")
        build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                *[f"-I{inc}" for inc in (str(ROOT / "include"), *includes)],
                                *extra_flags, str(src), "-o", str(exe)],
                               capture_output=True, text=True, timeout=timeout)
        if build.returncode != 0:
            raise AssertionError("the fixture does not build:\n" + build.stdout + build.stderr)
        return subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)