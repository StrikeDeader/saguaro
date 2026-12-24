#!/usr/bin/env python3
"""tools/stamp_cc.py - the compiler launcher of per-object freshness (PLAN-p1-bld5-freshness step 1, SPEC BLD-5).

Set as CMAKE_<LANG>_COMPILER_LAUNCHER (tools/stamp.py's module docstring has the whole picture), it wraps every
compiler CMake runs - nvcc, hipcc, clang, cl, the host c++ - and records, BESIDE the object the compiler writes,
the hash of the translation unit that produced it: the TU's include closure (the compiler's own `-E -MMD` pass -
the source, the headers, the included .cu; not the build system's depfile, which is what the 12-15 bug missed),
every flag the command carried, the compiler and its id (tools/stamp.tu_hash - the one hash `stamp.py verify`
recomputes from the tree).  A record that cannot be produced is a WARNING, never a build failure: the compile
runs either way, and an object without a record is named "unstamped" in the link manifest - a gap is visible
instead of silent.

CMake invokes a launcher as `<launcher> <link-language> <compiler-id> <compiler-version> [<frontend-id>
<frontend-version>] -- <compiler> <args>`; some versions drop the preamble - tools/stamp.split_launcher takes
both.  The compiler's exit code is the launcher's own (a signal death is re-raised on the launcher), so the build
sees exactly what the compiler would have.

    # never run by hand - CMake runs it (the line below is what CMake assembles):
    python3 tools/stamp_cc.py /usr/bin/c++ -c src/x.cpp -o build/x.o
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stamp as ST  # noqa: E402  (the same folder: the hash, the sidecar, the argument parsing)


def _run(compiler: str, cargs: list) -> int:
    """The compiler, exactly as CMake handed it to us; its exit code (a negative one - a signal death - is
    re-raised on the launcher so the build sees the death the compiler would have delivered)."""
    try:
        rc = subprocess.run([compiler, *cargs]).returncode
    except OSError as e:
        if os.name == "nt":                      # (a .bat compiler needs cmd.exe on Windows)
            rc = subprocess.run(f'"{compiler}" {subprocess.list2cmdline(cargs)}', shell=True).returncode
        else:
            print(f"stamp_cc: could not run {compiler}: {e}", file=sys.stderr)
            return 127
    if rc < 0:
        try:
            os.kill(os.getpid(), -rc)
        except (OSError, ValueError, AttributeError):
            rc = 1
    return rc


def _stamp(compiler: str, tokens: list, out: str, sources: list, compiler_id: str) -> None:
    """The sidecar beside the object: the TU's include closure as it is NOW (the compile just ran - this is the
    compile's closure; the compiler's own `-E -MMD` pass computes it, not the build system's depfile - the 12-15
    depfile is what missed an included .cu), the flags with the source, output and dep-plumbing tokens out, and
    the compiler as invoked.  A closure pass that cannot run falls back to the source's content alone - the same
    fallback verify takes (tools/stamp.dep_closure), so the two agree."""
    outp = ST.resolve_path(out)
    srcs = [ST.resolve_path(s) for s in sources]
    for s in srcs:
        s.read_bytes()                       # (gone already: the warning path below, not a half-written record)
    flags = ST.normalize_flags(tokens, sources, out)
    cid = compiler_id or Path(compiler).name
    closure = ST.dep_closure(compiler, flags, [str(s) for s in srcs], cwd=str(Path.cwd()))
    if closure is None:
        print(f"stamp_cc: no closure pass for {sources[0]} ({compiler} would not preprocess it): "
              f"the record covers the source alone", file=sys.stderr)
        closure = [str(s) for s in srcs]
    recs = [(p, Path(p).read_bytes()) for p in closure]
    h = ST.tu_hash(recs, flags, compiler, cid)
    rec = {"format": ST.TU_FORMAT, "object": str(outp),
           "source": str(srcs[0]) if srcs else None, "sources": [str(s) for s in srcs],
           "flags": flags, "compiler": compiler, "compiler_id": cid, "cwd": str(Path.cwd()),
           "tu_hash": h, "date": time.strftime("%Y-%m-%d %H:%M")}
    ST.write_sidecar(outp, rec)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    compiler, cargs, compiler_id = ST.split_launcher(argv)
    if compiler is None:
        print("stamp_cc: invoked with no compiler command - nothing to run", file=sys.stderr)
        return 2
    tokens = ST.expand_response_files(cargs)
    out = ST.find_output(tokens)
    sources = ST.find_sources(tokens)
    rc = _run(compiler, cargs)
    if rc != 0:
        return rc                              # (the compile failed: the compiler's own error is above, and a
    if out is None or not sources:             #  failed compile leaves no object to hang a record on)
        return rc                              # (a command with no -o / no source is not a translation unit)
    try:
        _stamp(compiler, tokens, out, sources, compiler_id)
    except Exception as e:                     # (a stamping bug is a warning, never a build failure)
        print(f"stamp_cc: could not stamp {out} ({type(e).__name__}: {e}): the object will carry no record",
              file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())