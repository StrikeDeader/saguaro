#!/usr/bin/env python3
"""tools/stamp_link.py - the link launcher of per-object freshness (PLAN-p1-bld5-freshness step 1, SPEC BLD-5).

Set as CMAKE_<LANG>_LINKER_LAUNCHER (tools/stamp.py's module docstring has the whole picture), it wraps every
link CMake runs and, once the link WORKED, gathers the translation-unit records of everything that went into the
binary into its LINK MANIFEST (<binary>.sagmanifest.json): every object's sidecar (tools/stamp_cc.py's record),
and through a static archive too - `ar t` lists the members, the build dir's object index finds them back, and
each member's sidecar joins the manifest.  An object with no sidecar is listed "unstamped"; an archive no tool
can open is listed opaque - `stamp.py verify` refuses a MISMATCH and names what it could not check.

A manifest is written only after a successful link (a failed link leaves the binary - and its manifest - as the
last good one was), and a manifest that cannot be gathered is a WARNING, never a build failure.  The linker's
exit code is the launcher's own.

    # never run by hand - CMake runs it:
    python3 tools/stamp_link.py /usr/bin/c++ build/a.o build/libkern.a -o build/engine
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stamp as ST  # noqa: E402  (the same folder: the records, the manifest, the argument parsing)


def _run(linker: str, largs: list) -> int:
    """The linker exactly as CMake handed it (a driver - c++, nvcc, cl - or ld itself); its exit code, a signal
    death re-raised on the launcher."""
    try:
        rc = subprocess.run([linker, *largs]).returncode
    except OSError as e:
        if os.name == "nt":
            rc = subprocess.run(f'"{linker}" {subprocess.list2cmdline(largs)}', shell=True).returncode
        else:
            print(f"stamp_link: could not run {linker}: {e}", file=sys.stderr)
            return 127
    if rc < 0:
        try:
            os.kill(os.getpid(), -rc)
        except (OSError, ValueError, AttributeError):
            rc = 1
    return rc


def _entry(object_path) -> dict:
    """One manifest entry: the object's sidecar record when it has one, "unstamped" when it has none."""
    op = ST.resolve_path(object_path)
    side = ST.read_sidecar(op)
    if side is None:
        return {"object": str(op), "state": "unstamped"}
    return {"object": str(op), "state": "stamped", "tu_hash": side.get("tu_hash"), "source": side.get("source"),
            "sources": side.get("sources") or [], "flags": side.get("flags") or [],
            "compiler": side.get("compiler"), "compiler_id": side.get("compiler_id"),
            "cwd": side.get("cwd")}


def _manifest(linker: str, largs: list) -> None:
    """Gather and write the manifest beside the linked file."""
    tokens = ST.expand_response_files(largs)
    out = ST.find_link_output(tokens)
    if out is None:
        return                                   # (a link that names no output - nothing to hang a manifest on)
    outp = ST.resolve_path(out)
    entries, archives = [], []
    index = None
    for t in tokens:
        if t.startswith("-"):
            continue
        p = Path(t)
        if p.suffix.lower() in ST.OBJ_EXTS:
            entries.append(_entry(t))
        elif p.suffix.lower() in ST.ARCHIVE_EXTS:
            ap = ST.resolve_path(t)
            members = ST.archive_member_names(ap)
            if members is None:
                archives.append({"archive": str(ap), "state": "opaque"})
                continue
            if index is None:
                index = ST.object_index(Path.cwd())
            matched = ambiguous = missing = 0
            for m in members:
                paths = index.get(Path(m).name) or []
                if len(paths) == 1:
                    matched += 1
                    entries.append(_entry(paths[0]))
                elif len(paths) > 1:
                    ambiguous += 1               # (two objects with the member's name: which one linked is
                else:                            #  unknown - the member stays unchecked, and the manifest says so)
                    missing += 1
            archives.append({"archive": str(ap), "state": "expanded", "members": len(members),
                             "matched": matched, "ambiguous": ambiguous, "missing": missing})
    rec = {"format": ST.MANIFEST_FORMAT, "binary": str(outp), "linker": linker,
           "date": time.strftime("%Y-%m-%d %H:%M"), "objects": entries, "archives": archives}
    ST.write_manifest(outp, rec)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    linker, largs, _cid = ST.split_launcher(argv)
    if linker is None:
        print("stamp_link: invoked with no linker command - nothing to run", file=sys.stderr)
        return 2
    rc = _run(linker, largs)
    if rc != 0:
        return rc                                # (a failed link writes no manifest: the last good one stands)
    try:
        _manifest(linker, largs)
    except Exception as e:                       # (a gathering bug is a warning, never a build failure)
        print(f"stamp_link: could not write the link manifest ({type(e).__name__}: {e})", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())