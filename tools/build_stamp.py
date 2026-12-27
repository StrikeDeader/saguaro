#!/usr/bin/env python3
"""tools/build_stamp.py - the engine build stamp (PLAN-build-stamp-1310 items 1, 2 and 5).

The stamp answers one question: is the engine binary in the build folder the one THIS tree compiles right now?
It is a SHA-256 over everything one engine target is built from:

  * every file of that target's input tree - the sources, the headers, the .cu files an engine #includes, the
    CMake files (setup.source_hash's walk: path + content, sorted, CRLF normalised, bytecode caches out; a part
    the tree does not have - a fresh clone's third_party/llama.cpp, a fake install's src/ - is skipped);
  * the target's own name;
  * the build's options record: the backend, the build type, the archs, the toolkit's version, the compilers and
    the ggml/llama.cpp commit - what changes the compiled output without a source file changing.

ONE implementation for every consumer, so the stamp cannot drift between them (the bug class this plan exists
for: the depfile missed an include and an update linked a stale object - 7aeacdff52):

  * saguaro.py computes it at build time (compile_engine and friends), hands it to CMake
    (-DSAGUARO_BUILD_STAMP, compiled into the engine and printed by its first load line) and writes it to
    <build>/<target>.stamp once the build worked;
  * --update recomputes it from the checked-out tree: a built engine whose stamp differs - or has none - is
    rebuilt from a clean build dir;
  * the bench/card harness's guard refuses arms on a stamp that is not the tree's;
  * the server's /health and its start line carry it (serve/server.py reads the stamp file).

CMake never recomputes: it is handed the stamp, so the binary, the stamp file, --update and the guard all carry
the same number.  The stamp is content, not a git commit: an uncommitted edit, a file the depfile missed or a
CMake edit all move it, and an unchanged tree keeps it (the walk reads the tree, a second at most).

    python3 tools/build_stamp.py saguaro-qfn --root . --options opts.json   # the stamp, printed
    python3 tools/build_stamp.py saguaro-qfn --root . --write build/saguaro-qfn.stamp --options opts.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

STAMP_FORMAT = "saguaro-engine-stamp-v1"          # the stamp file's format tag (a future change moves it)
STAMP_LEN = 32                                    # hex characters kept (128 bits: far past any collision need)

# The files each engine target is compiled from, relative to the repo root.  The top project's engines (maya,
# maya-ds4, maya-mm3, maya-hy4, maya-metal, saguaro-ik2, saguaro-ling) share one tree; engines/qfn's target has
# its own, plus the top CMakeLists.txt and cmake/ that build it as their add_subdirectory sub-build since P1.3
# (a change there changes how it is built).  A part a tree does not have is skipped (ENGINE_SOURCES' rule, per target).
TOP_ENGINE_TREE = ("CMakeLists.txt", "cmake", "src", "include", "runtime", "third_party/ggml")
# the engines moved onto the model host (the root CMakeLists' SAGUARO_HOST_FAMILIES, app/model_host/families.hpp)
HOST_FAMILIES = ("ik2", "ling", "ds4", "mm3", "glm", "hy4")
ENGINE_STAMP_INPUTS = {
    "maya": TOP_ENGINE_TREE,
    "maya-ds4": TOP_ENGINE_TREE + ("models/ds4",),    # (its family's Model + registration compile into the engine)
    "maya-mm3": TOP_ENGINE_TREE,
    "maya-hy4": TOP_ENGINE_TREE,
    "maya-metal": TOP_ENGINE_TREE,
    "saguaro-ik2": TOP_ENGINE_TREE,
    "saguaro-ling": TOP_ENGINE_TREE,
    "saguaro-model": TOP_ENGINE_TREE + ("app", "models/nemochonk", "models/glimmer", "models/qfn", "engines/qfn")   # (the model host: NemoChonk, Glimmer, the QFN engine)
                     + tuple("models/" + f for f in HOST_FAMILIES),
    "saguaro-qfn": ("CMakeLists.txt", "cmake", "src", "include", "runtime", "models/qfn",
                    "engines/qfn/CMakeLists.txt", "engines/qfn/cmake",
                    "engines/qfn/src", "engines/qfn/include",
                    "engines/qfn/third_party", "engines/qfn/metal"),
}

# The engine program's name -> its CMake target (the stamp file is <build>/<target>.stamp).  .exe is stripped.
PROGRAM_TARGETS = {
    "saguaro-glm": "maya",
    "maya-metal": "maya-metal",
    "saguaro-ds4": "maya-ds4",
    "saguaro-mm3": "maya-mm3",
    "saguaro-hy4": "maya-hy4",
    "saguaro-ik2": "saguaro-ik2",
    "maya-ik2": "saguaro-ik2",          # the target's old name (the program kept its own)
    "saguaro-ling": "saguaro-ling",
    "saguaro-model": "saguaro-model",
    "saguaro-qfn": "saguaro-qfn",
}


def target_for_program(name: str) -> str | None:
    """The CMake target an engine program's file name belongs to (saguaro-qfn -> saguaro-qfn, saguaro-ds4 ->
    maya-ds4), or None for anything this version does not stamp."""
    n = str(name)
    if n.lower().endswith(".exe"):
        n = n[:-4]
    return PROGRAM_TARGETS.get(n)


def _input_files(root: Path, target: str):
    """(relative path, content) of every file of the target's tree, sorted: path + content, CRLF normalised,
    bytecode caches out (setup.source_hash's rule).  Missing parts are skipped."""
    for part in ENGINE_STAMP_INPUTS.get(target, ()):
        base = root / part
        if base.is_file():
            yield base.relative_to(root).as_posix(), base.read_bytes()
        elif base.is_dir():
            for f in sorted(x for x in base.rglob("*")
                            if x.is_file() and not ("__pycache__" in x.parts or x.suffix == ".pyc")):
                yield f.relative_to(root).as_posix(), f.read_bytes()


def compute_stamp(root, target: str, options: dict) -> str:
    """The stamp for one engine target: the target's name, every file of its tree and the options record, in
    that order, SHA-256'd - STAMP_LEN hex characters.  root may be a str (a fake install's tmp folder)."""
    root = Path(root)
    h = hashlib.sha256()
    h.update((STAMP_FORMAT + "\0" + target + "\0").encode())
    for rel, data in _input_files(root, target):
        h.update(rel.encode() + b"\0" + data.replace(b"\r\n", b"\n") + b"\0")
    h.update(b"\0options\0" + json.dumps(options, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()[:STAMP_LEN]


def write_stamp(path, target: str, options: dict, stamp: str, date: str | None = None) -> dict:
    """<build>/<target>.stamp: the record --update, the server's /health and the bench guard read back.  The
    returned dict (what was written)."""
    rec = {"format": STAMP_FORMAT, "target": target, "stamp": stamp, "options": options,
           "date": date if date is not None else time.strftime("%Y-%m-%d %H:%M")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def clean_marker_path(build_dir, target: str) -> Path:
    """<build>/<target>.clean: written beside the stamp record after a build of `target` from a clean build dir (the
    clean step ran, or the dir held nothing yet), holding that record's stamp; any other build drops it first
    (BLD-3 / PERF-8 - the card gate's GS reads it: a number only from a clean build of this tree)."""
    return Path(build_dir) / f"{target}.clean"


def drop_clean_marker(build_dir, target: str) -> None:
    """Every build of `target` drops the marker before it builds (only a clean build writes it back, once it worked)."""
    clean_marker_path(build_dir, target).unlink(missing_ok=True)


def write_clean_marker(build_dir, target: str, stamp: str) -> None:
    p = clean_marker_path(build_dir, target)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(stamp + "\n", encoding="utf-8")


def read_clean_marker(build_dir, target: str) -> str | None:
    """The stamp the clean marker holds, or None when there is no marker."""
    try:
        return clean_marker_path(build_dir, target).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_stamp(path) -> dict | None:
    """The stamp record at `path`, or None when there is none / it cannot be read (a missing or broken record is
    what --update rebuilds on - the engine it names cannot be shown to be this tree's)."""
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("stamp") else None


def stamp_record_for(exe, search_dirs=()) -> dict | None:
    """The stamp record of an engine binary: <target>.stamp beside it, two levels up (a dev build's folder:
    <build>/qfn/saguaro-qfn -> <build>/saguaro-qfn.stamp) and in the folders named (an install's build/,
    build-hip/, ...).  None: the program is not one this version stamps, or no record is there."""
    target = target_for_program(Path(str(exe)).name)
    if target is None:
        return None
    exe = Path(str(exe))
    cands = [exe.parent / f"{target}.stamp", exe.parent.parent / f"{target}.stamp"]
    cands += [Path(d) / f"{target}.stamp" for d in search_dirs]
    for c in cands:
        rec = read_stamp(c)
        if rec is not None:
            return rec
    return None


def verdict(root, target: str | None, built_rec: dict | None) -> tuple:
    """The one stamp decision, shared by --update (saguaro.py) and the bench/card guard so they cannot drift:
    is the engine described by `built_rec` (the build/<target>.stamp record) the one `root`'s tree compiles now?
    Returns (verdict, expected):
      ("current", expected) - the built engine's stamp IS the tree's (expected == built_rec's stamp);
      ("rebuild", expected) - it differs, or there is no record: rebuild from a clean build dir;
      ("unknown", None)     - `target` is not one this version stamps: nothing to compare.
    The expected stamp is recomputed from the tree with the record's own options, so a change anywhere in the
    target's tree moves it and an unchanged tree keeps it."""
    if target is None or target not in ENGINE_STAMP_INPUTS:
        return ("unknown", None)
    if not built_rec or not built_rec.get("stamp"):
        return ("rebuild", None)                    # (no record: the engine cannot be shown to be this tree's)
    expected = compute_stamp(root, target, built_rec.get("options") or {})
    if built_rec.get("target") and built_rec["target"] != target:
        return ("rebuild", expected)                # (a record of another target copied here: not this engine's)
    return ("current", expected) if expected == built_rec.get("stamp") else ("rebuild", expected)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the engine build stamp (PLAN-build-stamp-1310): the SHA-256 of "
                                             "one engine target's tree + options record")
    ap.add_argument("target", help="the engine target (" + ", ".join(sorted(ENGINE_STAMP_INPUTS)) + ")")
    ap.add_argument("--root", default=".", help="the tree's root (default: here)")
    ap.add_argument("--options", help="a JSON file with the build's options record (the stamp file's own "
                                      "'options' when recomputing one)")
    ap.add_argument("--write", help="also write the stamp record here (<build>/<target>.stamp)")
    a = ap.parse_args(argv)
    if a.target not in ENGINE_STAMP_INPUTS:
        ap.error(f"unknown target '{a.target}' (this version stamps: {', '.join(sorted(ENGINE_STAMP_INPUTS))})")
    options = {}
    if a.options:
        options = json.loads(Path(a.options).read_text(encoding="utf-8"))
        if not isinstance(options, dict):
            ap.error("--options: the file is not a JSON object")
    stamp = compute_stamp(a.root, a.target, options)
    if a.write:
        write_stamp(a.write, a.target, options, stamp)
    print(stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())