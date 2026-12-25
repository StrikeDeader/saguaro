#!/usr/bin/env python3
"""tools/stamp.py - per-object freshness (PLAN-p1-bld5-freshness, SPEC BLD-5 / DECIDED Ken 12-15, S-19, D-039).

The tree stamp (tools/build_stamp.py) answers WHICH TREE built a binary.  It cannot prove every object inside is
the one that tree compiles: on 12-15 a branch switch left stale Qwen4 kernel objects whose depfile missed the
include, an incremental build linked them at half speed, and the stamp of the tree said nothing was wrong (review
B1).  BLD-5 answers the second question - is every OBJECT fresh? - with three pieces:

  * tools/stamp_cc.py, CMAKE_<LANG>_COMPILER_LAUNCHER: for each translation unit it hashes the TU - the include
    CLOSURE of its sources (every file the compiler's own preprocessor reads: the source, the headers, the
    included .cu - computed by the compiler with `-E -MMD`, not by the build system's depfile, which is what the
    12-15 bug missed) plus every flag the command carried - and writes the record into a SIDECAR of the object
    the compiler wrote (<object>.sagstamp, JSON).  The hash is tu_hash() below - the one implementation, so the
    writer and the verifier cannot drift;
  * tools/stamp_link.py, CMAKE_<LANG>_LINKER_LAUNCHER: at every link it gathers the objects' sidecars (through
    static archives too: `ar t` + the build dir's object index) into the binary's LINK MANIFEST
    (<binary>.sagmanifest.json, JSON);
  * `stamp.py verify BINARY`: recomputes each manifest object's hash from the tree - the closure as it is NOW
    plus the flags and compiler the record carries - and refuses the binary, naming the stale object(s), when any
    of them does not match.  --update (saguaro.py's do_update) calls it on a stamp-current engine and takes the
    same clean rebuild a differing stamp takes; a binary with no manifest was built before BLD-5 and the tree
    stamp's answer stands for it.

The closure is the preprocessor's (-MMD: project headers and included sources, system headers out - a toolkit
change moves the tree stamp's options record, and hashing -E's OUTPUT instead would put __DATE__/__TIME__ - used
in src/ds4/ds4_model.cu - into every record, making a verify on another day refuse everything).  A closure pass
that cannot run (a compiler that will not preprocess this way) falls back to the source's content ALONE, on
both sides - the launcher and verify take the same fallback, so they agree; the object is stamped either way,
and the warning says which it was.

Sidecar and manifest are JSON files beside the object / binary, not sections inside them: a section would need
objcopy (or a COFF edit) per platform, the sidecar sits with the object the build dir already keeps, and the
manifest - written at link time - is what travels with the binary's build record.  An object whose record cannot
be produced (a launcher bug, a command with no -o) is left unstamped and NAMED in the manifest, so a gap is
visible instead of silent; verify refuses only a MISMATCH, and counts what it could not check.

    python3 tools/stamp.py verify build/saguaro-qfn --root .
    python3 tools/stamp.py verify build/saguaro-glm --manifest build/saguaro-glm.sagmanifest.json

Exit: 0 fresh - 1 stale object(s) named - 2 unproven (nothing stamped) or unreadable - 3 no manifest (a pre-BLD-5
binary; the tree stamp is the only answer there).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TU_FORMAT = "saguaro-tu-stamp-v1"          # the sidecar's format tag (a future change moves it)
MANIFEST_FORMAT = "saguaro-link-manifest-v1"
SIDE_SUFFIX = ".sagstamp"                  # <object>.sagstamp: one translation unit's record
MANIFEST_SUFFIX = ".sagmanifest.json"      # <binary>.sagmanifest.json: the link's gathered records
SOURCE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".c++", ".cu", ".cuh", ".m", ".mm"}
OBJ_EXTS = {".o", ".obj"}
ARCHIVE_EXTS = {".a", ".lib"}
# flags whose argument is a SEPARATE token: a source search must not read the value as a source (the extension
# check below catches most of the rest - a directory or a language name is not a source file either)
VALUE_FLAGS = {"-o", "-MF", "-MT", "-MQ", "-isysroot", "-include", "-Xassembler", "-Xlinker", "-Xcompiler"}
# the build system's dep-file bookkeeping and the compile action: out of the flags a record hashes (they say
# where the build writes, not what the translation unit is)
DROP_FLAGS = {"-c", "-MD", "-MMD", "-MP", "-M", "-MM"}
DROP_VALUE_FLAGS = {"-MF", "-MT", "-MQ"}


def tu_hash(sources, flags, compiler: str, compiler_id: str) -> str:
    """The one hash of a translation unit's record (SPEC BLD-5): the format tag, the compiler's id and the compiler
    as invoked, then every flag the command carried (response files expanded; the source, output and dep-file
    plumbing tokens are OUT - see normalize_flags), then each file of the TU's include closure length-prefixed by
    its content, in path order.  stamp_cc.py writes it beside the object; `verify` recomputes it from the tree and
    the record's own flags, so a source or an included file that moved after the compile shows up as a mismatch.
    Paths are not in the hash (a file's content is the file); the record's source/cwd fields answer whether the
    files are where the compile found them."""
    h = hashlib.sha256()
    h.update(TU_FORMAT.encode() + b"\0")
    h.update((compiler_id or "").encode() + b"\0")
    h.update((compiler or "").encode() + b"\0")
    for f in flags:
        h.update(str(f).encode("utf-8", "surrogateescape") + b"\0")
    h.update(b"\0sources\0")
    for _, content in sources:
        h.update(str(len(content)).encode() + b"\0" + content)
    return h.hexdigest()


def normalize_flags(tokens, sources, out):
    """The compile command's flags as the translation unit's semantics: response files expanded (the caller
    passes them), the source tokens and the output - the `-o` flag itself, `-oX`, and its value - out, the
    dep-file plumbing (-MD -MMD -MF -MT -MQ -MP and the -c compile action) out - what remains is -I, -D, -std,
    -arch, ... : the one list stamp_cc.py hashes with and verify re-runs the closure pass with."""
    dropped = {str(s) for s in sources} | {str(out)}
    res = []
    skip_next = False
    for t in tokens:
        if skip_next:
            skip_next = False
            continue
        if t == "-o":
            continue                          # (the flag whose value is `out` - dropped with it below)
        if t.startswith("-o") and not t.startswith("--") and len(t) > 2:
            continue                          # ("-oX": the whole token is the output)
        if t in DROP_VALUE_FLAGS:
            skip_next = True                  # ("-MF x": the value goes with it)
            continue
        if any(t.startswith(p) and len(t) > len(p) for p in DROP_VALUE_FLAGS):
            continue                          # ("-MFx": one token)
        if t in DROP_FLAGS:
            continue
        if t in dropped:
            continue
        res.append(t)
    return res


def resolve_path(p) -> Path:
    """`p` as an absolute path (a compiler's -o / source can be relative to its working directory - the build
    dir - which is the launcher's own)."""
    p = Path(str(p))
    return p if p.is_absolute() else Path.cwd() / p


def under(child: Path, parent: Path) -> bool:
    """Is `child` `parent` or inside it (both resolved: a symlinked checkout path and the path the compiler saw
    are the same place)?"""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


# ---------------------------------------------------------------- the closure pass

def parse_dep_file(text: str, cwd: Path) -> list:
    """The dependency names of one `-MMD` dep file: continuations joined, the target (up to the first ": " - a
    Windows drive's colon is not one) dropped, entries unescaped and resolved against the pass's working dir."""
    text = text.replace("\\\n", " ")
    m = re.search(r":\s", text)
    if m:
        text = text[m.end():]
    deps = []
    for tok in text.split():
        tok = tok.replace("\\ ", " ").replace("\\:", ":").replace('"\\"', '"').replace('\\"', '"')
        if not tok or tok.startswith("$"):
            continue
        p = Path(str(tok))
        if not p.is_absolute():
            p = Path(cwd) / p        # (the compiler wrote them relative to ITS cwd - not this process's)
        if p not in deps:
            deps.append(p)
    return deps


def _dep_pass(compiler: str, flags, s, tmp, cwd, passthrough: bool):
    """One closure pass: the compiler preprocessing the source with its own depfile mechanism.  Direct:
    `-E -MMD -MF <tmp>`.  `passthrough`: the dep options go through the compiler's host-driver pass-through
    (`-Xcompiler=-MMD -Xcompiler=-MF,<tmp>` - nvcc, hipcc, clang), for the compilers that refuse -MMD under -E
    (nvcc 12.0: "'-MD'/'-MMD' is not supported when '-E' is also specified")."""
    if passthrough:
        cmd = [compiler, "-E", *flags, "-Xcompiler=-MMD", f"-Xcompiler=-MF,{tmp}", str(s)]
    else:
        cmd = [compiler, "-E", "-MMD", "-MF", tmp, *flags, str(s)]
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, timeout=900)


def dep_closure(compiler: str, flags, sources, cwd=".") -> list | None:
    """The include closure of a translation unit, computed by the COMPILER itself (`-E -MMD -MF <tmp>` per
    source, the entries unioned, sorted): the build system's depfile is what BLD-5 exists to distrust (12-15: it
    missed an included .cu), so the record's closure comes from the compiler's own preprocessor.  System headers
    are out (-MMD, not -MD).  A compiler that refuses -MMD under -E (nvcc 12.0 does - the closure pass of every
    .cu TU then fell to the source-alone fallback, "would not preprocess it" in stamp_cc, and the included files
    stayed out of the hash) gets the pass once more with the dep options through its host-driver pass-through
    (-Xcompiler), the same mechanism.  None when both passes fail or a source will not preprocess - the record
    then covers the source alone, the fallback verify takes too, so the two agree."""
    closure = []
    for s in sources:
        try:
            with tempfile.NamedTemporaryFile(dir=str(cwd), prefix=".sagdeps", suffix=".tmp", delete=False) as tf:
                tmp = tf.name
        except OSError:
            return None
        try:
            p = _dep_pass(compiler, flags, s, tmp, cwd, False)
            if p.returncode != 0:
                p = _dep_pass(compiler, flags, s, tmp, cwd, True)
            if p.returncode != 0:
                return None
            try:
                deps = parse_dep_file(Path(tmp).read_text(encoding="utf-8", errors="surrogateescape"), Path(cwd))
            except OSError:
                return None
            if not deps:
                return None              # (no dep file written: the compiler did not run the mechanism - the
            #                              source-alone fallback below, the one verify takes too)
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            return None
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        for d in deps:
            if d not in closure:
                closure.append(d)
    return sorted(closure)


# ---------------------------------------------------------------- sidecar

def sidecar_path(object_path) -> Path:
    return Path(str(object_path) + SIDE_SUFFIX)


def write_sidecar(object_path, rec: dict) -> dict:
    """The record written beside `object_path` (<object>.sagstamp).  The returned dict (what was written)."""
    op = resolve_path(object_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.with_name(op.name + SIDE_SUFFIX).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def read_sidecar(object_path) -> dict | None:
    """The record beside an object, or None when there is none / it cannot be read (an object without one is
    unstamped: verify counts it, it does not refuse on it)."""
    try:
        rec = json.loads(sidecar_path(object_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("tu_hash") else None


# ---------------------------------------------------------------- manifest

def manifest_path(binary) -> Path:
    return Path(str(binary) + MANIFEST_SUFFIX)


def write_manifest(binary, rec: dict) -> dict:
    """The link manifest written beside the linked binary (<binary>.sagmanifest.json).  The returned dict."""
    bp = resolve_path(binary)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.with_name(bp.name + MANIFEST_SUFFIX).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def read_manifest(path) -> dict | None:
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and isinstance(rec.get("objects"), list) else None


def find_manifest(binary, search_dirs=()) -> Path | None:
    """The link manifest of a binary: beside it, two levels up (a dev build's folder: build/qfn/saguaro-qfn ->
    the top build/), and in the folders named (an install's build folder).  None: no record there - a binary
    built before BLD-5, or one linked without the link launcher."""
    exe = Path(str(binary))
    cands = [exe.parent / (exe.name + MANIFEST_SUFFIX), exe.parent.parent / (exe.name + MANIFEST_SUFFIX)]
    cands += [Path(d) / (exe.name + MANIFEST_SUFFIX) for d in search_dirs]
    for c in cands:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------- launcher argument parsing
# (shared by stamp_cc.py and stamp_link.py - the two launchers CMake runs; see the module docstring)

def split_launcher(argv):
    """(compiler, args, compiler_id) from a launcher invocation.  CMake's documented form carries a preamble -
    `<launcher> <link-language> <compiler-id> <compiler-version> [<frontend-id> <frontend-version>] -- <compiler>
    <args>` - and some versions invoke it without one; both are handled: everything after the first bare `--` is
    the real command, and with no `--` the first token is the command.  The compiler's id is the preamble's
    second token when there is one."""
    argv = list(argv)
    cid = ""
    if "--" in argv:
        i = argv.index("--")
        pre, real = argv[:i], argv[i + 1:]
        cid = pre[1] if len(pre) >= 2 else ""
    else:
        real = argv
    if not real:
        return None, [], cid
    return real[0], real[1:], cid


def expand_response_files(args):
    """The command's tokens with every @file argument's contents spliced in place (cl and nvcc take long command
    lines through response files; the flags - and sometimes the object's path - live there).  An unreadable file
    stays as its @token: the record is best-effort, the compile is not."""
    out = []
    for a in args:
        if a.startswith("@") and len(a) > 1:
            try:
                text = Path(a[1:]).read_text(encoding="utf-8", errors="replace")
            except OSError:
                out.append(a)
                continue
            for line in text.splitlines():
                line = line.strip()
                if line:
                    out.extend(shlex.split(line, posix=False))
        else:
            out.append(a)
    return out


def find_output(tokens):
    """The file a COMPILE command writes: `-o X` / `-oX` (gcc, clang, nvcc and the link drivers) or `/FoX`
    (cl's object).  None when the command names none - then there is no object to hang a record on."""
    for i, t in enumerate(tokens):
        if t == "-o" and i + 1 < len(tokens):
            return tokens[i + 1]
        if t.startswith("-o") and not t.startswith("--") and len(t) > 2:
            return t[2:]
        if os.name == "nt" and t.startswith("/Fo") and len(t) > 3:
            return t[3:]
    return None


def find_link_output(tokens):
    """The file a LINK command writes: `-o X` / `-oX` (the link drivers), `/Fe:X` `/Fefile` or `/OUT:X` (cl's
    linker).  None when the command names none."""
    for i, t in enumerate(tokens):
        if t == "-o" and i + 1 < len(tokens):
            return tokens[i + 1]
        if t.startswith("-o") and not t.startswith("--") and len(t) > 2:
            return t[2:]
        if os.name == "nt":
            if t.startswith("/Fe:") and len(t) > 4:
                return t[4:]
            if t.startswith("/Fe") and len(t) > 3 and t[3] != ":":
                return t[3:]
            for pre in ("/OUT:", "/out:"):
                if t.lower().startswith(pre.lower()) and len(t) > len(pre):
                    return t[len(pre):]
    return None


def find_sources(tokens):
    """The source files a compile command names: every non-flag token with a source extension, the values of
    value-taking flags (-o, -MF, ...) skipped.  One in practice (CMake compiles one TU per invocation); all are
    kept, in order - the closure covers every one."""
    out = []
    skip_next = False
    for i, t in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if t in VALUE_FLAGS and i + 1 < len(tokens):
            skip_next = True
            continue
        if t.startswith("-"):
            continue
        if os.name == "nt" and t.startswith("/") and not t[1:2].isdigit():
            continue                       # cl's /I, /D ... (a POSIX path starts with / too - only gate on nt)
        if Path(t).suffix.lower() in SOURCE_EXTS:
            out.append(t)
    return out


def archive_member_names(archive) -> list | None:
    """The member objects of a static archive (`ar t`, or llvm-ar where ar cannot read it - a Windows .lib), or
    None when no tool can open it (the archive then stays opaque in the manifest: its members cannot be checked)."""
    for tool in ("ar", "llvm-ar"):
        exe = shutil.which(tool)
        if exe is None:
            continue
        try:
            p = subprocess.run([exe, "t", str(archive)], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if p.returncode == 0:
            return [m.strip() for m in p.stdout.splitlines() if m.strip()]
    return None


def object_index(root) -> dict:
    """{object file name: [paths]} under `root` - how a link's archive members (named bare by `ar t`) are found
    back in the build dir.  One walk per link, not per member."""
    index: dict = {}
    root = Path(root)
    for p in root.rglob("*"):
        try:
            if p.is_file() and p.suffix.lower() in OBJ_EXTS:
                index.setdefault(p.name, []).append(p)
        except OSError:
            continue
    return index


# ---------------------------------------------------------------- verify

def verify_manifest(path, root=".") -> tuple:
    """(`verdict`, stale, notes) for the link manifest at `path`, checking its objects against `root`'s tree:
      ("fresh", [], notes)      - every stamped object's source is the one its record was built from;
      ("stale", [item, ...], notes) - an object does not match: item = {object, source, reason} (the reasons:
                                 "compiled from different source or flags", "source gone", "include gone", ...);
      ("unproven", [], notes)   - the manifest stamps nothing (every object unstamped): the binary cannot be
                                 shown to be fresh - or its stamping is broken;
      ("unreadable", [], notes) - the manifest cannot be read.
    Objects compiled from OUTSIDE the tree (a third-party checkout) are counted in notes and not checked; objects
    with no record (unstamped) are counted the same way - verify refuses a MISMATCH, and says what it could not
    check.  Each stamped object is re-hashed the way stamp_cc.py hashed it: the compiler's closure pass over the
    source as it is now (the record's own flags, compiler and working dir), or the source alone when the pass
    cannot run - the launcher's fallback, so the two sides agree."""
    rec = read_manifest(path)
    if rec is None:
        return ("unreadable", [], [f"{path}: not a readable {MANIFEST_FORMAT} manifest"])
    root = Path(root)
    stale = []
    checked = unstamped = outside = 0
    for e in rec.get("objects") or []:
        if not isinstance(e, dict) or e.get("state") != "stamped":
            unstamped += 1
            continue
        obj = str(e.get("object") or "?")
        srcs = e.get("sources") or ([e["source"]] if e.get("source") else [])
        srcs = [str(s) for s in srcs if s]
        if not srcs:
            stale.append({"object": obj, "source": None, "reason": "no source recorded"})
            continue
        if not under(Path(srcs[0]), root):
            outside += 1
            continue
        missing = [s for s in srcs if not Path(s).is_file()]
        if missing:
            stale.append({"object": obj, "source": missing[0], "reason": "source gone"})
            continue
        flags = e.get("flags") or []
        compiler = str(e.get("compiler") or "")
        cid = str(e.get("compiler_id") or "")
        closure = dep_closure(compiler, flags, srcs, cwd=e.get("cwd") or str(root))
        fallback = closure is None
        closure = closure or srcs
        gone = [p for p in closure if not Path(p).is_file()]
        if gone:
            stale.append({"object": obj, "source": srcs[0], "reason": f"include gone: {gone[0]}"})
            continue
        try:
            content = [(p, Path(p).read_bytes()) for p in closure]
        except OSError as err:
            stale.append({"object": obj, "source": srcs[0],
                          "reason": f"closure file unreadable ({err.strerror or err})"})
            continue
        checked += 1
        want = tu_hash(content, flags, compiler, cid)
        got = str(e.get("tu_hash") or "")
        if want != got:
            stale.append({"object": obj, "source": srcs[0],
                          "reason": f"compiled from different source or flags ({got[:12]}... in the binary, "
                                    f"{want[:12]}... in the tree)" + (" [source alone - no closure pass]" if fallback else "")})
    notes = []
    if unstamped:
        notes.append(f"{unstamped} object(s) in the manifest carry no stamp (unstamped build or third party)")
    if outside:
        notes.append(f"{outside} object(s) compiled from outside the tree (not checked)")
    for a in rec.get("archives") or []:
        if isinstance(a, dict) and a.get("state") == "opaque":
            notes.append(f"{a.get('archive')}: no tool could open this archive (members not checked)")
    if stale:
        return ("stale", stale, notes)
    if checked == 0:
        return ("unproven", [], notes)
    return ("fresh", [], notes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="per-object freshness (SPEC BLD-5): refuse a binary whose objects "
                                             "are not the ones the tree compiles")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="recompute every object in a binary's link manifest from the tree")
    v.add_argument("binary", help="the engine binary to verify")
    v.add_argument("--root", default=".", help="the tree's root (default: here)")
    v.add_argument("--manifest", help="verify this manifest instead of the one beside the binary")
    a = ap.parse_args(argv)
    mpath = Path(a.manifest) if a.manifest else find_manifest(a.binary)
    if mpath is None:
        print(f"{a.binary}: no link manifest ({MANIFEST_SUFFIX}) beside it - built before per-object freshness "
              f"(BLD-5); the tree stamp is the only answer there")
        return 3
    verdict, stale, notes = verify_manifest(mpath, a.root)
    for n in notes:
        print(f"  note: {n}")
    if verdict == "fresh":
        print(f"{a.binary}: every stamped object is the one {a.root} compiles now - fresh")
        return 0
    if verdict == "stale":
        print(f"{a.binary}: {len(stale)} object(s) are NOT this tree's:")
        for s in stale:
            print(f"  {s['object']}: {s['reason']}" + (f" (source {s['source']})" if s.get("source") else ""))
        return 1
    if verdict == "unreadable":
        print(f"{a.binary}: {notes[0] if notes else 'the manifest cannot be read'}")
        return 2
    print(f"{a.binary}: the manifest stamps no object - the binary cannot be shown to be fresh")
    return 2


if __name__ == "__main__":
    sys.exit(main())