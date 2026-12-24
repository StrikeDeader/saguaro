#!/usr/bin/env python3
"""tools/saguaro/rename_folders.py - the header folders carry our name.

    python3 tools/saguaro/rename_folders.py            # move the folders, rewrite every path that names them
    python3 tools/saguaro/rename_folders.py --check    # exit 1 while a tracked file still names an old folder

include/maya -> include/saguaro; engines/qfn/{,metal/}include/strata -> .../saguaro_qfn.  Two names, not one: 67 headers exist in
both trees with different contents, and the QFN build searches both include roots.  Paths only: namespaces, the pack
format's names and tools/strata/ stay.  Idempotent: a branch on the old names runs it once before it merges.
wire/schema.toml names a header, and its hash is in the generated codecs and the replay fixture: those are generated
again at the end, so the run needs Python 3.11 (tomllib).  Exit 2, nothing changed: a file waits at both places.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOVES = (("include/maya", "include/saguaro"),
         ("engines/qfn/include/strata", "engines/qfn/include/saguaro_qfn"),
         ("engines/qfn/metal/include/strata", "engines/qfn/metal/include/saguaro_qfn"))
SUBS = ("artifact|conv|core|exec|gpu|hip_compat|kernels|mem|model|ngram|obs|plan|platform|prefill|program|sched|serve|spec|"
        "sycl_compat|turbo")
PRE = r"(?:\b|(?<=[-/]I))"                              # (a word's start, or a compiler's -Iinclude/...)
RULES = ((re.compile(PRE + r"include/maya\b"), "include/saguaro"),
         (re.compile(PRE + r"include/strata\b"), "include/saguaro_qfn"),
         (re.compile(rf"(?<![\w/.-])maya/(?=(?:{SUBS})/|\w+\.(?:h|hpp|cuh|inc)\b)"), "saguaro/"),
         (re.compile(rf"(?<![\w/.-])strata/(?=(?:{SUBS})/|\w+\.(?:h|hpp|cuh|inc)\b)"), "saguaro_qfn/"),
         (re.compile(r'("include" */ *)"maya"'), r'\1"saguaro"'),
         (re.compile(r'("include" */ *)"strata"'), r'\1"saguaro_qfn"'),
         (re.compile(r'"strata/(?=%s|\{)'), '"saguaro_qfn/'), (re.compile(r'"maya/(?=%s|\{)'), '"saguaro/'),
         # (engines/qfn/metal/tools/gen_stubs.py joins the folder's name onto the include root)
         (re.compile(r'(os\.path\.join\((?:a\[2:\]|root), )"strata"'), r'\1"saguaro_qfn"'))
# history, notices, and the files that must name the old folders
SKIP = re.compile(r"^(CHANGELOG\.md|NOTICE.*|LICENSE.*|third_party/.*|docs/research/.*|docs/history/.*|"
                  r"docs/dev/.*(TRIAGE|INTAKE|HISTORY).*|tools/saguaro/rename_.*|tools/test_rename_.*|tools/test_update_.*|"
                  # ... records: texts that quote commits, upstream's paths or the old names themselves
                  r"docs/triage/.*|INT-136-LIST\.md|docs/design/arch14/legacy-names\.md|"
                  # ... and pack tools (saguaro.py's QFN_PACK_TOOLS / QFN_DRAFTER_TOOLS): a pack records the hash of
                  # their source, so a comment changed in one builds every user's QFN pack or drafter again
                  r"engines/qfn/tools/(iq_pack|strata_tokenizer|qfn_gguf_reader)\.py|tools/mtp_(from_gguf|rt)\.py)$")
# the update's stale top-level include/strata, and headers in upstream's own tree: their real names
KEEP_LINE = re.compile(r"untracked|leftover|Strata's include/strata|; its include/strata", re.I)
INCLUDE = re.compile(r"\s*#\s*(include|import)\s*[\"<]")   # (never kept: a comment beside an include says anything)
WIRE = ("tools/wire/gen.py", "tools/wire/record_replay.py")


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout


def rewrite(text):
    out = []
    for line in text.splitlines(keepends=True):
        if INCLUDE.match(line) or not KEEP_LINE.search(line):
            for rx, new in RULES:
                line = rx.sub(new, line)
        out.append(line)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    left = [old for old, _ in MOVES if git("ls-files", old).strip()]
    if not check:
        if sys.version_info < (3, 11):
            print("rename_folders: needs Python 3.11 or newer (tools/wire/gen.py reads TOML); nothing changed")
            return 2
        moves = [(f, new + f[len(old):]) for old, new in MOVES
                 for f in dict.fromkeys(git("ls-files", "-z", old).split("\0")) if f]
        bad = [f"{f}: {to} exists too" for f, to in moves if os.path.lexists(ROOT / to)] + \
              [f"{f}: tracked, but not in the folder" for f, _ in moves if not os.path.lexists(ROOT / f)] + \
              [f"{f}: unmerged" for f in dict.fromkeys(git("diff", "--name-only", "--diff-filter=U", "-z").split("\0")) if f]
        if bad:
            print("rename_folders: nothing changed - settle these first:", *bad, sep="\n  ")
            return 2
        for f, to in moves:
            (ROOT / to).parent.mkdir(parents=True, exist_ok=True)
            git("mv", f, to)
        for old, _ in MOVES:                             # (git leaves the empty folders; a stray file stays, and is named)
            for d, _, files in os.walk(ROOT / old, topdown=False):
                for f in files:
                    print("untracked file left in an old folder:", os.path.relpath(os.path.join(d, f), ROOT))
                if not os.listdir(d):
                    os.rmdir(d)
    names = []
    for f in git("ls-files", "-z").split("\0"):
        p = ROOT / f
        if not f or SKIP.match(f) or p.is_symlink() or not p.is_file():
            continue
        try:
            text = p.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        new = rewrite(text)
        if new != text:
            names.append(f)
            if not check:
                p.write_bytes(new.encode("utf-8"))
    if check:
        for f in left + names:
            print("old header folder:", f)
        return 1 if left or names else 0
    if "wire/schema.toml" in names:
        for tool in WIRE:
            subprocess.run([sys.executable, str(ROOT / tool)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(f"rename_folders: {len(names)} files rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main())
