#!/usr/bin/env python3
"""tools/check_bash32.py - the card scripts must run under bash 3.2: no bash-4-only syntax in them.

The Mac ships bash 3.2 (/bin/bash, GPLv2's last release - 3.2 was 2007 and Apple will not move it), and the
Mac runs the card scripts: the release gate's steps (tools/gate's g2/g4 call them with ["bash", path, ...])
and the card tests themselves (tools/card_tests/*.sh, tools/card_tests/harness/).  A bash-4 feature in one
of them is a line that never runs there: it fails at parse time or, worse, half-runs (bash 3.2 reads `declare
-A` as a plain declaration and the script carries on with an empty "array").  The two that were owed (g3-
baseline-tag-build's observation): ik2_kv_start.sh's `declare -A` and lost_read.sh's `mapfile` - both rewritten
to bash 3.2-safe forms (scalars keyed by the loop's first/last context; lines into an array by index, the
pattern layer_pause.sh already carried).

    python3 tools/check_bash32.py [repo]     # exit 1 and the file:line of each offender

The scan set is every .sh under tools/card_tests/ (top level and harness/): the scripts the gate and the card
tests run.  The gate's own Python carries no inline shell (its subprocess calls are list argv), so its shell
blocks ARE these scripts.  The tree's other .sh files (tools/ci/, tools/ik2/, tools/qfn/, tools/maya_quant/,
tools/ds4/) are out of the set: they run on the Linux CI runners and the card boxes, never on the Mac.

The rules (line by line; a whole-line comment - the first non-blank character a `#` - is out; a shape
inside a heredoc's program or an inline comment after code still reads as code, the known limit the house
greps carry):

  R1  `declare` / `local` / `typeset` with an -A flag (associative arrays, bash 4.0), an -n flag (namerefs,
      bash 4.3) or a -g flag (globals from a function, bash 4.2); -a (indexed) and the rest are 3.2-safe;
  R2  case modification `${name,,` / `${name^^` / `${name,p` / `${name^p` (bash 4.0);
  R3  `mapfile` / `readarray` (bash 4.0) - the by-index `while IFS= read -r` loop is the 3.2 form;
  R4  `&>` / `&>>` (redirect both streams, bash 4.0) and `|&` (pipe both, bash 4.0); `2>&1` is not one;
  R5  `coproc` (bash 4.0), `shopt -s globstar` (bash 4.0), `wait -n` (bash 4.3);
  R6  `$EPOCHREALTIME` / `$EPOCHSECONDS` (bash 5.0), `$BASHPID` (bash 4.0);
  R7  a negative array index `${name[-1]}` (bash 4.3) and `${name@Q}`-style transforms (bash 4.4+);
  R8  `[[ -v name ]]` (bash 4.3).

No shell runs, no GPU, no card time: it reads the scripts.  Exit code 0 clean, 1 an offender.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIR = "tools/card_tests"

# R1: the declare-family flags that are not in bash 3.2 (-A associative 4.0, -n nameref 4.3, -g global 4.2)
_DECLARE_RE = re.compile(r"\b(declare|local|typeset)((?:\s+-\w+)+)\b")
_BAD_FLAGS = "Ang"

_RULES = (
    ("case modification ${x,,} / ${x^^} (bash 4)",
     re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*[,\^]")),
    ("mapfile / readarray (bash 4)",
     re.compile(r"\b(mapfile|readarray)\b")),
    ("&> / &>> / |& (bash 4)",
     re.compile(r"(?<!&)&>|\|\&")),
    ("coproc (bash 4)",
     re.compile(r"\bcoproc\b")),
    ("globstar (bash 4)",
     re.compile(r"\bglobstar\b")),
    ("wait -n (bash 4.3)",
     re.compile(r"\bwait\s+-n\b")),
    ("$EPOCHREALTIME / $EPOCHSECONDS (bash 5) / $BASHPID (bash 4)",
     re.compile(r"\b(?:EPOCHREALTIME|EPOCHSECONDS|BASHPID)\b")),
    ("negative array index ${a[-1]} (bash 4.3)",
     re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\[-")),
    ("${x@Q}-style transform (bash 4.4+)",
     re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*@[A-Za-z]+\}")),
    ("[[ -v name ]] (bash 4.3)",
     re.compile(r"\[\[\s+-v\b")),
)


def _declare_offender(line: str) -> str | None:
    for m in _DECLARE_RE.finditer(line):
        flags = m.group(2).split()
        bad = sorted({c for f in flags for c in f.lstrip("-") if c in _BAD_FLAGS})
        if bad:
            what = ", ".join(f"-{c}" for c in bad)
            return (f"{m.group(1)} with {what}: not in bash 3.2 "
                    f"(-A associative 4.0, -n nameref 4.3, -g global 4.2)")
    return None


def scan_text(text: str) -> list[tuple[int, str]]:
    """The (line number, what) offenders of one script's text; a whole-line comment is no offender."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        what = _declare_offender(line)
        if what:
            found.append((n, what))
            continue
        for name, rx in _RULES:
            if rx.search(line):
                found.append((n, name))
                break
    return found


def scan(root: Path) -> tuple[list[tuple[Path, int, str]], int]:
    """Every offender under root's tools/card_tests/*.sh (top level and harness/), and the file count."""
    folder = root / SCAN_DIR
    if not folder.is_dir():
        raise SystemExit(f"{folder}: no such folder - is {root} the repository root?")
    files = sorted(folder.rglob("*.sh"))
    found = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            found.append((p, 0, f"cannot read: {e}"))
            continue
        for line, what in scan_text(text):
            found.append((p, line, what))
    return found, len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", nargs="?", default=None,
                    help="the repository root (default: this script's parent tree)")
    args = ap.parse_args()
    root = Path(args.repo) if args.repo else ROOT
    found, n_files = scan(root)
    for p, line, what in found:
        print(f"FAIL: {p}:{line}: {what}")
    bad = len(found)
    if bad:
        print(f"\n{bad} offender(s) in {n_files} file(s) scanned - bash 3.2 (the Mac's /bin/bash) stops on them: "
              f"rewrite to a 3.2-safe form (the by-index read loop for mapfile, scalars for the keyed figures).")
        return 1
    print(f"clean: no bash-4-only syntax in the {n_files} card script(s) under {SCAN_DIR}/ - they run under "
          f"bash 3.2, the Mac's /bin/bash.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
