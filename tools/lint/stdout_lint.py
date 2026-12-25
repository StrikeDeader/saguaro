#!/usr/bin/env python3
"""tools/lint/stdout_lint.py - PLAN-p1-stdout-swap item 2: the engine's stdout carries only protocol lines.

Every engine main routes its stdout through the protocol writer (include/saguaro/platform/protocol_out.hpp and
engines/qfn/include/saguaro_qfn/platform/protocol_out.hpp): at serve start the real stdout fd is dup'd for the
writer and fd 1 points at stderr, so a stray printf/puts/cout can never corrupt a protocol line.  This lint
keeps it that way: a direct write to stdout in an engine source fails it, unless the file sits on the
EXPIRING allowlist (tools/lint/stdout_allowlist.txt) - the grandfathered legacy files (benches, the Mac
engines, the CLI tools beside the engines), each entry with the file's violation count at the time and a
date after which the entry fails the lint, whether the count grew or not.  The ratchet: a file's count may
go down, never up; a file not on the list must be clean.

The test programs are the lint's own allow rule (PLAN-stdout-lint-141), not a per-file list: a unit test
(*_test.*) or a parity tool (*_parity.*) is a standalone binary the server never reads - it prints its
checks by design - so the rule allows its writes outright: no allowlist entry, no expiry, no ratchet.  The
allowlist keeps only the files that are neither test programs nor clean.

Scanned: every C/C++ source under src/, engines/qfn/src/, include/ and engines/qfn/include/ (.c .cc .cpp .cu
.cuh .h .hpp).  Counted per file: each direct stdout write below, found in code - never in a comment or a
string literal (the scanner skips both).

  printf( / vprintf(          (not snprintf/fprintf/sprintf: those name another stream or none)
  puts( / putchar(            (not fputs( - that one is checked with its stream)
  fprintf(stdout, ...)  fputs(..., stdout)  fputc(..., stdout)  fwrite(..., stdout)
  std::cout / std::wcout  (and bare cout <<)
  write(1, ...) / _write(1, ...)   (fd 1 itself)

Usage:
  python3 tools/lint/stdout_lint.py            check the tree against the allowlist (exit 1 on a failure)
  python3 tools/lint/stdout_lint.py --update   rewrite the allowlist: keep each entry's expiry, take the
                                               tree's counts now, add new files (expiry: --default-days
                                               ahead, 180 by default), drop files that went clean
  --root / --allowlist: another tree's check (the lint's own test builds synthetic ones under a temp dir)
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCANDED = ("src", os.path.join("engines", "qfn", "src"), "include", os.path.join("engines", "qfn", "include"))
EXTS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")
ALLOWLIST = os.path.join("tools", "lint", "stdout_allowlist.txt")

# The lint's own allow rule for the test programs (PLAN-stdout-lint-141): a unit test (*_test.*) or a parity
# tool (*_parity.*) prints by design - it is a standalone binary the server never reads - so its writes are
# allowed by rule, with no allowlist entry, expiry or ratchet.  The allowlist keeps the files that are
# neither test programs nor clean (the benches, the Mac engines, the CLI tools beside the engines).
TEST_PROGRAM = re.compile(r".*_(?:test|parity)\.(?:" + "|".join(e[1:] for e in EXTS) + r")$")


def is_test_program(rel: str) -> bool:
    """True for the test programs the rule allows: the basenames of the unit tests and the parity tools."""
    return TEST_PROGRAM.match(os.path.basename(rel)) is not None

# The direct writes to stdout.  The lookbehinds keep the family's other spellings out: snprintf/fprintf/sprintf/
# vsnprintf name another stream or none, fputs is checked with its stream.
HITS = [
    ("printf", r"(?<![0-9A-Za-z_])v?printf\s*\("),
    ("puts", r"(?<![0-9A-Za-z_])puts\s*\("),
    ("putchar", r"(?<![0-9A-Za-z_])putchar\s*\("),
    ("fprintf(stdout", r"\bfprintf\s*\(\s*stdout\b"),
    ("fputs(..., stdout)", r"\bfputs\s*\([^;\n]*\bstdout\b"),
    ("fputc(..., stdout)", r"\bfputc\s*\([^;\n]*\bstdout\b"),
    ("fwrite(..., stdout)", r"\bfwrite\s*\([^;\n]*\bstdout\b"),
    ("cout", r"(?<![0-9A-Za-z_])w?cout\s*(?:<<|\.|>>)"),
    ("write(1,", r"(?<![0-9A-Za-z_])_?write\s*\(\s*1\s*,"),
]

# One scan of the file: strings, char literals and comments are matched first (they consume what they hold, so a
# printf inside a comment or a string never reaches the hit groups), then the hits.  An unterminated string or
# char at a newline is not matched (the scanner carries on - valid C never gets there).
MASTER = re.compile(
    "|".join([
        r'"(?:\\.|[^"\\\n])*"',             # a string literal
        r"(?<![0-9])'(?:\\.|[^'\\\n])*'",   # a char literal (not a digit separator's: 0x0154'4f4c...)
        r"//[^\n]*",                        # a line comment
        r"/\*.*?\*/",                       # a block comment
    ] + [f"(?P<{re.sub(r'[^A-Za-z0-9]', '_', name)}>){pat}" for name, pat in HITS]),
    re.DOTALL,
)
HIT_NAMES = {m: name for name, _ in HITS for m in [re.sub(r"[^A-Za-z0-9]", "_", name)]}


def scan(text: str) -> list[tuple[int, str]]:
    """-> (line, pattern name) for every direct stdout write in code (comments and string literals skipped)."""
    hits: list[tuple[int, str]] = []
    for m in MASTER.finditer(text):
        for group, name in HIT_NAMES.items():
            if m.group(group) is not None:
                hits.append((text.count("\n", 0, m.start()) + 1, name))
                break
    return hits


def sources(root: str = ROOT) -> list[str]:
    out = []
    for top in SCANDED:
        for dirpath, dirnames, filenames in os.walk(os.path.join(root, top)):
            dirnames.sort()
            for f in sorted(filenames):
                if f.endswith(EXTS):
                    out.append(os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/"))
    return out


def read_allowlist(path: str) -> dict[str, tuple[int, dt.date, str]]:
    entries: dict[str, tuple[int, dt.date, str]] = {}
    if not os.path.exists(path):
        return entries
    with open(path) as f:
        for raw in f:
            ln = raw.split("#", 1)[0].strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 3 or not parts[2].startswith("expires:"):
                raise SystemExit(f"{ALLOWLIST}: bad entry: {raw.rstrip()}")
            entries[parts[0]] = (int(parts[1]), dt.date.fromisoformat(parts[2][len("expires:"):]), raw.rstrip())
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--update", action="store_true", help="rewrite the allowlist from the tree (keep expiries)")
    ap.add_argument("--default-days", type=int, default=180, help="a new entry's expiry (--update): days ahead")
    ap.add_argument("--root", default=ROOT, help="the tree to check (default: this script's tree)")
    ap.add_argument("--allowlist", default=None,
                    help="the allowlist to read and write (default: <root>/" + ALLOWLIST + ")")
    args = ap.parse_args()

    today = dt.date.today()
    counts: dict[str, list[tuple[int, str]]] = {}
    for rel in sources(args.root):
        with open(os.path.join(args.root, rel), errors="replace") as f:
            hits = scan(f.read())
        if hits:
            counts[rel] = hits

    allow_path = args.allowlist or os.path.join(args.root, ALLOWLIST)
    allow = read_allowlist(allow_path)

    if args.update:
        lines = [
            "# tools/lint/stdout_allowlist.txt - PLAN-p1-stdout-swap's EXPIRING allowlist (tools/lint/stdout_lint.py).",
            "#",
            "# The engine sources that write straight to stdout and are grandfathered: the benches, the Mac engines",
            "# and the CLI tools beside the engines - not the served engines' mains, which go through the protocol",
            "# writer (include/saguaro/platform/protocol_out.hpp) and must stay off this list.  The test programs are",
            "# not on it either: the lint's own allow rule (PLAN-stdout-lint-141) covers them by name - a unit test",
            "# (*_test.*) or a parity tool (*_parity.*) prints by design, so its writes need no entry.  One entry",
            "# per line:  <path> <count> expires:<YYYY-MM-DD>  # <reason>",
            "#",
            "# The ratchet: a file's count may go down, never up - a new stdout write in a listed file fails the",
            "# lint.  An expired entry fails the lint whether the count grew or not: migrate the file to the",
            "# protocol writer (or to stderr) and drop the entry, or --update rewrites the counts and keeps the",
            "# expiries.  Regenerate with:  python3 tools/lint/stdout_lint.py --update",
            "",
        ]
        default_expiry = today + dt.timedelta(days=args.default_days)
        for rel in sorted(counts):
            if is_test_program(rel):
                continue   # (the rule allows it - no entry, PLAN-stdout-lint-141)
            n = len(counts[rel])
            if rel in allow:
                old_n, expiry, _ = allow[rel]
                reason = ""
            else:
                expiry = default_expiry
                reason = "  # (legacy: not yet migrated; expires - then migrate it or renew the entry)"
            lines.append(f"{rel} {n} expires:{expiry.isoformat()}{reason}")
        with open(allow_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        listed = [r for r in counts if not is_test_program(r)]
        print(f"{allow_path}: written - {len(listed)} files, {sum(len(counts[r]) for r in listed)} writes")
        return 0

    tests = {rel: hits for rel, hits in counts.items() if is_test_program(rel)}
    rest = {rel: hits for rel, hits in counts.items() if not is_test_program(rel)}

    failures = 0
    for rel in sorted(rest):
        hits = rest[rel]
        n = len(hits)
        if rel not in allow:
            where = ", ".join(f"{ln} ({name})" for ln, name in hits[:6])
            more = f" (+{n - 6} more)" if n > 6 else ""
            print(f"FAIL {rel}: {n} direct stdout write(s), not on the allowlist: {where}{more}")
            print("     the engine's stdout carries only protocol lines - write through the protocol writer")
            print("     (protocol_out.hpp), to stderr, or add the file to tools/lint/stdout_allowlist.txt with an expiry")
            failures += 1
            continue
        old_n, expiry, _ = allow[rel]
        if today > expiry:
            print(f"FAIL {rel}: allowlist entry expired {expiry.isoformat()} ({n} write(s) still there) - migrate the file")
            failures += 1
        elif n > old_n:
            print(f"FAIL {rel}: {n} direct stdout writes, the allowlist allows {old_n} - a new one since")
            failures += 1
    for rel in sorted(allow):
        if rel not in counts:
            print(f"NOTE {rel}: clean now - drop its allowlist entry (or run --update)")
    if failures:
        print(f"stdout_lint: {failures} failure(s)")
        return 1
    print(f"stdout_lint: ok - {len(rest)} allowlisted file(s), "
          f"{sum(len(v) for v in rest.values())} grandfathered write(s), no new ones; "
          f"{len(tests)} test program(s) allowed by rule, "
          f"{sum(len(v) for v in tests.values())} write(s) there")
    return 0


if __name__ == "__main__":
    sys.exit(main())