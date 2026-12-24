#!/usr/bin/env python3
r"""tools/lint/hex_escape_lint.py - GitHub #35: no C hex escape in our sources swallows the character after it.

A C hex escape takes every hex digit that follows it.  "\x01B" is therefore the ONE byte 0x1B, not 0x01 then 'B',
and "\x01BGENI " is "\x1BGENI " - which is how adm_multi_run's two tests for a picture admission's queued line
never matched, and a picture prompt came to be read through the queued pieces beside the slots, without its
embeddings, its positions or its keys (the model called a red picture "majoritairement blanche").  The fix splits
the literal, as "\x02" "BGEN " already is; this lint keeps the class out of the sources.

What it fails on: inside a string or a character literal, a "\x" escape whose run of hex digits is longer than two
- UNLESS the run's value is greater than 0xFF and the literal ends right after the run.  Both halves of that
exception matter: a run above 0xFF cannot be a swallowed byte (two digits would not have reached it), and a
literal that ends there is a whole code point written out (an emoji, a CJK character) rather than the start of
some text the escape ate into.  A run of two or fewer digits is never an offender, and neither is anything in a
comment - the sources do quote the broken literal in prose, and prose is not compiled.

Python is NOT scanned: its \x escape is fixed at two digits, so the trap does not exist there.

The scan is over the C-family sources the engines and the tools compile (every .c/.cc/.cpp/.cxx/.h/.hh/.hpp/.hxx/
.c/.cuh/.m/.mm outside third_party/, the build folders, scratch/ and the caches).  No GPU, no engine: it reads the
sources.  Its tests are tools/test_hex_escape_lint.py.

    python tools/lint/hex_escape_lint.py [repo]      # exit 1 and file:line:col of each offender
"""
from __future__ import annotations

import bisect
import os
import sys
from pathlib import Path

EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".m", ".mm"}
SKIP_DIRS = {".git", "third_party", "build", "scratch", "node_modules", ".venv", "__pycache__", "_deps"}
HEX = set("0123456789abcdefABCDEF")


def _positions(text: str):
    """The offset of every line start, for the (line, column) a reported offset lands on."""
    starts = [0]
    for i, c in enumerate(text):
        if c == "\n":
            starts.append(i + 1)
    return starts


def scan_text(text: str) -> list[tuple[int, int, str]]:
    """The offenders in one file's text: (line, column, the escape as written), 1-based line and column.

    A hand-rolled walk rather than a regex: the escape only counts inside a string or a character literal, and
    the comments that quote the broken literal must not be scanned.  A raw string (R"(...)") is taken as written -
    no escape is read in one - and an unterminated literal ends the file, as the compiler's would.
    """
    starts = _positions(text)
    out: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(i + 2, n)
            continue
        if c == "R" and i + 1 < n and text[i + 1] == '"':   # a raw string: its delimiters, then its body as written
            j = i + 2
            delim = ""
            while j < n and text[j] != "(":
                delim += text[j]
                j += 1
            close = ")" + delim + '"'
            j += 1
            k = text.find(close, j)
            if k < 0:
                break
            i = k + len(close)
            continue
        if c == '"' or c == "'":
            quote = c
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    if text.startswith("\\x", i):
                        esc_at = i
                        j = i + 2
                        while j < n and text[j] in HEX:
                            j += 1
                        run = text[i + 2 : j]
                        after = text[j] if j < n else ""
                        # a run of more than two digits, unless it is a whole code point above a byte and the
                        # literal ends right there
                        if len(run) > 2 and (int(run, 16) <= 0xFF or after.isalnum()):
                            at = bisect.bisect_right(starts, esc_at) - 1
                            out.append((at + 1, esc_at - starts[at] + 1, "\\x" + run))
                        i = j
                        continue
                    i += 2
                    continue
                if text[i] == "\n":   # an unterminated literal: the compiler's error, not ours to report twice
                    return out
                i += 1
            i += 1
            continue
        i += 1
    return out


def scan(root: Path) -> list[str]:
    lines: list[str] = []
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() not in EXTS:
                continue
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            if b"\\x" not in raw:   # (the walk below is per character: a file with no escape never reaches it)
                continue
            text = raw.decode("utf-8", errors="replace")
            for line, col, esc in scan_text(text):
                lines.append(f"{p.relative_to(root)}:{line}:{col}: {esc} swallows the hex digit(s) after it - "
                             f'split the literal ("\\x01" "BGENI ") unless a wide code point was meant')
    return lines


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path.cwd()
    hits = scan(root)
    for h in hits:
        print(h)
    if hits:
        print(f"hex_escape_lint: {len(hits)} offender(s)")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))