#!/usr/bin/env python3
"""tools/saguaro/rename_attr_comments.py - job A4's credit-only comment conversion, scripted.

    python3 tools/saguaro/rename_attr_comments.py [--check]

The A4 conversions (ref/PLAN-maya-attribution.md's job table; Q5, Q2, Q4) as rules, over
comments and docstrings only - tokenize's COMMENT tokens and the docstrings ast finds, so
user-visible strings (A3's scope) and code are never touched:
- a citation of an upstream version becomes "(upstream <version>)", single line or wrapped
  across two comment lines ("... - upstream" / "# <version>): ..." is the wrapped shape);
- the owner prose around the quants and the repo is stripped: the project's possessive in
  front of a noun ("Project <upstream>'s [own] X" -> "X"), the repo's possessive -> "the
  repo", the Q6_K tables' possessive -> "the Q6_K ...", "the <upstream> quants' X" -> "the
  quants' X", "from a <upstream> quant beside it" -> "from a quant beside it".

Launcher + tools, tools/test_*.py included (A4's file set is "launcher, tools, tests"), and
families/ (the launcher's family descriptors, moved out of saguaro.py by P11);
src/ and serve/ wait for p7-prep-* / P11.  The rename layer spells the old names on
purpose and is skipped (this folder's rename_*.py and test_rename_upstream.py - the plan
allowlists them; rename_rules.py's SKIP_PATHS does the same for its families).  Quant ids
(Maya-L/M/S/XS/S24/S-v2), the HF repo ids and the download-source mentions beside them,
the pack/format names, the on-disk and state names and the CSS/internal names stay - ids
and data, not credits (Q2/Q4, and the plan's (d) table).

Idempotent: no rule's replacement is a rule's match.  --check writes nothing and exits 1
while any credit-only comment is left - the guard this job owes the tree (job A8's lint
enforces the wider tree-wide list, strings and data files included, after A4).  A shape
the rules do not cover is reported by --check, not guessed at.
"""
from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# the shapes A4 converted (Q5 / Q2 / Q4).  Order matters inside the citations: the wrapped
# and the parenthesised shapes before the bare one, so an existing "(upstream" or
# "upstream" in front is absorbed, never duplicated
CITATIONS = [
    (re.compile(r"upstream Maya\n#\s*v(\d+\.\d+\.\d+)'s?"), r"(upstream\n# v\1)"),
    (re.compile(r"\(upstream\n# Maya v(\d+\.\d+\.\d+)'s\)"), r"(upstream\n# v\1)"),
    (re.compile(r"\(upstream\s+Maya\s+v(\d+\.\d+\.\d+)'s\)"), r"(upstream v\1)"),
    (re.compile(r"upstream\s+Maya\s+v(\d+\.\d+\.\d+)'s?"), r"(upstream v\1)"),
    (re.compile(r"Maya\s+v(\d+\.\d+\.\d+)'s?"), r"(upstream v\1)"),
]
OWNERS = [
    (re.compile(r"Project Maya's own "), ""),
    (re.compile(r"Project Maya's "), ""),
    (re.compile(r"Maya's own repo"), "the repo"),
    (re.compile(r"Maya's repo"), "the repo"),
    (re.compile(r"Maya's Q6_K"), "the Q6_K"),
    (re.compile(r"the Maya quants' "), "the quants' "),
    (re.compile(r"from a Maya quant beside it"), "from a quant beside it"),
]
RULES = CITATIONS + OWNERS

# what --check reports: the same shapes, plus a bare project name in front of anything
# (a shape the rules do not rewrite on their own - reported, not guessed)
CHECKS = [
    re.compile(r"Project Maya"),
    re.compile(r"Maya's own repo"),
    re.compile(r"Maya's repo"),
    re.compile(r"Maya\s+(?:#\s*)?v\d+\.\d+\.\d+"),
    re.compile(r"Maya's Q6_K"),
    re.compile(r"the Maya quants' "),
    re.compile(r"a Maya quant beside"),
]

# the rename layer spells the old names on purpose (the plan allowlists it): skipped
SKIP_PREFIXES = ("tools/saguaro/rename_",)
SKIP_FILES = ("tools/test_rename_upstream.py",)


def files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    for rel in out.split("\0"):
        if not rel.endswith(".py"):
            continue
        if rel not in ("saguaro.py", "setup.py") and not rel.startswith(("tools/", "families/")):
            continue                       # src/ and serve/ wait for p7-prep-* / P11
        if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES:
            continue
        p = ROOT / rel
        if p.is_file() and not p.is_symlink():
            yield rel, p


def regions(text):
    """(start, end) character spans of the convertible text: the docstrings, and the comment
    blocks (consecutive comment lines grouped into one span, so a citation wrapped across
    two comment lines is one region).  Code and every other string are never a region."""
    offs = [0]
    for line in text.splitlines(keepends=True):
        offs.append(offs[-1] + len(line))

    def pos(row, col):
        return offs[row - 1] + col

    spans = []
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            e = body[0]
            spans.append((pos(e.lineno, e.col_offset), pos(e.end_lineno, e.end_col_offset)))
    cur = None
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type != tokenize.COMMENT:
            continue
        s, e = pos(*t.start), pos(*t.end)
        if cur is not None and t.start[0] == cur[2] + 1:
            cur[1], cur[2] = e, t.start[0]
        else:
            if cur is not None:
                spans.append((cur[0], cur[1]))
            cur = [s, e, t.start[0]]
    if cur is not None:
        spans.append((cur[0], cur[1]))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s < merged[-1][1]:
            continue
        merged.append((s, e))
    return merged


def convert(text):
    """the text with every rule applied to its convertible regions; (new text, regions changed)"""
    out, last, n = [], 0, 0
    for s, e in regions(text):
        seg = text[s:e]
        new = seg
        for rx, rep in RULES:
            new = rx.sub(rep, new)
        if new != seg:
            n += 1
        out += [text[last:s], new]
        last = e
    out.append(text[last:])
    return "".join(out), n


def leftover(text):
    """(line, match) for every CHECK hit in the convertible regions, in file order"""
    hits = []
    for s, e in regions(text):
        seg = text[s:e]
        line = text.count("\n", 0, s) + 1
        for rx in CHECKS:
            m = rx.search(seg)
            if m:
                hits.append((line, m.group(0)))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    left = 0
    for rel, p in files():
        try:
            raw = p.read_bytes()
        except OSError as e:
            print(f"{rel}: unreadable ({e})", file=sys.stderr)
            left += 1
            continue
        bom = raw.startswith(b"\xef\xbb\xbf")          # tools/pack_index.py carries one; kept as it is
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            print(f"{rel}: not utf-8 ({e})", file=sys.stderr)
            left += 1
            continue
        try:
            if a.check:
                hits = leftover(text)
                if hits:
                    left += 1
                    for line, what in hits:
                        print(f"{rel}:{line}: {what}")
            else:
                new, n = convert(text)
                if n:
                    data = new.encode("utf-8")
                    p.write_bytes(b"\xef\xbb\xbf" + data if bom else data)
                    print(f"{rel}: {n} region(s) converted")
        except (SyntaxError, tokenize.TokenError, ValueError) as e:
            print(f"{rel}: not parseable ({e})", file=sys.stderr)
            left += 1
    if a.check and left:
        sys.exit(1)


if __name__ == "__main__":
    main()