#!/usr/bin/env python3
"""tools/lint/product_name.py - D-069 (ref/D-069.md) / PLAN-t40-support-141 item 9: a card's product name
decides nothing in the shipped code - the generation, the memory and the figures come from the driver (the
card's arch, its PCI device id, its own reported clocks and limits).  A product name (T4, T40, P40, P4, V100,
RTX, GeForce, Radeon, 9070 ...) in a comparison, an `in`, a regex or a strstr in the shipped Python / C++ /
CUDA code fails this lint.  Texts, comments, tests and tools/card_tests are free.

    python tools/lint/product_name.py [repo]      # exit 1 and the file:line of every decision by name

Python is scanned through the ast, so comments, docstrings and display text (a say/fail/warn string, a dict
label, a table entry) are not code paths and never count: a name is a decision when it sits in a regex
pattern (a re.* call's argument), a comparison (==, !=, in, not in), or a string search call
(.startswith / .endswith / .find / .rfind / .index / .rindex).  C++/CUDA is scanned as text with comments
blanked and strings kept: a name in a strstr / strcmp / strncmp / strcasestr argument, a string comparison
(==, !=) or a std::regex pattern.  Tests (*_test.cpp and friends, tests/ folders, test_*.py) and
tools/card_tests are free, as is everything under third_party/ and engines/qfn/metal/.

Matching is case-insensitive and word-bounded, so serve/quality.py's lowercase \\bp40\\b pattern counts and
"P4" does not match inside "P4000".  A pattern built at runtime from a variable (re.compile(PREFIX + tok))
is not traceable here; the literals in the expression are checked.

The allowlist (the plan: "No allowlist entry without a reason beside it"): tools/lint/product_name_allow.txt,
one entry per line, path<TAB>reason.  A missing file is an empty list; a malformed entry (no reason) is a
lint error (exit 2), never a silent pass.
"""
import argparse
import ast
import os
import re
import sys

TOKENS = (
    # the plan item 9 names
    "T4", "T40", "P40", "P4", "V100", "RTX", "GeForce", "Radeon", "9070",
    # the same families, as the tree spells them
    "T400", "T4G", "T10", "P100", "GTX", "Quadro", "Tesla", "RX", "9060", "R9700",
    "Ryzen", "Strix", "Gorgon", "A100", "H100",
)

# Python: the shipped code's folders and top-level files.  tools/ is shipped tooling; tools/card_tests and
# test_*.py are tests (free).  runtime/ and wire/ carry no Python today; listed so they stay covered.
PY_TOP = ("saguaro.py", "setup.py", "chat.py", "saguaro_version.py")
PY_DIRS = ("families", "serve", "engines", "tools", "runtime", "wire")
# C++/CUDA: the shipped code's folders.  third_party/ and engines/qfn/metal/ are vendored / another project.
CPP_DIRS = ("src", "engines", "runtime", "include")
CPP_EXTS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hh", ".hpp", ".mm", ".m")
CPP_EXEMPT_DIRS = ("engines/qfn/third_party/", "engines/qfn/metal/", "third_party/")
# never a decision by name: tests and vendored code, by folder name or file name
SKIP_DIRS = {"tests", "card_tests", "__pycache__", "node_modules", ".git", ".venv", ".python",
             "third_party", "scratch", "docs", "ref", "bench", "models", "app", "data"}
SKIP_FILE_RE = re.compile(r"(^test_.*\.py$|_test\.py$|_test\.(c|cc|cpp|cu|cuh|h|hh|hpp|mm|m)$)")

RE_FUNCS = {"search", "match", "fullmatch", "compile", "findall", "split", "sub", "subn", "finditer"}
SEARCH_METHODS = {"startswith", "endswith", "find", "rfind", "index", "rindex"}

# A token counts when it stands at a word boundary.  The lookbehind also accepts a token preceded by a
# regex word-boundary assertion (\b / \B): in a pattern like \bT4\b the character before T4 is the "b" of
# the assertion, not a word character, and the name is still the pattern's subject.
_TOKEN_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])|(?<=\\[bB]))(" + "|".join(sorted(TOKENS, key=len, reverse=True)) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE)
_STR_LIT_RE = re.compile(r"\"(?:[^\"\\\n]|\\.)*\"")


class Allow:
    """The allowlist: path<TAB>reason per line; a missing file is an empty list; no reason, no entry."""

    def __init__(self, path):
        self.entries = []
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) != 2 or not all(p.strip() for p in parts):
                    raise ValueError(
                        f"{path}:{lineno}: an entry is path<TAB>reason (the reason is what keeps it), got {line!r}")
                self.entries.append(tuple(p.strip() for p in parts))

    def covers(self, rel):
        for path, _ in self.entries:
            if rel == path or (path.endswith("/") and rel.startswith(path)):
                return True
        return False


def _tokens_in(text):
    """Every product-name token in `text`, as (matched token) tuples."""
    return [mo.group(1) for mo in _TOKEN_RE.finditer(text)]


def _scan_python(path, rel):
    """(line, token, kind) for every product name in a decision context in this Python file."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return []
    found = []

    def constants_in(node):
        """Every string constant in this expression (a pattern may be built: r"\\b" + tok)."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                yield sub

    def check(node, kind):
        for s in constants_in(node):
            for tok in _tokens_in(s.value):
                found.append((s.lineno, tok, kind))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr in RE_FUNCS
                    and isinstance(f.value, ast.Name) and f.value.id == "re"):
                for arg in node.args:          # the pattern is the first argument
                    check(arg, "regex")
            elif isinstance(f, ast.Attribute) and f.attr in SEARCH_METHODS:
                for arg in node.args:
                    check(arg, "search")
        elif isinstance(node, ast.Compare):    # ==, !=, in, not in: every string on either side
            check(node, "comparison")
    return found


def _blank_comments(text):
    """`text` with line and block comments blanked (newlines kept), strings and code intact."""
    out = list(text)
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                out[i] = out[i + 1] = " "
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                out[i] = out[i + 1] = " "
                i += 2
                continue
            if c in ("\"", "'"):
                state = "str" if c == '"' else "chr"
            i += 1
        elif state == "line":
            if c != "\n":
                out[i] = " "
            else:
                state = "code"
            i += 1
        elif state == "block":
            if c != "\n":
                out[i] = " "
            if c == "*" and nxt == "/":
                out[i + 1] = " "
                i += 2
                state = "code"
                continue
            i += 1
        else:                                   # inside a string or char literal: keep everything
            if c == "\\":
                i += 2
                continue
            if (state == "str" and c == '"') or (state == "chr" and c == "'"):
                state = "code"
            i += 1
    return "".join(out)


def _call_args(masked, open_idx):
    """The text between the parentheses that open at `open_idx` (string-aware depth counting)."""
    depth, i, n = 0, open_idx, len(masked)
    start = None
    while i < n:
        c = masked[i]
        if c in ("\"", "'"):
            q = c
            i += 1
            while i < n and masked[i] != q:
                i += 2 if masked[i] == "\\" else 1
            i += 1
            continue
        if c == "(":
            depth += 1
            if depth == 1:
                start = i + 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return masked[start:i]
        i += 1
    return masked[start:] if start is not None else ""


def _scan_cpp(path, rel):
    """(line, token, kind) for every product name in a decision context in this C/C++/CUDA file."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    masked = _blank_comments(text)
    found = []

    def note(pos, token, kind):
        found.append((text.count("\n", 0, pos) + 1, token, kind))

    # strstr / strcmp / strncmp / strcasestr and std::regex: a name in their arguments
    call_re = re.compile(r"\b(strstr|strcmp|strncmp|strcasestr)\s*\("
                         r"|\b(?:std::)?(?:w|c|u)?regex\s*(?:<[^<>]*>)?\s*\("
                         r"|\b(?:std::)?(?:w|c|u)?regex\s+[A-Za-z_]\w*\s*\(")
    for mo in call_re.finditer(masked):
        kind = "regex" if "regex" in mo.group(0) else "strstr"
        for lit in _STR_LIT_RE.findall(_call_args(masked, mo.end() - 1)):
            for tok in _tokens_in(lit):
                note(mo.start(), tok, kind)
    # string comparisons:  "name" == x  /  x != "name"
    cmp_re = re.compile(r"(\"(?:[^\"\\\n]|\\.)*\")\s*(?:==|!=)|(?:==|!=)\s*(\"(?:[^\"\\\n]|\\.)*\")")
    for mo in cmp_re.finditer(masked):
        lit = mo.group(1) or mo.group(2)
        for tok in _tokens_in(lit):
            note(mo.start(), tok, "comparison")
    return found


def _in_skip(rel_dir, fn):
    parts = rel_dir.split("/")
    if any(p in SKIP_DIRS for p in parts):
        return True
    return bool(SKIP_FILE_RE.search(fn))


def scan(root, allow):
    """Every product name in a decision context under root that is not allowlisted."""
    violations = []
    # Python
    for rel_top in PY_TOP:
        path = os.path.join(root, rel_top)
        if os.path.isfile(path) and not allow.covers(rel_top):
            for line, tok, kind in _scan_python(path, rel_top):
                violations.append((rel_top, line, tok, kind))
    for d in PY_DIRS:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            if rel_dir == ".":
                rel_dir = ""
            dirnames[:] = sorted(x for x in dirnames
                                 if x not in SKIP_DIRS and (not rel_dir or rel_dir + "/" + x + "/" not in CPP_EXEMPT_DIRS))
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                rel = fn if not rel_dir else rel_dir + "/" + fn
                if _in_skip(rel_dir, fn) or allow.covers(rel):
                    continue
                for line, tok, kind in _scan_python(os.path.join(dirpath, fn), rel):
                    violations.append((rel, line, tok, kind))
    # C++ / CUDA
    for d in CPP_DIRS:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            if rel_dir == ".":
                rel_dir = ""
            dirnames[:] = sorted(x for x in dirnames
                                 if x not in SKIP_DIRS and (not rel_dir or rel_dir + "/" + x + "/" not in CPP_EXEMPT_DIRS))
            for fn in sorted(filenames):
                if not fn.endswith(CPP_EXTS):
                    continue
                rel = fn if not rel_dir else rel_dir + "/" + fn
                if _in_skip(rel_dir, fn) or allow.covers(rel):
                    continue
                for line, tok, kind in _scan_cpp(os.path.join(dirpath, fn), rel):
                    violations.append((rel, line, tok, kind))
    return violations


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="D-069 / PLAN-t40-support-141 item 9: no card product name in a comparison, `in`, regex "
                    "or strstr in the shipped code (texts, comments, tests and tools/card_tests are free)")
    ap.add_argument("repo", nargs="?", default=None,
                    help="repo root (default: the repo this script lives in)")
    ap.add_argument("--allowlist", default=None,
                    help="the allowlist (default: tools/lint/product_name_allow.txt next to this script)")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(args.repo) if args.repo else os.path.abspath(os.path.join(here, "..", ".."))
    allow_path = args.allowlist or os.path.join(here, "product_name_allow.txt")
    try:
        allow = Allow(allow_path)
    except (ValueError, OSError) as e:
        print(f"product_name: {e}", file=sys.stderr)
        return 2
    violations = scan(root, allow)
    for rel, line, tok, kind in violations:
        print(f"{rel}:{line}: product name {tok!r} in a {kind} - D-069: the generation, the memory and the "
              f"figures come from the driver (the card's arch, its PCI id, its own reported clocks), never "
              f"from its product name (PLAN-t40-support-141 item 9; ref/D-069.md)")
    if violations:
        print(f"product_name: {len(violations)} decision(s) by a card's product name - decide by the "
              f"generation / the driver's figures, or allowlist them with a reason beside it "
              f"(tools/lint/product_name_allow.txt: path<TAB>reason)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())