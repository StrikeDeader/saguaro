#!/usr/bin/env python3
"""tools/lint/raw_alloc.py - MEM-1 / ARCH 5.1: one component, the memory ledger, makes every device,
pinned-host, VMM and engine-owned host allocation, each with an owner tag; raw allocation calls outside
the ledger's boundary files fail the build.  This is that lint.

    python tools/lint/raw_alloc.py [repo]        # exit 1 and the file:line of every raw call

The token list is ARCH 5.1's seven (cudaMalloc, cuMemCreate, cuMemMap, hipMalloc, hipHostMalloc,
cudaHostRegister, newBuffer) plus the host family the P2 routing item names (cudaMallocHost,
cudaHostAlloc, cudaMallocManaged, hipHostRegister, hipMallocManaged).  Comments, string and char
literals are blanked before the scan, so decltype(&cuMemCreate) and resolve("cuMemCreate", ...) do
not count, and the route's own routed_cudaMalloc does not match (the lookbehind rejects a word
character before the token).  Frees are not flagged: the route pairs them through its tracked
pointers, and a raw free of someone else's pointer is a pass-through by design.

Scope: engines/ and src/ - the plan's lint fails on a raw allocation in engines/qfn, and the
allowlist is for the other engines at their P7 ports: the src/ family trees join it there, each
entry naming the P7 unit that routes the family's allocations through the ledger.  runtime/mem is
the ledger's own home ("outside mem/", ARCH 5.1) and is not scanned.

Exempt by design - the ledger's boundary, not allowlist entries (engines/qfn left the allowlist in
P2, so an entry here would contradict MEM-1's "only shrinks"):
  engines/qfn/include/saguaro_qfn/core/mem_route.hpp    the route: the one place qfn calls the raw names
  engines/qfn/include/saguaro_qfn/platform/hip_compat/  the name mapping itself (ARCH 14 / 17.1)
  engines/qfn/metal/                               the Metal project: its own backend (ARCH 17.1)
  engines/qfn/third_party/                         vendored code
  src/gpu/fake/compat/                             the fake backend's own CUDA-name surface: the
                                                   declarations and the definitions, not call sites
                                                   (the hip_compat/ reasoning, ARCH 17.1)

The expiring allowlist (MEM-1, SPEC 12-15 S-2, D-039): tools/lint/raw_alloc_allow.txt, one entry
per line, path<TAB>phase<TAB>reason, where the phase is the milestone that removes the entry.  The
list only shrinks: engines/qfn left it in P2, each other engine joins at its P7 port.  A malformed
entry is a lint error (exit 2), never a silent pass.
"""
import argparse
import os
import re
import sys

TOKENS = (
    # ARCH 5.1's seven
    "cudaMalloc", "cuMemCreate", "cuMemMap", "hipMalloc", "hipHostMalloc", "cudaHostRegister", "newBuffer",
    # the host family the P2 routing item names (PLAN-migration P2 item 4: the host pins)
    "cudaMallocHost", "cudaHostAlloc", "cudaMallocManaged", "hipHostRegister", "hipMallocManaged",
)

EXEMPT_DIRS = (
    "engines/qfn/include/saguaro_qfn/platform/hip_compat/",
    "engines/qfn/metal/",
    "engines/qfn/third_party/",
    "src/gpu/fake/compat/",
)
EXEMPT_FILES = (
    "engines/qfn/include/saguaro_qfn/core/mem_route.hpp",
)
EXTS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hh", ".hpp", ".mm", ".m")
SCAN_DIRS = ("engines", "src")

_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(sorted(TOKENS, key=len, reverse=True)) + r")\s*\(")


def code_mask(text):
    """Boolean list, one per char: True where the char is code (not inside a comment or a literal)."""
    mask = [True] * len(text)
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                mask[i] = mask[i + 1] = False
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                mask[i] = mask[i + 1] = False
                i += 2
                continue
            if c == '"':
                state = "str"
                mask[i] = False
            elif c == "'":
                state = "chr"
                mask[i] = False
            i += 1
        elif state == "line":
            mask[i] = False
            if c == "\n":
                state = "code"
            i += 1
        elif state == "block":
            mask[i] = False
            if c == "*" and nxt == "/":
                mask[i + 1] = False
                state = "code"
                i += 2
                continue
            i += 1
        elif state == "str":
            mask[i] = False
            if c == "\\":
                if i + 1 < n:
                    mask[i + 1] = False
                i += 2
                continue
            if c == '"':
                state = "code"
            elif c == "\n":          # an unterminated string: give up on it, resync at the newline
                state = "code"
            i += 1
        elif state == "chr":
            mask[i] = False
            if c == "\\":
                if i + 1 < n:
                    mask[i + 1] = False
                i += 2
                continue
            if c == "'":
                state = "code"
            elif c == "\n":
                state = "code"
            i += 1
    return mask


class Allow:
    """The expiring allowlist: path<TAB>phase<TAB>reason per line; a missing file is an empty list."""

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
                if len(parts) != 3 or not all(p.strip() for p in parts):
                    raise ValueError(
                        f"{path}:{lineno}: an entry is path<TAB>phase<TAB>reason, got {line!r}")
                self.entries.append(tuple(p.strip() for p in parts))

    def covers(self, rel):
        for path, _, _ in self.entries:
            if rel == path or (path.endswith("/") and rel.startswith(path)):
                return True
        return False


def scan(root, allow):
    """Every raw allocation call under root/engines/ and root/src/ that is not exempt and not allowlisted."""
    violations = []
    for scan_dir in SCAN_DIRS:
        base = os.path.join(root, scan_dir)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            dirnames[:] = sorted(d for d in dirnames if rel_dir + "/" + d + "/" not in EXEMPT_DIRS)
            for fn in sorted(filenames):
                if not fn.endswith(EXTS):
                    continue
                rel = fn if rel_dir == scan_dir else rel_dir + "/" + fn
                if rel in EXEMPT_FILES or allow.covers(rel):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    with open(path, encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except OSError:
                    continue
                mask = code_mask(text)
                # blank the non-code, but keep the newlines so line numbers stay true
                masked = "".join(c if m else ("\n" if c == "\n" else " ") for c, m in zip(text, mask))
                for mo in _TOKEN_RE.finditer(masked):
                    line = text.count("\n", 0, mo.start()) + 1
                    violations.append((rel, line, mo.group(1)))
    return violations


def main(argv=None):
    ap = argparse.ArgumentParser(description="MEM-1 / ARCH 5.1: no raw allocation in engines/ or src/ outside the ledger's boundary")
    ap.add_argument("repo", nargs="?", default=None,
                    help="repo root (default: the repo this script lives in)")
    ap.add_argument("--allowlist", default=None,
                    help="the expiring allowlist (default: tools/lint/raw_alloc_allow.txt next to this script)")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(args.repo) if args.repo else os.path.abspath(os.path.join(here, "..", ".."))
    allow_path = args.allowlist or os.path.join(here, "raw_alloc_allow.txt")
    try:
        allow = Allow(allow_path)
    except (ValueError, OSError) as e:
        print(f"raw_alloc: {e}", file=sys.stderr)
        return 2
    violations = scan(root, allow)
    for rel, line, tok in violations:
        print(f"{rel}:{line}: raw {tok}(...) - MEM-1: the ledger makes the allocations "
              f"(engines/qfn routes through strata::mem_route, runtime/mem is its home)")
    if violations:
        print(f"raw_alloc: {len(violations)} raw allocation call(s) under engines/ and src/ - route them "
              f"(see engines/qfn/include/saguaro_qfn/core/mem_route.hpp) or allowlist them "
              f"(tools/lint/raw_alloc_allow.txt: path<TAB>phase<TAB>reason)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())