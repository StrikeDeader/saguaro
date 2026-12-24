"""tools/lint/no_include_source.py - BLD-4 (SPEC S-18, D-039, DECIDED 12-15): per-model kernel instantiation never
`#include`s a source file.  One source is compiled once per variant with its compile definitions (ARCH 13.1's
saguaro_kernel_variants()), so no wrapper .cu exists and the compiler's depfile is complete by construction; a
translation unit that #include"s another .cu/.cpp/.c file drags the whole file into one object and the build system
cannot see the dependency.

    python tools/lint/no_include_source.py [repo]      # exit 1 and the file:line of each offender

The scanned set is the engine sources - engines/, src/, include/ and tests/ - and every source file among them
(.c, .cc, .cpp, .cxx, .cu, .cuh, .h, .hh, .hpp, .hxx, .inl, .inc, .mm, .metal; build / third_party / cache dirs
skipped) is read for an `#include` of a file ending .cu / .cpp / .c (the plan's three; ARCH 13.1 adds .cc / .mm -
all five are checked; the tree's offenders are the same set either way).  Comments are dropped first, so a
commented-out include is not an offender; an #include inside #if 0 still is (the rule is about the source's shape,
not about one configuration's compile).

The allowlist (ALLOWLIST below) lists today's cases until BLD-4's P1 work replaces them: the five test files that
compile an engine source directly (SPEC BLD-4's four plus tests/ds4_attn_v7t4_test.cu, the same case added
upstream in #369 on 2026-10-22, before the 12-15 decision).  The eleven *_qwen4.cu geometry wrappers, the two
CPU-lane rows (src/kernels/cpu/iq2v_rows_z.cpp, iq3v_rows_z.cpp) and mmq_nvfp4_w4a4.cu's quantize.cu left the
list when p1-kernel-variants (saguaro_kernel_variants(), PLAN-migration P1 item 10) deleted or replaced them -
the allowlist only shrinks, and a fix that lands takes its entries with it.  Each
entry is file -> (reason, expiry phase): an entry whose phase is earlier than CURRENT_PHASE has expired - the lint
fails on it until the entry is removed (the fix landed, or the file goes), and an entry whose file no longer
#includes a source is dead weight to remove.  The allowlist may only shrink: an entry may be removed but never
added, and an entry's expiry may only move earlier - the shrink check reads this tool's first git commit (see
allowlist_growth below; tools/test_no_include_source.py tests both against it).

CURRENT_PHASE is "P1" (PLAN-migration's phases, P0..P11): bump it when the phase advances - every entry expiring
before the new phase then fails the lint, which is what "the tests expire at the P1 exit" means in force.  No GPU,
no compiler: it reads the sources.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

# PLAN-migration's phases, in order; an entry expires when the current phase passes the phase it names
PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11")
CURRENT_PHASE = "P1"

SCAN_ROOTS = ("engines", "src", "include", "tests")
SKIP_DIRS = {".git", "build", "third_party", "__pycache__", "node_modules", ".venv"}
# the files read for an #include: every hand-written source extension under SCAN_ROOTS (.py / .txt / .cmake / data
# files and the configure_file templates (.in) are not engine sources; the one .cu.in's include names a .cuh)
SOURCE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx", ".inl", ".inc", ".mm",
               ".metal"}
# what an #include may not name: the plan's .cu / .cpp / .c, plus ARCH 13.1's .cc / .mm
SOURCE_INCLUDE_EXTS = {".cu", ".cpp", ".cc", ".c", ".mm"}

INCLUDE_RE = re.compile(r"""^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[">]""")
# strings / char literals kept, // and /* */ comments dropped (block comments leave their newlines, so the line
# numbers survive); the leftmost match wins, so a "//" or "/*" inside a string is consumed by the string first
_STRIP_RE = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)

# -------------------------------------------------------------------------------------------- the allowlist
# the tests that compile an engine source directly to test it; SPEC BLD-4: they expire at the P1 exit
_TEST_WHY = ("the test compiles an engine source directly to test it; SPEC BLD-4: test includes expire at the "
             "P1 exit - the test goes through the built library or a header instead")

# file -> (why it is here, the phase it expires at).  May only shrink: entries leave, never join; expiries only
# move earlier (allowlist_growth checks this against the tool's first git commit).
ALLOWLIST = {
    # (the 11 qwen4 geometry wrappers, the two CPU-lane rows and mmq_nvfp4_w4a4.cu left this list when
    #  p1-kernel-variants - saguaro_kernel_variants(), PLAN-migration P1 item 10 - deleted or replaced them)
    # the test files that compile an engine source directly (SPEC BLD-4's four, plus the fifth below)
    "tests/ds4_attn_mma_test.cu": (_TEST_WHY, "P1"),
    "tests/ds4_attn_v7t4_test.cu": (_TEST_WHY + " The fifth such file: added upstream in #369 (2026-10-22), before "
                                    "the 12-15 decision; SPEC BLD-4's four-file list missed it.", "P1"),
    "tests/metal/prefix_test.cpp": (_TEST_WHY, "P1"),
    "engines/qfn/metal/tests/expert_parity.cpp": (_TEST_WHY, "P1"),
    "engines/qfn/src/kernels/cuda/qsa_scores_gfx1100_test.cu": (_TEST_WHY, "P1"),
}


# -------------------------------------------------------------------------------------------- the reading
def strip_comments(text: str) -> str:
    """text with its // and /* */ comments removed and its string / char literals kept, block comments' newlines
    kept so the line numbers survive (check_pre75's strip_comments_and_strings blanks the strings too; this lint
    must read an #include's own target)."""
    def keep(m: re.Match) -> str:
        s = m.group(0)
        return s if s[0] in "\"'" else "\n" * s.count("\n")
    return _STRIP_RE.sub(keep, text)


def source_files(root: Path) -> dict:
    """{rel path: text} of every source file under SCAN_ROOTS (build / third_party / cache dirs skipped)."""
    out = {}
    for scan in SCAN_ROOTS:
        top = root / scan
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() not in SOURCE_EXTS:
                    continue
                out[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
    return out


def find_source_includes(root: Path) -> list:
    """(rel file, line, included path) for every #include of a .cu/.cpp/.c/.cc/.mm file in the engine sources -
    the offenders before the allowlist is applied."""
    found = []
    for rel, text in sorted(source_files(root).items()):
        for no, line in enumerate(strip_comments(text).split("\n"), 1):
            m = INCLUDE_RE.match(line)
            if m and Path(m.group(1)).suffix.lower() in SOURCE_INCLUDE_EXTS:
                found.append((rel, no, m.group(1)))
    return found


def stale_entries(root: Path) -> list:
    """allowlist entries whose file is gone or no longer #includes a source file - dead weight; a fix that lands
    takes its entry with it (tools/test_no_include_source.py fails on these)."""
    live = {rel for rel, _no, _target in find_source_includes(root)}
    return [rel for rel in sorted(ALLOWLIST) if rel not in live]


# -------------------------------------------------------------------------------------------- the shrink ratchet
# this file's path in the repo: the ratchet's baseline is the tool's first git commit, so every later version's
# allowlist is measured against the one the tool shipped with - entries may leave, never join
TOOL_REL = "tools/lint/no_include_source.py"


def _git(root: Path, *args: str) -> str:
    """the stdout of `git -C root ...`, or "" when git is missing, the command fails, or it times out (a shallow
    clone has no history to read)."""
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def baseline_allowlist(root: Path):
    """the ALLOWLIST of the first commit that introduced this tool - the ratchet's baseline - or None when the
    history does not reach it (a shallow clone).  The old version is exec'd under a non-__main__ name: it must
    define ALLOWLIST the same way, and a version that does not (a deliberate format change) fails loudly, so the
    check is updated on purpose rather than quietly skipping."""
    shas = [ln for ln in _git(root, "log", "--follow", "--reverse", "--format=%H", "--", TOOL_REL).splitlines() if ln]
    if not shas:
        return None
    sha = shas[0]
    text = _git(root, "show", f"{sha}:{TOOL_REL}")
    if not text:
        return None
    ns = {"__name__": "no_include_source_baseline", "__file__": f"{sha}:{TOOL_REL}"}
    exec(compile(text, f"{sha}:{TOOL_REL}", "exec"), ns)   # noqa: S102 - the repo's own tool at its own first commit
    allow = ns.get("ALLOWLIST")
    if not isinstance(allow, dict):
        raise RuntimeError(f"{TOOL_REL}'s first commit ({sha[:12]}) has no ALLOWLIST dict: the shrink check must "
                           f"learn the new format")
    for rel, entry in allow.items():
        if not (isinstance(entry, tuple) and len(entry) == 2 and entry[1] in PHASES):
            raise RuntimeError(f"{sha[:12]}'s ALLOWLIST entry for {rel} is not (reason, phase): the shrink check "
                               f"must learn the new format")
    return allow


def growth_messages(baseline: dict, current: dict) -> list:
    """the ways `current` grows past `baseline`: an entry added, or an entry's expiry moved later.  Removing an
    entry or moving its expiry earlier is the shrink the allowlist is for."""
    bad = []
    for rel, (_why, expires) in sorted(current.items()):
        if rel not in baseline:
            bad.append(f"{rel}: new allowlist entry - the allowlist may only shrink (SPEC BLD-4: the listed cases "
                       f"expire; fix the file, do not list it)")
        elif expires in PHASES and PHASES.index(expires) > PHASES.index(baseline[rel][1]):
            bad.append(f"{rel}: allowlist expiry moved later ({baseline[rel][1]} -> {expires}) - the allowlist "
                       f"may only shrink")
    return bad


def allowlist_growth(root: Path) -> list:
    """growth_messages against the tool's first git commit; empty when the history does not reach it (a shallow
    clone - tools/test_no_include_source.py skips there; a full-history tree enforces)."""
    base = baseline_allowlist(root)
    if base is None:
        return []
    return growth_messages(base, ALLOWLIST)


def check(root: Path, phase: str = CURRENT_PHASE) -> list:
    """the violation messages: every #include of a source file outside the allowlist, and every allowlist entry
    that has expired by `phase` or is malformed.  An empty list is a clean tree."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r} ({', '.join(PHASES)})")
    now = PHASES.index(phase)
    bad = []
    for rel, no, target in find_source_includes(root):
        if rel in ALLOWLIST:
            continue
        bad.append(f'{rel}:{no}: #include "{target}" of a source file - BLD-4: compile the source per variant '
                   f'(saguaro_kernel_variants(), ARCH 13.1) or share a header instead of including it')
    for rel, (why, expires) in sorted(ALLOWLIST.items()):
        if expires not in PHASES:
            bad.append(f"{rel}: allowlist entry with an unknown expiry phase {expires!r} "
                       f"({', '.join(PHASES)})")
        elif PHASES.index(expires) < now:
            bad.append(f"{rel}: allowlist entry expired at {expires} (current phase {phase}) - remove it; "
                       f"its reason was: {why}")
    return bad


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    bad = check(root)
    for msg in bad:
        print(msg)
    for rel in stale_entries(root):
        print(f"no_include_source: note: {rel} - allowlist entry no longer needed (the file is gone or no longer "
              f"includes a source): remove it")
    base = baseline_allowlist(root)
    if base is None:
        print("no_include_source: note: no git history for the tool's first commit (a shallow clone?) - the "
              "allowlist shrink check is skipped")
        growth = []
    else:
        growth = growth_messages(base, ALLOWLIST)
    for msg in growth:
        print(msg)
    if not bad and not growth:
        n_files = len(source_files(root))
        print(f"no_include_source: {n_files} source file(s) under {', '.join(SCAN_ROOTS)} - no #include of a "
              f".cu/.cpp/.c/.cc/.mm file outside the allowlist ({len(ALLOWLIST)} entries, none expired at "
              f"{CURRENT_PHASE}, the list has not grown since {TOOL_REL}'s first commit)")
    return 1 if (bad or growth) else 0


if __name__ == "__main__":
    sys.exit(main())
