"""tools/lint/err_lint.py - PLAN-p5-errors-envelope step 2: every error answer in serve/ is built in one place.

The server's errors are a closed set (serve/errors.py, ref/SPEC-saguaro.md's ERR-* table) with one JSON envelope -
OpenAI's shape plus the stable `saguaro_code` - and one HTTP status per kind.  This lint keeps it that way, with two
rules over the hand-written serve/*.py files (test_*.py build what they test and are not scanned; serve/qfn_engine.py
is hand-edited source - it self-declares "This file is the source: edit it directly" - and is not scanned either):

1. No error response built outside serve/errors.py: a dict literal whose first key is "error" (the envelope's shape,
   {"error": {...}}) anywhere in a scanned file fails the lint - the body comes from errors.envelope() (or the
   handler's _err(), which builds it).  The scan is over the parsed syntax (ast), so a docstring or a string naming
   the shape is no offender and a hand-built body cannot hide in one.

2. No memory-refusal kind as a client error: a reference to EngineOutOfVram or EngineOutOfRam (serve/qfn_engine.py's
   classes - D-053's LAST RESORT memory refusal, raised only at _leave_slot's bound where nothing could make the
   request viable) in a scanned file fails the lint.  D-053 (Ken 12-18) / D-038 / MEM-9: a memory-caused refusal
   contradicts CTX-1 while any give-way could still run - the request waits with heartbeats; even the last resort
   is never the client's fault (4xx): the engine goes on, so the answer is retryable (503).  The server's response
   code must not name the kinds as things it answers.  The one legitimate mention is the guard that keeps them OFF
   the client-error side (serve/server.py's _memory_refusal: the last resort's ERR-7 503), and it sits on the
   allowlist below.

The allowlists (ERROR_BODY_ALLOWLIST, MEMORY_KIND_ALLOWLIST) list today's cases; they may only shrink, like the
include lint's (tools/lint/no_include_source.py): an entry may be removed but never added, and an entry's expiry may
only move earlier - the shrink check reads this tool's first git commit (see allowlist_growth below; the fixture
tests in serve/test_errors.py test both against it).  Each entry is file -> (reason, expiry phase): an entry whose
phase is earlier than CURRENT_PHASE has expired - the lint fails on it until the entry is removed - and an entry
whose file no longer offends is dead weight to remove.

CURRENT_PHASE is "P5" (PLAN-migration's phases, P0..P11): bump it when the phase advances - every entry expiring
before the new phase then fails the lint.  No GPU, no engine: it reads the sources.

    python tools/lint/err_lint.py [repo]      # exit 1 and the file:line of each offender
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

# PLAN-migration's phases, in order; an entry expires when the current phase passes the phase it names
PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11")
CURRENT_PHASE = "P5"

SCAN_ROOT = "serve"
SKIP_DIRS = {"__pycache__", "node_modules", ".venv", "build", "third_party"}
# the engine driver (serve/qfn_engine.py - hand-edited source, not the server's response code) defines the memory
# kinds as D-053's last resort and raises them only at _leave_slot's bound - the lint governs the server's
# response code, not the driver's own words (serve/test_delete_qe_refusals.py pins the one site)
SKIP_FILES = {"qfn_engine.py"}
# the one home of the envelope: its {"error": ...} literal IS the builder
ENVELOPE_HOME = "serve/errors.py"
# the memory-refusal kinds (serve/qfn_engine.py): the server's response code must not name them as client errors
MEMORY_KINDS = ("EngineOutOfVram", "EngineOutOfRam")

# -------------------------------------------------------------------------------------------- the allowlists
# file -> (why it is here, the phase it expires at).  May only shrink: entries leave, never join; expiries only
# move earlier (allowlist_growth checks this against the tool's first git commit).

ERROR_BODY_ALLOWLIST = {
    "serve/model_pull.py": (
        "the /api/pull NDJSON stream's {\"error\": ...} line is Ollama's pull protocol's own event shape - a line "
        "of a 200 stream, not an HTTP error response - so the envelope does not own it; the non-streaming answer "
        "of a failed pull goes through the envelope (serve/server.py's _pull)", "P11"),
}

MEMORY_KIND_ALLOWLIST = {
    "serve/server.py": (
        "the one guard that keeps the engine's memory refusals off the client-error side: _memory_refusal maps "
        "EngineOutOfVram / EngineOutOfRam (serve/qfn_engine.py - D-053's last resort, raised only at _leave_slot's "
        "bound) to the retryable ERR-7 503, never a 4xx (D-053 / D-038 / MEM-9, Ken 12-15..18 - a memory-caused "
        "refusal contradicts CTX-1 while any give-way could still run)", "P11"),
}


# -------------------------------------------------------------------------------------------- the reading
def serve_files(root: Path) -> dict:
    """{rel path: text} of every hand-written serve/*.py (test_* and the generated driver skipped)."""
    out = {}
    top = root / SCAN_ROOT
    if not top.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if not fn.endswith(".py") or fn.startswith("test_") or fn in SKIP_FILES:
                continue
            p = Path(dirpath) / fn
            out[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
    return out


def parse(root: Path):
    """{(rel path): ast} of the scanned files; a file that does not parse is itself an offender (the lint reads
    the syntax, so it cannot read a broken file)."""
    trees, bad = {}, []
    for rel, text in sorted(serve_files(root).items()):
        try:
            trees[rel] = ast.parse(text)
        except SyntaxError as e:
            bad.append(f"{rel}: cannot parse ({e.msg}) - the lint reads the syntax, so a file that does not "
                       f"parse hides every error body in it")
    return trees, bad


def find_error_bodies(root: Path):
    """(rel file, line) of every dict literal whose first key is the constant "error" - an error response's body -
    outside serve/errors.py (the envelope's home)."""
    found = []
    trees, _ = parse(root)
    for rel, tree in trees.items():
        if rel == ENVELOPE_HOME:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict) and node.keys:
                k = node.keys[0]
                if isinstance(k, ast.Constant) and k.value == "error":
                    found.append((rel, node.lineno))
    return found


def find_memory_kinds(root: Path):
    """(rel file, line) of every reference to a memory-refusal kind (EngineOutOfVram / EngineOutOfRam) in the
    scanned files - the server's response code naming the kinds it must never answer with a client error."""
    found = []
    trees, _ = parse(root)
    for rel, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in MEMORY_KINDS:
                found.append((rel, node.lineno))
            elif isinstance(node, ast.Attribute) and node.attr in MEMORY_KINDS:
                found.append((rel, node.lineno))
    return found


def stale_entries(root: Path) -> list:
    """allowlist entries whose file no longer offends - dead weight; a fix that lands takes its entry with it
    (serve/test_errors.py fails on these)."""
    bodies = {rel for rel, _no in find_error_bodies(root)}
    kinds = {rel for rel, _no in find_memory_kinds(root)}
    out = [rel for rel in sorted(ERROR_BODY_ALLOWLIST) if rel not in bodies]
    out += [rel for rel in sorted(MEMORY_KIND_ALLOWLIST) if rel not in kinds]
    return out


# -------------------------------------------------------------------------------------------- the shrink ratchet
# this file's path in the repo: the ratchet's baseline is the tool's first git commit, so every later version's
# allowlists are measured against the ones the tool shipped with - entries may leave, never join
TOOL_REL = "tools/lint/err_lint.py"


def _git(root: Path, *args: str) -> str:
    """the stdout of `git -C root ...`, or "" when git is missing, the command fails, or it times out (a shallow
    clone has no history to read)."""
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def _baseline_dicts(root: Path):
    """(ERROR_BODY_ALLOWLIST, MEMORY_KIND_ALLOWLIST) of the first commit that introduced this tool - the ratchet's
    baseline - or None when the history does not reach it (a shallow clone).  The old version is exec'd under a
    non-__main__ name; a version that does not define both dicts the same way fails loudly, so the check is
    updated on purpose rather than quietly skipping."""
    shas = [ln for ln in _git(root, "log", "--follow", "--reverse", "--format=%H", "--", TOOL_REL).splitlines() if ln]
    if not shas:
        return None
    sha = shas[0]
    text = _git(root, "show", f"{sha}:{TOOL_REL}")
    if not text:
        return None
    ns = {"__name__": "err_lint_baseline", "__file__": f"{sha}:{TOOL_REL}"}
    exec(compile(text, f"{sha}:{TOOL_REL}", "exec"), ns)   # noqa: S102 - the repo's own tool at its own first commit
    out = []
    for name in ("ERROR_BODY_ALLOWLIST", "MEMORY_KIND_ALLOWLIST"):
        d = ns.get(name)
        if not isinstance(d, dict):
            raise RuntimeError(f"{TOOL_REL}'s first commit ({sha[:12]}) has no {name} dict: the shrink check "
                               f"must learn the new format")
        for rel, entry in d.items():
            if not (isinstance(entry, tuple) and len(entry) == 2 and entry[1] in PHASES):
                raise RuntimeError(f"{sha[:12]}'s {name} entry for {rel} is not (reason, phase): the shrink "
                                   f"check must learn the new format")
        out.append(d)
    return tuple(out)


def growth_messages(baseline: dict, current: dict, what: str) -> list:
    """the ways `current` grows past `baseline`: an entry added, or an entry's expiry moved later.  Removing an
    entry or moving its expiry earlier is the shrink the allowlists are for."""
    bad = []
    for rel, (_why, expires) in sorted(current.items()):
        if rel not in baseline:
            bad.append(f"{rel}: new {what} allowlist entry - the allowlist may only shrink (PLAN-p5-errors-envelope: "
                       f"fix the file, do not list it)")
        elif expires in PHASES and PHASES.index(expires) > PHASES.index(baseline[rel][1]):
            bad.append(f"{rel}: {what} allowlist expiry moved later ({baseline[rel][1]} -> {expires}) - the "
                       f"allowlist may only shrink")
    return bad


def allowlist_growth(root: Path) -> list:
    """growth_messages against the tool's first git commit; empty when the history does not reach it (a shallow
    clone - serve/test_errors.py skips there; a full-history tree enforces)."""
    base = _baseline_dicts(root)
    if base is None:
        return []
    return (growth_messages(base[0], ERROR_BODY_ALLOWLIST, "error-body")
            + growth_messages(base[1], MEMORY_KIND_ALLOWLIST, "memory-kind"))


def check(root: Path, phase: str = CURRENT_PHASE) -> list:
    """the violation messages: every error body built outside serve/errors.py, every memory-refusal kind named in
    the server's response code, every allowlist entry that has expired by `phase` or is malformed, and every
    allowlist growth past the tool's first commit.  An empty list is a clean tree."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r} ({', '.join(PHASES)})")
    now = PHASES.index(phase)
    bad = []
    _trees, unparseable = parse(root)
    bad += unparseable
    for rel, no in find_error_bodies(root):
        if rel in ERROR_BODY_ALLOWLIST:
            continue
        bad.append(f'{rel}:{no}: an error response built outside serve/errors.py - PLAN-p5-errors-envelope: the '
                   f'body is errors.envelope()\'s (the handler\'s _err()), one OpenAI-compatible shape plus the '
                   f'stable saguaro_code')
    for rel, no in find_memory_kinds(root):
        if rel in MEMORY_KIND_ALLOWLIST:
            continue
        bad.append(f'{rel}:{no}: a memory-refusal kind ({MEMORY_KINDS}) named in the server\'s response code - '
                   f'D-038 / MEM-9: a memory refusal is never a client error; the request waits or ends retryable '
                   f'(the ERR-7 503), it is not the client\'s')
    for what, allow in (("error-body", ERROR_BODY_ALLOWLIST), ("memory-kind", MEMORY_KIND_ALLOWLIST)):
        for rel, entry in sorted(allow.items()):
            if not (isinstance(entry, tuple) and len(entry) == 2):
                bad.append(f"{rel}: malformed {what} allowlist entry")
                continue
            _why, expires = entry
            if expires not in PHASES:
                bad.append(f"{rel}: {what} allowlist entry expires at unknown phase {expires!r}")
            elif PHASES.index(expires) < now:
                bad.append(f"{rel}: allowlist entry expired at {expires} (current phase {phase}) - the fix landed "
                           f"or the file goes; remove the entry")
    bad += allowlist_growth(root)
    return bad


def main(argv: list) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[2]
    bad = check(root)
    for m in bad:
        print("err_lint:", m)
    if bad:
        print(f"err_lint: {len(bad)} violation(s)")
        return 1
    print("err_lint: clean - every error answer in serve/ is built in serve/errors.py, and no memory-refusal "
          "kind is named in the server's response code")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))