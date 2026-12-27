#!/usr/bin/env python3
"""tools/spec/trace.py - the spec trace (PLAN-migration P0 item 1, VER-1/VER-3).

    python3 tools/spec/trace.py                 (the report: every rule, its status, verify markers,
                                                 the DECISIONS entries that cite it, the tests that
                                                 carry its @rule tag, and its spec.lock line)
    python3 tools/spec/trace.py --check         (the CI hook: exit 1 only on a DECIDED rule with
                                                 neither tests nor a pending line, a pin that no
                                                 test carries any more, or a weakened pin / grown
                                                 pending list against the previous spec.lock in git)

Parses the SPEC's rule tables (ref/SPEC-saguaro.md: every `| <ID> | ... |` row of the CTX, MEM, LIFE,
SCHED, DRAFT, DET, ERR, PERS, OBS, PERF, PLAT, CFG, BLD, AUTH and VER tables, plus the LIFE invariants
written as list items) and the decision log (ref/DECISIONS.md, D-001..), then scans the tree's test
files for `@rule <ID>` tags (`# @rule CTX-1` in Python, `// @rule LIFE-11` in C/C++, `@rule("MEM-5")`
also accepted) and reports, per rule, which tests carry it.

spec.lock (the repo root) holds one line per DECIDED rule:
    <ID>: <test-id> [<test-id>...]   pinned tests (a test-id is a path, optionally path::symbol)
    <ID>: pending: Pn                the phase whose exit lands its tests / gate step (VER-1)
    <ID>: process                    no test or gate step applies (the rule's verify is process/review)
The pending list may only shrink (a pending line leaves only when tests carry the rule), and a pinned
test may not disappear - either is a failure here (VER-1, VER-3).  The previous spec.lock is read from
git (--against REF, default HEAD) for that comparison.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

FAMILIES = ("CTX", "MEM", "LIFE", "SCHED", "DRAFT", "DET", "ERR", "PERS",
            "OBS", "PERF", "PLAT", "CFG", "BLD", "AUTH", "VER")
_RULE_ID = r"(?:%s)-\d+[a-z]?|LIFE-I\d+" % "|".join(FAMILIES)
RULE_ID_RE = re.compile(r"\b(%s)\b" % _RULE_ID)
MARKER_RE = re.compile(r"\[([TPGL])\]")
PHASE_RE = re.compile(r"P\d+(?:\.\d+)?[a-z]?")
TAG_RE = re.compile(r"@rule\s*\(?\s*[\"']?([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)[\"']?\s*\)?")
SKIP_DIRS = {".git", ".github", "third_party", "scratch", "var", "node_modules",
             "__pycache__", "build", "dist", ".venv"}
TEST_SUFFIXES = (".py", ".cpp", ".cc", ".cxx", ".c", ".cu", ".cuh", ".hpp", ".h")


class Rule:
    __slots__ = ("id", "status", "markers", "section", "line", "text")

    def __init__(self, id, status, markers, section, line, text):
        self.id = id
        self.status = status
        self.markers = markers
        self.section = section
        self.line = line
        self.text = text


def parse_spec(text):
    """Every rule of the SPEC's tables and invariant lists, in document order.  A table row's status is
    its DECIDED/PROPOSED cell; a row without one (the ERR table) takes the enclosing section's
    'Status:' line; a LIFE invariant list item is DECIDED unless it says PROPOSED."""
    rules = []
    seen = set()
    lines = text.splitlines()
    sections = []
    for line in lines:
        if line.startswith("## "):
            sections.append([line[3:].strip(), []])
        elif sections:
            sections[-1][1].append(line)

    section_of = []
    current = ""
    for line in lines:
        if line.startswith("## "):
            current = line[3:].strip()
        section_of.append(current)
    section_text = {}
    for name, body in sections:
        section_text[name] = "\n".join(body)

    def add(rule_id, status, markers, line, text):
        if rule_id in seen:
            return
        seen.add(rule_id)
        rules.append(Rule(rule_id, status, markers, section_of[line - 1], line, text))

    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if not cells:
                continue
            m = re.fullmatch(_RULE_ID, cells[0])
            if not m:
                continue
            rest = " | ".join(cells[1:])
            status = None
            if "DECIDED" in rest:
                status = "DECIDED"
            elif "PROPOSED" in rest:
                status = "PROPOSED"
            if status is None:
                sec = section_text.get(section_of[i - 1], "")
                if re.search(r"Status:\s*DECIDED", sec):
                    status = "DECIDED"
                elif re.search(r"Status:\s*PROPOSED", sec):
                    status = "PROPOSED"
            markers = MARKER_RE.findall(rest)
            add(cells[0], status or "DECIDED", markers, i, cells[1] if len(cells) > 1 else "")
        else:
            m = re.match(r"-\s+(LIFE-I\d+)\s*:\s*(.*)$", stripped)
            if m:
                body = [m.group(2)]
                j = i
                while j < len(lines):
                    nxt = lines[j]
                    if not nxt.strip() or not nxt.startswith((" ", "\t")):
                        break
                    body.append(nxt.strip())
                    j += 1
                body = " ".join(body)
                status = "PROPOSED" if "PROPOSED" in body else "DECIDED"
                add(m.group(1), status, MARKER_RE.findall(body), i, body)
    return rules


def expand_rule_refs(text):
    """The rule ids a DECISIONS.md 'rules' cell cites, expanding the shorthands it uses:
    'LIFE-8/9', 'MEM-1/3/11/12', 'SCHED-3/6/7/11a' and the ranges 'SCHED-4..10', 'CFG-1..7'."""
    ids = []
    fams = "|".join(FAMILIES)
    token = re.compile(r"\b(LIFE-I)(\d+)((?:/I?\d+)*)|\b(%s)-(\d+)([a-z]?)(?:\.\.(\d+))?((?:/\d+[a-z]?)*)" % fams)
    for m in token.finditer(text):
        if m.group(1):
            ids.append("LIFE-I%s" % m.group(2))
            for extra in re.findall(r"/I?(\d+)", m.group(3)):
                ids.append("LIFE-I%s" % extra)
            continue
        fam, first, suffix, last, slashes = m.group(4), int(m.group(5)), m.group(6), m.group(7), m.group(8)
        if last:
            for n in range(first, int(last) + 1):
                ids.append("%s-%d" % (fam, n))
        else:
            ids.append("%s-%d%s" % (fam, first, suffix))
        for extra in re.findall(r"/(\d+[a-z]?)", slashes):
            ids.append("%s-%s" % (fam, extra))
    out = []
    for rid in ids:
        if RULE_ID_RE.fullmatch(rid) and rid not in out:
            out.append(rid)
    return out


def parse_decisions(text):
    """D-001..: id -> (date, rules cited), in document order."""
    decisions = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 4 or not re.fullmatch(r"D-\d+", cells[0]):
            continue
        decisions.append((cells[0], cells[1], expand_rule_refs(cells[2])))
    return decisions


def is_test_file(path):
    name = path.name
    if path.suffix not in TEST_SUFFIXES:
        return False
    if name.startswith("test_") or name.startswith("test."):
        return True
    stem = path.stem
    return stem.endswith("_test") or stem.endswith("_tests")


def scan_tags(root):
    """rule id -> [(repo-relative file, line, tag text)] for every test file's @rule tags, plus the
    tags whose id is not a SPEC rule (reported, never counted as coverage)."""
    tags, unknown = {}, []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if not is_test_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in TAG_RE.finditer(line):
                rid = m.group(1)
                if RULE_ID_RE.fullmatch(rid):
                    tags.setdefault(rid, []).append((str(rel), lineno, m.group(0).strip()))
                elif rid.split("-")[0] in FAMILIES:
                    unknown.append((str(rel), lineno, rid))
    return tags, unknown


class LockLine:
    __slots__ = ("kind", "value", "line")

    def __init__(self, kind, value, line):
        self.kind = kind
        self.value = value
        self.line = line


def parse_lock(text):
    """rule id -> LockLine.  kind: 'pinned' (value = test ids), 'pending' (value = 'Pn'), 'process'."""
    entries = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s*:\s*(.*)$", stripped)
        if not m:
            raise ValueError("spec.lock:%d: not a '<ID>: ...' line: %s" % (lineno, stripped))
        rid, rest = m.group(1), m.group(2).strip()
        if rest.startswith("pending:"):
            phase = rest[len("pending:"):].strip()
            if not PHASE_RE.fullmatch(phase):
                raise ValueError("spec.lock:%d: '%s' is not a phase (pending: Pn)" % (lineno, phase))
            entries[rid] = LockLine("pending", phase, lineno)
        elif rest == "process":
            entries[rid] = LockLine("process", "", lineno)
        elif rest:
            entries[rid] = LockLine("pinned", rest.split(), lineno)
        else:
            raise ValueError("spec.lock:%d: empty line body for %s" % (lineno, rid))
    return entries


def read_lock_from_git(repo, ref, lock_path):
    """The spec.lock of git ref (None when the ref or the file does not exist)."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "show", "%s:./%s" % (ref, lock_path)],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def check(rules, decisions, tags, lock_text, prev_lock_text, root):
    """(failures, summary lines).  A failure is a DECIDED rule with neither tests nor a pending line
    (VER-1), a pin no test carries (VER-3), or a pin / pending line weakened against the previous
    spec.lock (VER-1, VER-3)."""
    entries = parse_lock(lock_text)
    prev = parse_lock(prev_lock_text) if prev_lock_text is not None else {}
    decided = {r.id: r for r in rules if r.status == "DECIDED"}
    failures = []

    for rid, rule in decided.items():
        lock = entries.get(rid)
        tagged = tags.get(rid, [])
        if lock is None:
            failures.append("%s: DECIDED rule has no spec.lock line (pinned tests or pending: Pn)" % rid)
        elif lock.kind == "pending" and tagged:
            files = sorted({f for f, _, _ in tagged})
            failures.append("%s: spec.lock says pending: %s but tests carry @rule %s (%s) - "
                            "the pending list shrinks by landing tests: pin them" %
                            (rid, lock.value, rid, ", ".join(files)))
        elif lock.kind == "pinned":
            if not tagged:
                failures.append("%s: pinned in spec.lock (%s) but no test carries @rule %s" %
                                (rid, " ".join(lock.value), rid))
            tagged_files = {f for f, _, _ in tagged}
            symbol_texts = {}
            for test_id in lock.value:
                parts = test_id.split("::")
                path = parts[0]
                if not (Path(root) / path).exists():
                    failures.append("%s: pinned test %s does not exist" % (rid, test_id))
                    continue
                if path not in tagged_files:
                    failures.append("%s: pinned test %s does not carry @rule %s" % (rid, test_id, rid))
                # (p0-spec-trace MEDIUM-1: the file-level check alone - a `path::Class.method` pin survived
                #  the method's rename or replacement (the file still exists, still tagged -> the check
                #  passed); every symbol the pin names - the Class and the method of the `Class.method`
                #  form, each part on its own (the pair itself is not a string the file holds) - must
                #  still be in the file's text)
                for symbol in parts[1:]:
                    if path not in symbol_texts:
                        symbol_texts[path] = (Path(root) / path).read_text(encoding="utf-8", errors="replace")
                    if any(part and part not in symbol_texts[path] for part in symbol.split(".")):
                        failures.append("%s: pinned test %s: %r is not in %s anymore - the pin names a "
                                        "symbol that was renamed or replaced" % (rid, test_id, symbol, path))

    for rid, lock in entries.items():
        if rid not in decided:
            failures.append("%s: spec.lock line for a rule that is not DECIDED (the lock pins "
                            "DECIDED rules only, D-017)" % rid)

    for rid, plock in prev.items():
        if rid not in decided:
            continue
        lock = entries.get(rid)
        if plock.kind == "pending":
            if lock is None:
                failures.append("%s: the pending: %s line is gone but no test carries @rule %s - "
                                "the pending list may only shrink by landing tests" %
                                (rid, plock.value, rid))
            elif lock.kind != "pending" and not tags.get(rid):
                failures.append("%s: pending: %s became %r with no test carrying @rule %s" %
                                (rid, plock.value, lock.kind, rid))
        elif plock.kind == "pinned":
            if lock is None:
                failures.append("%s: a pinned line disappeared (VER-3)" % rid)
            elif lock.kind != "pinned":
                failures.append("%s: its pin became %r - a weakened pinned test (VER-3)" %
                                (rid, lock.kind))
            else:
                missing = [t for t in plock.value if t not in lock.value]
                if missing:
                    failures.append("%s: pinned test(s) removed or weakened (VER-3): %s" %
                                    (rid, ", ".join(missing)))

    n_decided = len(decided)
    covered = sorted(rid for rid in decided if tags.get(rid))
    pending = sorted((rid, entries[rid].value) for rid in decided
                     if rid in entries and entries[rid].kind == "pending")
    process = sorted(rid for rid in decided if rid in entries and entries[rid].kind == "process")
    summary = ["spec trace: %d rules, %d DECIDED, %d PROPOSED" %
               (len(rules), n_decided, len(rules) - n_decided),
               "coverage: %d/%d DECIDED rules carried by a test, %d pending, %d process" %
               (len(covered), n_decided, len(pending), len(process))]
    return failures, summary, covered, pending, process


def report(rules, decisions, tags, lock_text, prev_lock_text, root, unknown):
    entries = parse_lock(lock_text)
    by_rule = {}
    for did, date, rids in decisions:
        for rid in rids:
            by_rule.setdefault(rid, []).append(did)
    lines = []
    for rule in rules:
        lock = entries.get(rule.id)
        if lock is None:
            lock_s = "NO SPEC.LOCK LINE"
        elif lock.kind == "pending":
            lock_s = "pending: %s" % lock.value
        elif lock.kind == "process":
            lock_s = "process"
        else:
            lock_s = " ".join(lock.value)
        marks = "".join("[%s]" % m for m in rule.markers)
        ds = ",".join(by_rule.get(rule.id, []))
        lines.append("%-9s %-8s %-10s %s" % (rule.id, rule.status, marks, lock_s))
        for test_id in (lock.value if lock and lock.kind == "pinned" else []):
            lines.append("          pinned: %s" % test_id)
        for path, lineno, tag in tags.get(rule.id, []):
            lines.append("          @rule at %s:%d" % (path, lineno))
        if ds:
            lines.append("          decisions: %s" % ds)
    failures, summary, covered, pending, process = check(
        rules, decisions, tags, lock_text, prev_lock_text, root)
    lines.append("")
    lines.extend(summary)
    lines.append("covered: %s" % (", ".join(covered) if covered else "(none)"))
    lines.append("pending: %s" % (", ".join("%s(%s)" % (rid, phase) for rid, phase in pending)
                                  if pending else "(none)"))
    lines.append("process: %s" % (", ".join(process) if process else "(none)"))
    for path, lineno, rid in unknown:
        lines.append("WARNING: %s:%d: @rule %s is not a SPEC rule id" % (path, lineno, rid))
    rule_ids = {r.id for r in rules}
    for rid in sorted(tags):
        if rid not in rule_ids:
            for path, lineno, tag in tags[rid]:
                lines.append("WARNING: %s:%d: @rule %s is not a SPEC rule id" % (path, lineno, rid))
    return "\n".join(lines), failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="CI mode: report coverage + pending, exit 1 only on the failures above")
    ap.add_argument("--repo", default=None, help="repo root (default: the tree holding tools/)")
    ap.add_argument("--spec", default=None, help="SPEC file (default: <repo>/ref/SPEC-saguaro.md)")
    ap.add_argument("--decisions", default=None, help="DECISIONS file (default: <repo>/ref/DECISIONS.md)")
    ap.add_argument("--lock", default="spec.lock", help="lock file, repo-relative (default: spec.lock)")
    ap.add_argument("--against", default="HEAD",
                    help="git ref whose spec.lock is the previous one (default: HEAD)")
    args = ap.parse_args(argv)

    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    spec_path = Path(args.spec) if args.spec else repo / "ref" / "SPEC-saguaro.md"
    dec_path = Path(args.decisions) if args.decisions else repo / "ref" / "DECISIONS.md"
    lock_path = repo / args.lock
    # (the SPEC and DECISIONS docs are force-added past the shared info/exclude's ref/ rule on the
    #  branches that carry them; a branch without them has nothing to trace - that is a skip with the
    #  reason named, not a CI failure.  spec.lock is a tracked repo file: its absence is a broken
    #  tree and still exits 2.)
    for p, what in ((spec_path, "SPEC"), (dec_path, "DECISIONS")):
        if not p.exists():
            print("trace: %s file missing: %s - this branch does not carry the reference docs; "
                  "spec trace SKIPPED, not passed." % (what, p), file=sys.stderr)
            return 0
    if not lock_path.exists():
        print("trace: spec.lock file missing: %s" % lock_path, file=sys.stderr)
        return 2
    rules = parse_spec(spec_path.read_text(encoding="utf-8"))
    decisions = parse_decisions(dec_path.read_text(encoding="utf-8"))
    tags, unknown = scan_tags(repo)
    lock_text = lock_path.read_text(encoding="utf-8")
    prev_text = read_lock_from_git(repo, args.against, args.lock)

    text, failures = report(rules, decisions, tags, lock_text, prev_text, repo, unknown)
    print(text)
    if args.check:
        if failures:
            print("")
            print("trace --check: %d failure(s):" % len(failures))
            for f in failures:
                print("  FAIL %s" % f)
            return 1
        print("")
        print("trace --check: ok (%d DECIDED rules covered or pending)" %
              len([r for r in rules if r.status == "DECIDED"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())