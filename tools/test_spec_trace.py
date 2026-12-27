# @rule VER-1
# @rule VER-3
"""tools/test_spec_trace.py - the CPU tests for tools/spec/trace.py (PLAN-p0-spec-trace item 5).

The trace's own obligations are VER-1 (every DECIDED rule carries pinned tests or a pending: Pn line;
the pending list only shrinks) and VER-3 (a pinned test may not be weakened or dropped), so this file
carries both tags and spec.lock pins it to both rules.  Every case runs on miniature SPEC / DECISIONS /
lock fixtures and throwaway trees under scratch/ - no GPU, no engine, no network.

    python -m unittest tools.test_spec_trace -v
"""
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("spec_trace", ROOT / "tools" / "spec" / "trace.py")
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)

SCRATCH = ROOT / "scratch"

MINI_SPEC = """# mini spec

## 1. Context (CTX)

| # | Rule | Status | Verify |
|---|---|---|---|
| CTX-1 | a request that fits is answered | DECIDED (Ken 12-15, Q1) | [P][G] |
| CTX-2 | the designer's default rule | PROPOSED (S-1) | [T] |

## 2. Memory (MEM)

| # | Rule | Status | Verify |
|---|---|---|---|
| MEM-5 | context wins | DECIDED (Ken 12-15) | [P][G] |
| MEM-7 | the give-way table | DECIDED (Ken 12-15, Q2) | [T][P] |

## 3. Lifecycle (LIFE)

Invariants:
- LIFE-I1: one state per conversation [P]
- LIFE-I3: every transition logs
  one event [T]

## 7. Errors (ERR)

Status: DECIDED (Ken 12-15, Q1, Q9, rv-Q9; existing codes as today).

| # | code | HTTP | When | Retry |
|---|---|---|---|---|
| ERR-1 | `context_length_exceeded` | 400 | CTX-2 | no |
"""

MINI_DECISIONS = """# mini decisions

| id | date | rules | decision | reason | signed |
|---|---|---|---|---|---|
| D-001 | 2026-12-15 | CTX-1, MEM-5 | claims | why | Ken |
| D-002 | 2026-12-15 | MEM-7 | the table | why | Ken |
| D-003 | 2026-12-15 | LIFE-8/9, LIFE-I5/I6 | state | why | Ken |
"""

TAG = "# @ru" "le CTX-1"          # (built in two pieces so this file's own scan stays clean)
TAG5 = "// @ru" "le MEM-5"
TAG7 = "// @ru" "le MEM-7"
TAG_UNKNOWN = "# @ru" "le CTX-99"
TAG_FOREIGN = "# @ru" "le QQ-1"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t",
                    *args], check=True, capture_output=True, text=True)


class MiniRepo(unittest.TestCase):
    """A throwaway repo under scratch/ with the mini SPEC, DECISIONS and lock, committed for --against."""

    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.repo = Path(tempfile.mkdtemp(dir=SCRATCH))
        (self.repo / "ref").mkdir()
        (self.repo / "ref" / "SPEC-saguaro.md").write_text(MINI_SPEC, encoding="utf-8")
        (self.repo / "ref" / "DECISIONS.md").write_text(MINI_DECISIONS, encoding="utf-8")
        (self.repo / "test_a.py").write_text(TAG + "\n", encoding="utf-8")
        (self.repo / "test_b.cpp").write_text(TAG7 + "\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def write_lock(self, text, commit=True):
        (self.repo / "spec.lock").write_text(text, encoding="utf-8")
        if commit:
            git(self.repo, "add", "-A")
            git(self.repo, "commit", "-m", "lock")

    def commit_all(self):
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-m", "mini")


GOOD_LOCK = """# mini lock
CTX-1: test_a.py
MEM-5: pending: P3
MEM-7: test_b.cpp
LIFE-I1: pending: P3
LIFE-I3: pending: P3
ERR-1: pending: P5
"""


class ParseTests(unittest.TestCase):
    def test_parse_spec(self):
        rules = {r.id: r for r in trace.parse_spec(MINI_SPEC)}
        self.assertEqual(sorted(rules), ["CTX-1", "CTX-2", "ERR-1", "LIFE-I1", "LIFE-I3",
                                         "MEM-5", "MEM-7"])
        self.assertEqual(rules["CTX-1"].status, "DECIDED")
        self.assertEqual(rules["CTX-1"].markers, ["P", "G"])
        self.assertEqual(rules["CTX-2"].status, "PROPOSED")
        self.assertEqual(rules["MEM-7"].markers, ["T", "P"])
        self.assertEqual(rules["LIFE-I1"].markers, ["P"])
        self.assertEqual(rules["LIFE-I3"].markers, ["T"])       # (the marker on the continuation line)
        self.assertEqual(rules["ERR-1"].status, "DECIDED")      # (the section's Status: line)

    def test_expand_rule_refs(self):
        self.assertEqual(trace.expand_rule_refs("LIFE-8/9, LIFE-I5/I6"),
                         ["LIFE-8", "LIFE-9", "LIFE-I5", "LIFE-I6"])
        self.assertEqual(trace.expand_rule_refs("SCHED-4..10"),
                         ["SCHED-%d" % n for n in range(4, 11)])
        self.assertEqual(trace.expand_rule_refs("MEM-1/3/11/12, SCHED-3/6/7/11a"),
                         ["MEM-1", "MEM-3", "MEM-11", "MEM-12", "SCHED-3", "SCHED-6", "SCHED-7",
                          "SCHED-11a"])
        self.assertEqual(trace.expand_rule_refs("ARCH 11 + 17.1, S-1..S-22, D-022"), [])

    def test_parse_decisions(self):
        decs = trace.parse_decisions(MINI_DECISIONS)
        self.assertEqual([d[0] for d in decs], ["D-001", "D-002", "D-003"])
        self.assertEqual(decs[2][2], ["LIFE-8", "LIFE-9", "LIFE-I5", "LIFE-I6"])

    def test_parse_lock(self):
        entries = trace.parse_lock(GOOD_LOCK)
        self.assertEqual(entries["CTX-1"].kind, "pinned")
        self.assertEqual(entries["CTX-1"].value, ["test_a.py"])
        self.assertEqual(entries["MEM-5"].kind, "pending")
        self.assertEqual(entries["MEM-5"].value, "P3")
        entries = trace.parse_lock("VER-2: process\nPERF-7: pending: P2.5\nSCHED-11a: pending: P3\n")
        self.assertEqual(entries["VER-2"].kind, "process")
        self.assertEqual(entries["PERF-7"].value, "P2.5")
        self.assertEqual(entries["SCHED-11a"].value, "P3")
        with self.assertRaises(ValueError):
            trace.parse_lock("CTX-1: pending: someday\n")
        with self.assertRaises(ValueError):
            trace.parse_lock("not a rule line\n")
        with self.assertRaises(ValueError):
            trace.parse_lock("CTX-1:\n")


class ScanTests(MiniRepo):
    def test_scan_tags(self):
        (self.repo / "helper.py").write_text(TAG + "\n", encoding="utf-8")     # (not a test file)
        (self.repo / "test_c.py").write_text(TAG_UNKNOWN + "\n" + TAG_FOREIGN + "\n", encoding="utf-8")
        (self.repo / "test_d.cpp").write_text(TAG5 + "\n", encoding="utf-8")
        tags, unknown = trace.scan_tags(self.repo)
        self.assertEqual([f for f, _, _ in tags["CTX-1"]], ["test_a.py"])
        self.assertEqual([f for f, _, _ in tags["MEM-5"]], ["test_d.cpp"])
        self.assertEqual([f for f, _, _ in tags["MEM-7"]], ["test_b.cpp"])
        # (CTX-99 is a well-formed id no SPEC rule defines - the report warns on it; QQ-1 is no rule family)
        self.assertEqual([f for f, _, _ in tags["CTX-99"]], ["test_c.py"])
        self.assertEqual(unknown, [])

    def test_tag_forms(self):
        (self.repo / "test_e.py").write_text("# @ru" 'le("MEM-5")\n', encoding="utf-8")
        tags, unknown = trace.scan_tags(self.repo)
        self.assertEqual([f for f, _, _ in tags["MEM-5"]], ["test_e.py"])
        self.assertEqual(unknown, [])


class CheckTests(MiniRepo):
    def run_check(self, lock, prev=None, tags=None, root=None):
        rules = trace.parse_spec(MINI_SPEC)
        if tags is None:
            tags, _ = trace.scan_tags(root or self.repo)
        return trace.check(rules, trace.parse_decisions(MINI_DECISIONS), tags, lock, prev,
                           root or self.repo)

    def test_ok(self):
        failures, summary, covered, pending, process = self.run_check(GOOD_LOCK)
        self.assertEqual(failures, [])
        self.assertIn("coverage:", summary[1])
        self.assertEqual(covered, ["CTX-1", "MEM-7"])
        self.assertEqual([rid for rid, _ in pending], ["ERR-1", "LIFE-I1", "LIFE-I3", "MEM-5"])

    def test_decided_rule_without_a_line_fails(self):
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-5: pending: P3\n", ""))
        self.assertEqual(len(failures), 1)
        self.assertIn("MEM-5", failures[0])

    def test_tagged_rule_still_pending_fails(self):
        lock = GOOD_LOCK.replace("CTX-1: test_a.py", "CTX-1: pending: P3")
        failures, *_ = self.run_check(lock)
        self.assertEqual(len(failures), 1)
        self.assertIn("CTX-1", failures[0])
        self.assertIn("pending list shrinks", failures[0])

    def test_pin_without_a_tag_fails(self):
        lock = GOOD_LOCK.replace("MEM-7: test_b.cpp", "MEM-7: test_gone.cpp")
        failures, *_ = self.run_check(lock)
        self.assertTrue(any("MEM-7" in f for f in failures))

    def test_pinned_test_that_vanished_fails(self):
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-7: test_b.cpp", "MEM-7: ghost.py"))
        self.assertTrue(any("does not exist" in f for f in failures), failures)

    def test_symbol_pins_are_verified(self):
        # (p0-spec-trace MEDIUM-1: symbol-level pins were not verified - the pin check used only
        #  test_id.split("::")[0], so a `path::Class.method` pin survived a rename or replacement of the
        #  method (the file still exists, still tagged -> the check passed))
        (self.repo / "test_a.py").write_text(
            TAG + "\nclass Held:\n    def test_the_thing(self): pass\n", encoding="utf-8")
        good = GOOD_LOCK.replace("CTX-1: test_a.py", "CTX-1: test_a.py::Held.test_the_thing")
        failures, *_ = self.run_check(good)
        self.assertEqual(failures, [])
        renamed = GOOD_LOCK.replace("CTX-1: test_a.py", "CTX-1: test_a.py::Held.test_the_thing_RENAMED")
        failures, *_ = self.run_check(renamed)
        self.assertTrue(any("CTX-1" in f and "renamed or replaced" in f for f in failures), failures)
        gone_class = GOOD_LOCK.replace("CTX-1: test_a.py", "CTX-1: test_a.py::Gone.test_the_thing")
        failures, *_ = self.run_check(gone_class)
        self.assertTrue(any("CTX-1" in f and "renamed or replaced" in f for f in failures), failures)

    def test_line_for_a_proposed_rule_fails(self):
        failures, *_ = self.run_check(GOOD_LOCK + "CTX-2: pending: P1\n")
        self.assertTrue(any("CTX-2" in f and "not DECIDED" in f for f in failures), failures)

    def test_pending_list_may_not_grow(self):
        # (the previous lock had CTX-1 pending; the current one pins it with its tag - a shrink, ok)
        prev = GOOD_LOCK.replace("CTX-1: test_a.py", "CTX-1: pending: P3")
        failures, *_ = self.run_check(GOOD_LOCK, prev=prev)
        self.assertEqual(failures, [])
        # (the previous lock had MEM-5 pending; the current one drops the line with no tag - the missing
        #  line and the grown-away pending both fail)
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-5: pending: P3\n", ""),
                                      prev=GOOD_LOCK)
        self.assertEqual(len(failures), 2)
        self.assertTrue(all("MEM-5" in f for f in failures), failures)
        # (a pending line that became 'process' with no tag is a failure too)
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-5: pending: P3", "MEM-5: process"),
                                      prev=GOOD_LOCK)
        self.assertEqual(len(failures), 1)
        self.assertIn("MEM-5", failures[0])

    def test_pins_may_not_be_dropped_or_weakened(self):
        prev = GOOD_LOCK
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-7: test_b.cpp\n", ""), prev=prev)
        self.assertEqual(len(failures), 2)                       # (the missing line and the lost pin)
        self.assertTrue(all("MEM-7" in f for f in failures), failures)
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-7: test_b.cpp", "MEM-7: process"),
                                      prev=prev)
        self.assertEqual(len(failures), 1)
        self.assertIn("weakened", failures[0])
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-7: test_b.cpp", "MEM-7: test_a.py"),
                                      prev=prev)
        self.assertEqual(len(failures), 2)                       # (no MEM-7 tag on test_a.py, and the pin moved)
        self.assertTrue(any("test_b.cpp" in f for f in failures), failures)

    def test_no_previous_lock_no_comparison(self):
        failures, *_ = self.run_check(GOOD_LOCK.replace("MEM-5: pending: P3\n", ""), prev=None)
        self.assertEqual(len(failures), 1)                            # (only the missing line)


class MainTests(MiniRepo):
    def test_main_check_and_report(self):
        self.write_lock(GOOD_LOCK, commit=False)
        self.commit_all()
        self.assertEqual(trace.main(["--check", "--repo", str(self.repo)]), 0)
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 0)
        # (a weakened pin - the tag lifted from the pinned test - fails --check and only --check)
        (self.repo / "test_a.py").write_text("# no tag any more\n", encoding="utf-8")
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 0)
        self.assertEqual(trace.main(["--check", "--repo", str(self.repo)]), 1)

    def test_missing_files(self):
        # (spec.lock is a tracked repo file: its absence is a broken tree, still rc 2)
        self.repo.joinpath("spec.lock").unlink(missing_ok=True)
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 2)
        # (the SPEC / DECISIONS docs are force-added past the shared info/exclude's ref/ rule on the
        #  branches that carry them; a branch without them has nothing to trace - SKIPPED with the
        #  reason, rc 0, in both modes, never a CI failure)
        (self.repo / "spec.lock").write_text(GOOD_LOCK, encoding="utf-8")
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 0)
        self.repo.joinpath("ref", "SPEC-saguaro.md").unlink()
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 0)
        self.assertEqual(trace.main(["--check", "--repo", str(self.repo)]), 0)
        (self.repo / "ref" / "SPEC-saguaro.md").write_text(MINI_SPEC, encoding="utf-8")
        self.repo.joinpath("ref", "DECISIONS.md").unlink()
        self.assertEqual(trace.main(["--repo", str(self.repo)]), 0)
        self.assertEqual(trace.main(["--check", "--repo", str(self.repo)]), 0)


if __name__ == "__main__":
    unittest.main()