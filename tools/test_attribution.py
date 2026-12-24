"""tools/test_attribution.py - job A8 of the Maya attribution plan (ref/PLAN-maya-attribution.md): the guard so the
credits do not creep back.  A line fails the lint when it carries `Project Maya`, the peasant-smith name (as the
person's name or as the HF owner `peasantsmith`), `mw00` or `buymeacoffee`, outside the plan's allowlist:
LICENSES/THIRD-PARTY (the MIT floor - the one place the required copyright lines live, job A1), the HF repo-id form
`peasantsmith/...` (the download data - the quant files' published source, Q2/Q4), CHANGELOG.md's released sections
(history, left alone per (e)/Q1), docs/release-notes-* and docs/design/ (history and internal design records, left
alone per (e)), the rename tools (they must spell the old names: tools/saguaro/rename_*.py and their test), the
task papers (Q12: the root-level REPORT-*, REVIEW-RESULT, ROADMAP-*, DESIGN-*, INT-*-LIST records - not edited, not
shipped, out of the 1.4.0 import), and this module itself (it must spell the patterns it guards).  The quant ids
Maya-L/M/S/XS/S24/S-v2 stay as ids (Q2): no pattern matches them, so they never trip the lint - only owner prose
around them does.

Warn-only for now: the scan reports its findings and passes - ENFORCE flips at P7's end, when A1-A4 have landed and
the tree is clean.  Until then the findings are what the attribution jobs (A1-A4) still owe; the report is in
REPORT-attr-lint.md.

    python -m unittest tools.test_attribution -v
    python tools/test_attribution.py --check
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ENFORCE = False        # (warn-only for now: the plan enforces A8 at P7's end, after A1-A4 have landed)

PATTERNS = (
    ("project-maya", re.compile(rb"project maya", re.IGNORECASE)),
    ("peasant-smith", re.compile(rb"peasant[\s_-]*smith", re.IGNORECASE)),
    ("mw00", re.compile(rb"mw00", re.IGNORECASE)),
    ("buymeacoffee", re.compile(rb"buymeacoffee", re.IGNORECASE)),
)

SELF = "tools/test_attribution.py"
CHANGELOG = "CHANGELOG.md"
CHANGELOG_RELEASED = re.compile(rb"^### Saguaro ", re.MULTILINE)   # (the first released entry ends the intro)


def allowed_path(rel):
    """the plan's allowlisted paths: the required notice, the history papers, the rename tools (which must spell the
    old names), the task papers (Q12: not edited, not shipped, out of the 1.4.0 import), and this module (which must
    spell the patterns it guards)"""
    if rel in ("LICENSES/THIRD-PARTY", "tools/test_rename_upstream.py", SELF):
        return True
    if fnmatch(rel, "docs/release-notes-*.md"):
        return True
    if rel.startswith("docs/design/"):
        return True
    if fnmatch(rel, "tools/saguaro/rename_*.py"):
        return True
    if is_task_paper(rel):
        return True
    return False


def is_task_paper(rel):
    """Q12's task papers - the root-level task records (REPORT-*, REVIEW-RESULT, ROADMAP-*, DESIGN-*, INT-*-LIST):
    not edited, not product, and the 1.4.0 import commit excludes every one of them, so the guard watches the
    product, not the papers about it"""
    return ("/" not in rel and (fnmatch(rel, "REPORT-*.md") or rel == "REVIEW-RESULT.md"
                                or fnmatch(rel, "ROADMAP-*.md") or fnmatch(rel, "DESIGN-*.md")
                                or fnmatch(rel, "INT-*-LIST.md")))


def flagged(rel, lineno, line, changelog_released_from=None):
    """the pattern names a line trips, allowlist applied; `changelog_released_from` is the 1-based first line of
    CHANGELOG.md's released sections (None for other files, or a CHANGELOG without a released-entry header)"""
    if allowed_path(rel):
        return []
    if rel == CHANGELOG and changelog_released_from is not None and lineno >= changelog_released_from:
        return []
    hits = set()
    for name, rx in PATTERNS:
        for m in rx.finditer(line):
            if name == "peasant-smith" and line[m.end():m.end() + 1] == b"/":
                continue            # (the HF repo-id form peasantsmith/... - download data, Q2/Q4)
            hits.add(name)
    return sorted(hits)


def tracked_files():
    """every tracked path, in git's order; the untracked scratch/ and ref/ papers are not the product.  None when
    the tree is not a git checkout (a source archive has nothing tracked to lint)"""
    got = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if got.returncode != 0:
        return None
    return [p.decode("utf-8", "replace") for p in got.stdout.split(b"\0") if p]


def scan():
    """every violation in the tracked tree as (rel, lineno, pattern, line text); binary files are skipped the way
    git skips them (a NUL in the first 8 KB), gitlinks have nothing to lint; None off a git checkout"""
    files = tracked_files()
    if files is None:
        return None
    out = []
    for rel in files:
        try:
            data = (ROOT / rel).read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        released_from = None
        if rel == CHANGELOG:
            m = CHANGELOG_RELEASED.search(data)
            released_from = data.count(b"\n", 0, m.start()) + 1 if m else None
        for lineno, line in enumerate(data.split(b"\n"), 1):
            for name in flagged(rel, lineno, line, released_from):
                out.append((rel, lineno, name, line.decode("utf-8", "replace")[:200]))
    return out


def report(violations):
    """the summary the test and --check print: totals per pattern and the worst files"""
    by_pattern, by_file = {}, {}
    for rel, _lineno, name, _text in violations:
        by_pattern[name] = by_pattern.get(name, 0) + 1
        by_file[rel] = by_file.get(rel, 0) + 1
    lines = [f"attr-lint: {len(violations)} violations in {len(by_file)} tracked files "
             f"({'ENFORCED' if ENFORCE else 'warn-only'}; the fails come at P7's end)"]
    for name, _rx in PATTERNS:
        lines.append(f"  {name}: {by_pattern.get(name, 0)}")
    for rel, n in sorted(by_file.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        lines.append(f"  {n:4d}  {rel}")
    return "\n".join(lines)


class Patterns(unittest.TestCase):
    def test_the_credits_are_caught(self):
        for line in ("built on Project Maya and Strata",
                     "created and led by Peasant Smith",
                     "peasantsmith's Maya quants",
                     "see github.com/mw00/project-maya",
                     "Support Project Maya: buymeacoffee.com/peasantsmith"):
            self.assertTrue(flagged("docs/x.md", 1, line.encode()), line)

    def test_ids_and_compat_names_are_not(self):
        for line in ("the Maya-L quant", "Hy4-Flash-Maya-S-IQ2_S", "the maya-ds4 binary",
                     "~/.config/project-maya/calibration.json", "the MAYA_BUILD_TESTS option",
                     "Copyright (c) 2026 Niko1221 and the Strata contributors"):
            self.assertEqual([], flagged("docs/x.md", 1, line.encode()), line)


class Allowlist(unittest.TestCase):
    def test_the_allowed_paths(self):
        for rel in ("LICENSES/THIRD-PARTY", "docs/release-notes-1.2.6.md", "docs/design/arch14/x.md",
                    "tools/saguaro/rename_rules.py", "tools/saguaro/rename_internal_maya.py",
                    "tools/test_rename_upstream.py", SELF):
            self.assertEqual([], flagged(rel, 3, b"built on Project Maya (mw00)"), rel)

    def test_task_papers_are_allowed_root_level_only(self):
        for rel in ("REPORT-attr-lint.md", "REPORT-int-p3d.md", "REVIEW-RESULT.md", "ROADMAP-q36.md",
                    "DESIGN-qwen4-dflash2.md", "INT-136-LIST.md"):
            self.assertEqual([], flagged(rel, 3, b"built on Project Maya (mw00)"), rel)
        self.assertTrue(flagged("bench/results/REPORT-x.md", 1, b"built on Project Maya"))   # (not a root paper)
        self.assertTrue(flagged("docs/REPORT-x.md", 1, b"built on Project Maya"))

    def test_repo_ids_stay_data(self):
        self.assertEqual([], flagged("saguaro.py", 1, b'"repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF"'))
        self.assertEqual(["peasant-smith"], flagged("saguaro.py", 1, b"peasantsmith's Maya quants"))

    def test_changelog_released_sections_only(self):
        self.assertEqual([], flagged(CHANGELOG, 30, b"... Project Maya ...", changelog_released_from=22))
        self.assertEqual(["project-maya"], flagged(CHANGELOG, 19, b"... Project Maya ...",
                                                   changelog_released_from=22))


class Tree(unittest.TestCase):
    def test_warn_only_until_P7(self):
        self.assertFalse(ENFORCE, "the plan flips ENFORCE at P7's end, once A1-A4 have landed")

    def test_tree_scan(self):
        violations = scan()
        if violations is None:
            raise unittest.SkipTest("not a git checkout: nothing tracked to lint")
        print(report(violations))
        if ENFORCE:
            self.assertEqual([], [(rel, lineno, name) for rel, lineno, name, _ in violations])
        else:
            for rel, _lineno, _name, _text in violations:
                self.assertFalse(allowed_path(rel), rel)      # (the allowlist holds: nothing reported is allowed)


def check_main():
    """--check: the scan and its summary; nonzero only once ENFORCE is on and the tree is dirty"""
    violations = scan()
    if violations is None:
        print("attr-lint: not a git checkout, nothing tracked to lint")
        return 0
    print(report(violations))
    if ENFORCE and violations:
        for rel, lineno, name, text in violations:
            print(f"  {rel}:{lineno}: {name}: {text}")
        return 1
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_main())
    unittest.main()