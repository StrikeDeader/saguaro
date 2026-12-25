#!/usr/bin/env python3
"""tools/review_lint.py - the review conformance lint (ref/PLAN-migration.md P0 item 5; SPEC VER-6).

A migration review (REVIEW-RESULT.md) must carry the template's two conformance pieces - the "rules checked"
line (VER-6a: the spec rules the review checked against, named) and the "Plan conformance" table (VER-6b: every
numbered item the PLAN requires, each marked done (commit) or missing). A review that skips them is how the Paul
fix passed while items A, C and E went unchecked (SPEC-saguaro.md VER-6), and R24 is the risk this closes: a
review passing a change that skips required plan items.

The lint fails (exit 1) when the review

  * has no "Plan conformance" table (the heading with no table under it, or a table with no item rows),
  * has no verdict line the lint recognises - a bare or `verdict:`-labelled MERGE / MERGE-WITH-NITS /
    FIX-FIRST, with an optional blockquote (`>`), bullet (`-`/`*`/`+`) or bold (`**`) prefix (p0-review-lint
    MEDIUM-1 + INFO-1: a prefixed verdict used to be invisible, its missing-row check skipped with it, and
    a review with no verdict at all passed),
  * carries a MERGE or MERGE-WITH-NITS verdict while any conformance row says missing or deferred - a required
    item missing or deferred makes the verdict FIX-FIRST, never a merge verdict (VER-6), or
  * has no "rules checked" line.

It prints the failing reason in one line ("FAIL: <reason>"), or "OK" when the review passes; exit codes are 0
(pass) and 1 (fail). CPU only, no engine, no GPU: it reads one text file and matches it.

    python tools/review_lint.py [REVIEW-RESULT.md]

The path defaults to REVIEW-RESULT.md in the working directory; the supervisor (sup/) calls it per review it
queues - see docs/LINTS.md.
"""
import re
import sys
from pathlib import Path

# a verdict line: bare ("MERGE") or labelled ("VERDICT: FIX-FIRST"); MERGE-WITH-NITS must be tried before MERGE.
# p0-review-lint MEDIUM-1: an optional blockquote / bullet / bold prefix counts ("> VERDICT: MERGE", "- MERGE",
# "**MERGE**" were invisible before - the verdict read as absent and the row check was skipped with it); the
# separator class takes the bold label's closing "**" ("**VERDICT:** MERGE")
VERDICT = re.compile(r"^\s*(?:>\s*)*(?:[-*+]\s*)?(?:\*\*)?\s*(?:verdict[\s:*\-]*)?"
                     r"(MERGE-WITH-NITS|MERGE|FIX-FIRST)\b", re.IGNORECASE)
MERGE_VERDICTS = {"merge", "merge-with-nits"}
HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
PLAN_CONFORMANCE_HEADING = re.compile(r"^\s{0,3}#{1,6}\s.*\bplan[\s-]+conformance\b", re.IGNORECASE)
SEPARATOR_CELL = re.compile(r"^:?-+:?$")
BAD_ROW = re.compile(r"\b(missing|deferred)\b", re.IGNORECASE)
RULES_CHECKED = re.compile(r"rules[\s-]+checked", re.IGNORECASE)


def _is_table_row(line):
    return line.lstrip().startswith("|")


def _is_separator_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(SEPARATOR_CELL.match(c) for c in cells)


def _row_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def find_verdict(lines):
    """the review's verdict as the lint knows it ("merge", "merge-with-nits", "fix-first"), or None."""
    for line in lines:
        m = VERDICT.match(line)
        if m:
            return m.group(1).lower()
    return None


def find_plan_conformance_rows(lines):
    """the data rows of the table under the "Plan conformance" heading, as (line number, cells) pairs;
    None when the file has no such table at all, [] when the heading exists but the table has no item rows."""
    start = None
    for i, line in enumerate(lines):
        if PLAN_CONFORMANCE_HEADING.match(line):
            start = i + 1
            break
    if start is None:
        return None
    i = start
    while i < len(lines):
        line = lines[i]
        if HEADING.match(line):
            break
        if _is_table_row(line) and i + 1 < len(lines) and _is_separator_row(lines[i + 1]):
            rows = []
            j = i + 2
            while j < len(lines) and _is_table_row(lines[j]):
                rows.append((j + 1, _row_cells(lines[j])))
                j += 1
            return rows
        i += 1
    return None


def lint(text):
    """the review's text -> None when it passes the lint, else the one-line failing reason."""
    lines = text.splitlines()

    rows = find_plan_conformance_rows(lines)
    if rows is None:
        return 'no "Plan conformance" table'
    if not rows:
        return '"Plan conformance" table has no item rows'

    verdict = find_verdict(lines)
    if verdict is None:
        # (p0-review-lint INFO-1: a review with no recognisable verdict passed the lint - the row check was
        #  skipped silently with the verdict; a review must state its verdict)
        return ("no verdict line: a bare MERGE / MERGE-WITH-NITS / FIX-FIRST, or a 'verdict:'-labelled one "
                "(an optional > / bullet / bold prefix counts)")
    if verdict in MERGE_VERDICTS:
        for lineno, cells in rows:
            m = BAD_ROW.search(" | ".join(cells))
            if m:
                return f'verdict {verdict.upper()} but the Plan conformance row at line {lineno} says "{m.group(1).lower()}"'

    if not any(RULES_CHECKED.search(line) for line in lines):
        return 'no "rules checked" line'

    return None


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else Path("REVIEW-RESULT.md")
    if not path.is_file():
        print(f"FAIL: {path} not found")
        return 1
    reason = lint(path.read_text(errors="replace"))
    if reason:
        print(f"FAIL: {reason}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))