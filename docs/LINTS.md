# Review conformance lint

`tools/review_lint.py` is the review conformance lint of the migration plan (P0 item 5; SPEC-saguaro.md VER-6).
It closes R24 - "a review passes a change that skips required plan items" - by failing a REVIEW-RESULT.md that
skips the template's conformance pieces. The 12-15 root cause behind VER-6 was a review that passed the Paul fix
while it skipped the plan's binding items; every migration review must therefore carry the two pieces the lint
checks for.

## What it fails on

The lint reads one review file and fails (exit 1) when:

- there is no **Plan conformance** table - no `## Plan conformance` heading with a markdown table under it, or a
  table with no item rows. The table is VER-6b's list: every numbered item the PLAN requires, each marked done
  (commit) or missing.
- the verdict is **MERGE** or **MERGE-WITH-NITS** while any table row says `missing` or `deferred`. A required
  item missing or deferred makes the verdict FIX-FIRST, never a merge verdict (VER-6), so the combination is the
  bug the lint exists for. FIX-FIRST with a missing row is the legal pairing and passes this check.
- there is no **rules checked** line - any line naming the spec rules the review checked against (VER-6a), e.g.
  `Rules checked: VER-6, R10, R24`.

The first failing check, in the order above, is printed as the one line `FAIL: <reason>` (the verdict/row reason
names the row's line number); a review that passes prints `OK`. Exit codes are 0 (pass) and 1 (fail), including
a review file that does not exist.

## Calling it

From the repo root, per review:

```
python tools/review_lint.py path/to/REVIEW-RESULT.md
```

The path argument defaults to `REVIEW-RESULT.md` in the working directory. The supervisor (sup/) calls it on
every review it queues, before the review's verdict reaches the manager: rc 0 lets the review stand, rc 1 sends
the one-line reason to sup/events.log and the review back to its reviewer for the conformance pass. The wiring
into sup/ is the manager's; the contract is the exit code plus the one line on stdout.

The lint is CPU-only - it reads one text file and matches it; no engine, no GPU. Its tests are
`tools/test_review_lint.py` (the plan's four samples - pass, missing table, MERGE with a missing row, missing
rules line - plus the verdict/row edges and the CLI's exit codes and one-line output).