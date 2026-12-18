# REPORT-int-1312b - the load-tolerant real-subprocess serve tests merged onto int-1312a; suites run, task files out

Branch `saguaro/q1-int-1312b`, base `7446aafbfa` (the int-1312a line's tip: the two 1.3.12 staging merges plus
its report and review). The plan carried out step by step; every run CPU only - no CUDA/HIP test binaries, no
engine, no `nvidia-smi`; the two changed modules run alone, then the serve suite, then the tools suite, one at a
time; logs under `scratch/int1312b/`; named-path commits, never `git add -A`; no `cd`, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; no questions asked; worktree only, relative paths only.

## 1. The merge (already committed by the manager; verified here, not redone)

HEAD at run start was already `d5d3e01c42` "Merge saguaro/q1-serve-real-tests-load into saguaro/q1-int-1312b"
(parents `7446aafbfa` + `cc8bcd3bd0`, the branch tip). Verified rather than redone, per the int-1312a
precedent: the merge's diff against its first parent is exactly the branch's own diff from the merge-base
`71b8f7b5ca` for the three test files - `serve/test_load_crash.py` (+6/-6), `serve/test_starting.py`
(+35/-9), `serve/test_switch.py` (+5/-5), 46 insertions / 20 deletions total - and `git diff cc8bcd3bd0
d5d3e01c42` over those three files is 0 lines (byte-identical, no evil-merge drift). The only branch file not
in the merge tree is the branch's own `REPORT-serve-real-tests-load.md` (dropped, as the plan wants: tests
only). `git ls-files` after the merge named no `serve-real-tests-load` task file. No conflict existed to
resolve; the merge step needed no new commit.

What the merged tests do (from the branch's own report, re-verified by the runs below): the two real-subprocess
serve tests that raised `subprocess.TimeoutExpired` under load on mangonel (12-18 in the int-1312a / int-p6b
serve runs) - `test_load_crash.py` RealCrash's `test_a_direct_start_stands_with_the_crash_page` and
`test_starting.py` RealStart's `test_a_failed_load_stands_with_the_error_and_offers_the_last_config` - plus
`test_switch.py` SwitchStart (the same WRAPPER pattern) now use `real_wait_s()`/`wait_gone()` instead of the
fixed 15/20/30 s waits: load-scaled budget `max(floor, 15 * loadavg / cpus * 4)` capped at 120 s, each wait's
original span as its floor, polling every 0.2 s. Tests only: no server change, no engine change,
`serve/qfn_engine.py` and `engines/qfn/serve/server.py` untouched.

## 2. The two changed modules, alone (CPU only)

* `serve.test_load_crash` - 18 tests, 4.790 s, OK (scratch/int1312b/test_load_crash.log).
* `serve.test_starting` - 24 tests, 27.693 s, OK (scratch/int1312b/test_starting.log).

Both include the plan's two named tests; both pass in seconds on this idle box, as the fix's design intends
(every wait polls, so the budget scales down, not up, on a fast host).

## 3. The serve suite

`python -m unittest discover -s serve -t .` - 2068 tests in 1285.7 s, OK (skipped=24), rc 0
(scratch/int1312b/serve-suite.log). The three merged-in modules ran inside it green. Only output noise: three
`ResourceWarning: unclosed file` lines from interpreter shutdown - pre-existing, unrelated to the merge.

## 4. The tools suite

The plan's literal `discover -s tools -t .` still fails on the loader on this tree (Python 3.13 needs an
`__init__.py` in the start dir when `-t != -s`; `tools/` never had one - int-1312a deviation 2, re-confirmed),
so the equivalent `python -m unittest discover -s tools` ran it: 3067 tests in 642.1 s, 3 failures + 44 skips
(scratch/int1312b/tools-suite.log). All three failures are the int-1312a review's inherited set - no merge
regression, the merge touched only `serve/`:

* `test_rename_upstream.RealTree` x2 (`test_check_passes_over_the_worktree`,
  `test_internal_tool_check_passes_over_the_worktree`) - review N1: the merged-in `tools/test_check_non_linux.py`
  embeds C++ naming `strata::kernels` on purpose and has no entry in `tools/saguaro/rename_rules.py`'s exception
  list; inherited from the int-1312a merge, the house remedy is the exception-list entry, flagged for the
  manager, not fixed here (staging plan, tools untouched by this merge).
* `test_repo_tidy.RepoTidy.test_no_task_files_tracked` - review N2: it failed because `REPORT-int-1312a.md` and
  `REVIEW-RESULT.md` were tracked (the previous run's instructed report-commit deviation). The plan's next step
  removes them; re-ran the module alone after the removal - 1 test, OK (scratch/int1312b/repo_tidy_after.log),
  so the suite's tally with the cleanup applied is the two inherited rename-gate failures only.

The int-1312a review's N3 (the sha256 cache failure rotating between `test_setup_ling`/`test_setup_hy4` on this
box's ZFS) did not fire in this run - the third observed rotation outcome, consistent with N3's analysis; the
files are 0-line vs base either way.

## 5. Task files out; report committed per the task message

`git rm REPORT-int-1312a.md REVIEW-RESULT.md`, committed as `580a960e3c` - `git ls-files` now names no agent
task file anywhere in the tree. `MERGE-STATUS.md` and `.merge-rc` left untracked as found (the int-p9a /
int-1312a precedent). The plan says this report untracked; the task message says write and commit - committed
per the task message, force-added by named path past the shared `info/exclude` (which names this file at line
1801), the house pattern int-1312a and the rc-chain's reports followed; the deviation is disclosed here.
VERSION untouched: 1.3.11.

## 6. Owed to the manager (GPU - none run here, by instruction)

* No GPU test was needed or owed by this merge: it changes test waits only; the serve suite (which includes the
  real-subprocess serve tests with mock engines) ran CPU-only green. The standing GPU lists of the earlier
  lines are unchanged by this merge.
* The inherited rename-gate red (N1 above): the manager should fold the `strata::kernels` exception-list entry
  into `tools/saguaro/rename_rules.py` before the release gate.
* The N3 sha256-cache flake class (`sha256_checked`'s size+mtime_ns memory on ZFS, saguaro.py) remains an open
  environment question from int-1312a; it rotated to neither setup test in this run.

## 7. Files changed in this run

* Removed: `REPORT-int-1312a.md`, `REVIEW-RESULT.md` (commit `580a960e3c`).
* Added: `REPORT-int-1312b.md` (this file, force-added by name).
* Nothing else: no code, no test, no engine file edited; `serve/qfn_engine.py` untouched; scratch logs under
  `scratch/int1312b/` (untracked); no Co-Authored-By / Claude-Session / Assisted-by lines.