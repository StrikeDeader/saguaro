# REPORT-int-1312c - serve-child-exit-hang onto int-1312b: merge verified, the review's nits folded, the backgrounded serve suite green on the two Real* tests

Branch `saguaro/q1-int-1312c`, base `f8505488ba` (the int-1312b line's tip: its review). The plan carried out step by
step; every run CPU only - no CUDA/HIP test binaries, no engine, no real NVML (every reader child ran against a stub
library with zero NVML symbols), no GPU load; logs under `scratch/int1312c/`; named-path commits, never `git add -A`;
no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked; worktree only, relative paths
only (the task's one exception: `/opt/llm/saguaro/.venv/bin/python`, 3.13.5).

## 1. The merge (already committed by the manager; verified here, not redone)

HEAD at run start was already `e645797028` "Merge saguaro/q1-serve-child-exit-hang into saguaro/q1-int-1312c"
(parents `f8505488ba` + `8ce25a2e5d`, the branch tip; merge-base `d5d3e01c42`), recorded in MERGE-STATUS.md (left
untracked as found, with `.merge-rc`). Verified rather than redone, per the int-1312a/int-1312b precedent:

* The merge's diff against its first parent is exactly the branch's code: `serve/telemetry.py` (+24, `end_readers`),
  `serve/test_telemetry.py` (+140, ReaderOnExit), `serve/test_starting.py` (+10) and `serve/test_load_crash.py` (+9,
  the WRAPPER signal restores); `git diff 8ce25a2e5d e645797028` over those four files is 0 lines - byte-identical,
  no evil-merge drift.
* The branch's task files were dropped by the merge: `REPORT-serve-child-exit-hang.md` is not in the tree, and
  `REVIEW-RESULT.md` (both the base's int-1312b review version and the branch's) is gone - `git ls-files` after the
  merge named only `REPORT-int-1312b.md`.
* What the branch carries is what the plan names: the Real*/switch WRAPPERs restore SIGINT/SIGHUP to SIG_DFL in the
  child before `serve.server` is imported (serve/test_starting.py:342-349, serve/test_load_crash.py:269-275;
  test_switch imports the WRAPPER, so it is covered) - the same trap test_stop.py's `signals_default` guards - and
  the telemetry reader child is ended by its server's exit, bounded (serve/telemetry.py:187-207, atexit-registered
  at :207).
* No conflict existed to resolve; the merge step needed no new commit. The manager's own suite runs
  (MERGE-STATUS.md): configure/build/ctest PASS; serve-tests 2070, 1 failure
  (`test_stop.ScreenStops.test_maya_killed` - a screen/maya process outliving `gone()`'s 30 s budget,
  serve/test_stop.py:479, a module this line does not touch, 0-line vs base); tools-tests 3067, 8 failures (the
  inherited/known set of section 4 plus load flakes).

## 2. The review's nits, folded as separate commits

The review (REVIEW-RESULT.md at `8ce25a2e5d`, verdict MERGE-WITH-NITS) carries four low nits. The two code nits are
folded here, each its own commit; the other two are addressed by this run or are the manager's:

* **N1 - folded, commit `82a6d656f4`**: the three `os._exit(RESTART_EXIT)` restart paths (`_restart_on_port`
  serve/server.py:5012, `_restart_for_models` :5370, `_restart_after_answer` :11694) skip atexit, so `end_readers`
  never ran there and a reader stuck in a driver call could outlive the restart - the leak class the branch fixes.
  The review's first remedy, one call per path: `telemetry.end_readers()` before `os._exit` (the lazy
  `from serve import telemetry`, this file's house pattern for telemetry). Bounded like the hook everywhere else
  (kill, wait at most grace=2.0 s, go on whatever it does) and a no-op without a reader, so the paths are unchanged
  when telemetry is off; the reader is already in the server's process group, so nothing else about the exit changes.
  The review's alternative (moving the reader-kill into `end_spawned`) would not have covered `_restart_on_port` /
  `_restart_for_models`, which call `close_for_restart`, not `end_spawned`. The same class exists at
  `os._exit(UPDATE_EXIT)` (serve/update.py:345) - not named by the review, left for the manager (open question 1).
* **N4 - folded, commit `9413511242`**: the ReaderOnExit integration test's finally killed the stuck child only
  `if stuck is not None` (serve/test_telemetry.py:603-607), so a failure before the pidfile read (:577-578) would
  kill the wrapper but leave the sleeping child reparented for up to 3600 s. The window was negligible (the stuck
  child writes its pidfile before /health answers 200), but the finally now reads the pidfile itself when `stuck` is
  None and kills that pid with the same bounded SIGKILL the test's own path uses - a no-op when no child started
  (no pidfile) or it is already gone. No assertion changed, the test's flow is untouched.
* **N2** (the branch's report committed where its plan said untracked): moot in the tree - the merge dropped the
  branch's report - and this line's report follows the same adjudicated pattern (section 6).
* **N3** (the two Real* tests in the full suite under load, deferred to the manager): this plan's own next step -
  done in section 3.

py_compile clean on both edited files; no test module was run between the folds and the suite runs - the run rules
bind this coder to the plan's named modules (the full serve suite and the tools suite), and the suites exercise both
folds' modules.

## 3. The full serve suite, in the background (the plan's run)

`LD_LIBRARY_PATH=scratch/nvml-stub setsid nohup python -u -m unittest discover -s serve -t . -v` - the backgrounded
launch the plan asks for ("as the merges do"), which is the exact failure condition: a probe under the same launch
shape (scratch/int1312c/sigprobe.log) shows the process with SIGINT, SIGHUP and SIGQUIT ignored (POSIX leaves them
SIG_IGN for backgrounded runs; nohup adds SIGHUP), which the server children inherit and - by design - keep ignored
(stop_signals, serve/server.py:12142, the review's :12136 before this line's +6). Before the branch's WRAPPER fix
this is what hung the two Real* tests (the int-1312b shape: the stop signal never lands, `wait_gone()` stays None);
with the fix they pass there:

* **Ran 2070 tests in 727.8 s - OK (skipped=24)**, rc 0, no FAIL/ERROR lines
  (scratch/int1312c/serve-tests.log). The box was at load ~25 at launch (uptime); the load-scaled waits absorbed it.
  `-v` (the manager's merge run was not verbose) is for the named evidence the plan asks for.
* The two named tests, by name in the log: `test_a_direct_start_stands_with_the_crash_page
  (serve.test_load_crash.RealCrash...) ... ok` (line 1149) and `test_a_failed_load_stands_with_the_error_and_offers
  _the_last_config (serve.test_starting.RealStart...) ... ok` (line 5217).
* The manager's merge-run failure (`test_maya_killed`) did not reproduce - consistent with its teardown-budget flake
  class in an untouched module.
* CPU-only throughout: the NVML stub (scratch/nvml-stub/libnvidia-ml.so.1, rebuilt for this run: a valid ELF shared
  object with zero NVML symbols - `file` + `nm -D`, and `_open_nvml()` verified first-hand to load it with every
  symbol lookup missing, serve/telemetry.py:347-364) keeps every reader child on the no-driver path; no real NVML
  call anywhere in the run. The 1545 `ResourceWarning: unclosed file` lines are the pre-existing cosmetic noise
  (telemetry's /proc/stat and /proc/cpuinfo reads at serve/telemetry.py:1027/:1044, plus interpreter shutdown) -
  the same noise the int-1312b run recorded.
* Post-run, plain ps (read-only, nothing signalled) shows no wrapper or reader child of this worktree; the box's one
  `--nvml-child` (2 h old, `/opt/llm/saguaro/serve/telemetry.py`) is the live production server's healthy child in
  the main tree - observed, never touched.

## 4. The tools suite

The plan's literal `discover -s tools -t .` still fails on the loader on this tree (Python 3.13 needs an
`__init__.py` in the start dir when `-t != -s`; `tools/` never had one - int-1312a deviation 2, re-confirmed
first-hand this run), so the equivalent `python -m unittest discover -s tools` ran it: **3067 tests in 670.3 s,
3 failures + 44 skips** (scratch/int1312c/tools-tests.log). All three are the known inherited set - no regression
from this line (the merge touched serve/ only; the folds touched serve/server.py and serve/test_telemetry.py):

* `test_rename_upstream.RealTree` x2 (`test_check_passes_over_the_worktree`,
  `test_internal_tool_check_passes_over_the_worktree`) - the int-1312a review's N1: the merged-in
  `tools/test_check_non_linux.py` embeds C++ naming `strata::kernels` on purpose and
  `tools/saguaro/rename_rules.py`'s exception list has no entry; inherited since the int-1312a merge, the manager's
  to fold before the release gate (the house remedy: the exception-list entry, not a reword).
* `test_repo_tidy.RepoTidy.test_no_task_files_tracked` - it failed on `['REPORT-int-1312b.md']` being tracked
  (tools/test_repo_tidy.py:22), the previous line's report. The plan's next step (commit `aa8bf31cd0`) removes it,
  and `git ls-files` piped through the test's own regex names nothing after that commit - the failure clears with
  the removal. This run did not re-run the module alone (the run rules bind it to the plan's named modules; the git
  fact is checkable without a test run) - the int-1312b L1 shape: the suite tally predates the cleanup and the
  report commit. At the final HEAD the same test will name `REPORT-int-1312c.md` itself, tracked per the task
  message - the disclosed deviation's consequence (section 6); the remedy is one `git rm --cached` at the rc final
  commit, the manager's policy call per the three-line precedent (int-1312a N2, int-1312b item 6,
  serve-child-exit-hang N2).
* The line-126 `FAIL: the on arm's mean KL ...` is test stdout (a check tool's output line), not a test failure -
  the summary's 3 are the three named above (the int-1312b review's I5 shape, same line number).
* The int-1312a N3 sha256-cache class (`sha256_checked`'s size+mtime_ns memory on this box's ZFS, saguaro.py) fired
  neither setup test this run - a rotation outcome consistent with N3's analysis (int-1312b saw neither; the
  manager's merge run saw both setup tests). The manager's run's other flakes (`test_p40_sweep_disk` ctrl-c trap,
  `test_setup_tui` x2 - screen/ctrl-c teardown under load) did not reproduce, as in int-1312b. The suite's only
  nvidia-smi contact is `test_alloc_recovery`'s import-time capability probe (tools/test_alloc_recovery.py:46-52,
  read-only, no GPU load; the test itself skips here - no installed model, no maya-*.json).

## 5. Task files out; VERSION untouched

`git rm REPORT-int-1312b.md`, committed as `aa8bf31cd0` - `git ls-files` names no agent task file at that commit
(the merge had already dropped `REVIEW-RESULT.md` and the branch's report). `MERGE-STATUS.md` and `.merge-rc` left
untracked as found (the int-p9a / int-1312a precedent). VERSION untouched: 1.3.11.

## 6. This report: committed per the task message against the plan's "untracked" line - disclosed

The plan says "REPORT-int-1312c.md untracked"; the task message says write and commit. Committed per the task
message, force-added by named path past the shared `info/exclude` (which names this file at line 1843), the house
pattern int-1312a, int-1312b and serve-child-exit-hang followed and their reviews adjudicated (not FIX-FIRST; the
untracking belongs to the rc final commit - the manager's call). The consequence for the tools tally is stated in
section 4.

## 7. GPU tests left to the manager (none run here, by instruction)

1. `serve/test_telemetry.py`'s `test_this_machine` on a real card - it runs the real reader
   (serve/test_telemetry.py:268-276); every run here stubbed NVML, so it took the no-driver path (the review's list
   item 3, carried).
2. The post-run `--nvml-child` leftover check after a real-NVML run - expect none (the leak `end_readers` addresses;
   the main tree `/opt/llm/saguaro` does not carry this fix until it merges). This run's own check: no child of this
   worktree survived (section 3).
3. The inherited rename-gate red (section 4): fold the `strata::kernels` exception-list entry into
   `tools/saguaro/rename_rules.py` before the release gate.
4. N1's sibling: the `os._exit(UPDATE_EXIT)` path (serve/update.py:345) - same atexit-skip class, one-line remedy
   available, not named by the review (open question 1).
5. The rc-final-commit untracking of the committed report files (sections 4, 6).
6. The full serve suite on a loaded GPU machine against the real driver, if the manager wants the suite green with
   real NVML too - this run covered the plan's background-run ask CPU-only with the stub (section 3).

## 8. Files changed in this run

* `serve/server.py` (+6, commit `82a6d656f4` - nit N1: `end_readers()` before `os._exit` in the three RESTART_EXIT
  restart paths).
* `serve/test_telemetry.py` (+5, commit `9413511242` - nit N4: the integration test's finally ends the stuck child
  even if the test failed before the pidfile read).
* Removed: `REPORT-int-1312b.md` (commit `aa8bf31cd0`).
* Added: `REPORT-int-1312c.md` (this file, force-added by name).
* Nothing else: no engine file edited, `serve/qfn_engine.py` untouched (it declares itself the source,
  serve/qfn_engine.py:2; this line's folds touch neither it nor anything generated from it); scratch logs and the
  NVML stub under `scratch/` (untracked); no Co-Authored-By / Claude-Session / Assisted-by lines.

## 9. Open questions (carried and new)

1. The `os._exit(UPDATE_EXIT)` path (serve/update.py:345, after `close_for_restart`) is the same atexit-skip class
   N1 fixes for the restart paths - fold the one-liner at the release or leave it (the review did not name it).
2. Carried from the branch report (verified accurate by its review): a reader stuck in D state cannot be killed
   promptly - `end_readers` bounds the server's wait at 2 s but such a child lingers until the driver call returns
   (nothing in user space fixes that); the ignored-stays-ignored design stands for genuinely detached servers (the
   fix is harness-side); the failed int-1312b runs' launch line is not recorded in the ref (the repro shows the
   identical failure shape); the /proc/cpuinfo ResourceWarning is cosmetic.
3. New observation: every `git commit` in this worktree prints `error: could not open 'REVIEW-RESULT.md': No such
   file or directory` / `Recorded preimage for 'REVIEW-RESULT.md'` - a local hook recording a preimage for the file
   the merge dropped from the tree. Each commit's contents verified correct by `git show --stat` (only the intended
   files); the hook lives outside this worktree, so this run did not inspect it - the manager may want to look.
4. `test_maya_killed`'s 30 s `gone()` budget (serve/test_stop.py:134, :479) failed once under the manager's
   merge-run load and did not reproduce here - a teardown-budget flake class in an untouched module; if it recurs on
   the manager's runs, the budget or the teardown wait is where to look (not this line's subject).