# REVIEW-RESULT - int-1312b

VERDICT: MERGE-WITH-NITS

Independent review of `git diff 7446aafbfa..HEAD` (6 files: the three serve test files +46/-20 from the manager's merge d5d3e01c42; `REPORT-int-1312a.md` + `REVIEW-RESULT.md` dropped at 580a960e3c; `REPORT-int-1312b.md` added at ce750f29c2) against PLAN-int-1312b.md and REPORT-int-1312b.md, every claim re-verified first-hand. All runs CPU only - no CUDA/HIP test binaries, no engine, no nvidia-smi - one at a time, logs under scratch/review1312b/.

## Findings

No high or medium finding.

Low:

* L1 - REPORT-int-1312b.md:57-60's tally claim is stale against the final HEAD. The report says the tools suite's tally "with the cleanup applied is the two inherited rename-gate failures only" - true only at the moment of the module re-run it cites (scratch/int1312b/repo_tidy_after.log, "Ran 1 test OK"), which happened BEFORE the report was committed. At final HEAD the tools suite's third failure is `test_repo_tidy.RepoTidy.test_no_task_files_tracked` failing on `REPORT-int-1312b.md` itself being tracked: my run's assertion message is `['REPORT-int-1312b.md'] != []` (tools/test_repo_tidy.py:22; failure block scratch/review1312b/tools-suite.log:1869-1883). Same shape as the int-1312a review's N2. The report's section 5 (REPORT-int-1312b.md:70-72) does disclose the commit deviation, so this is a stale tally claim, not a hidden consequence; for the manager, untracking belongs to the rc final commit (3f0bdc9dc1 precedent).
* L2 - inherited, not a regression of this merge: the rename gate is red at HEAD. `test_rename_upstream.RealTree.test_check_passes_over_the_worktree` (tools/test_rename_upstream.py:421) and `test_internal_tool_check_passes_over_the_worktree` (:426) both fail. First-hand: `tools/saguaro/rename_upstream.py --check` rc 1, "CHECK FAILED: 1 file(s) would change, e.g.: tools/test_check_non_linux.py" (scratch/review1312b/rename_check_head.log); `rename_internal_maya.py --check` rc 1 naming the same file (tools-suite.log:1855-1867). Root cause as the report states: tools/test_check_non_linux.py:27,50,53,55,63 embeds the `strata::kernels` fixture naming on purpose and tools/saguaro/rename_rules.py's exception list (:246 on, mask_exceptions at :387) has no entry for it. Inherited from the int-1312a merge (int-1312a review N1); `tools/` is 0-line in this diff (verified). The report's remedy (fold the exception-list entry before the release gate) is accurate; correctly flagged for the manager, not fixed on a staging plan.
* L3 - observation: `wait_gone` (serve/test_starting.py:72-81) polls every 0.2 s, adding up to +0.2 s of detection latency over the old blocking `p.wait()`; the two fixed assertLess bounds - serve/test_starting.py:460 (< 12 s) and :496 (< 20 s) - now measure exit latency including that poll lag. The bounds held under the branch's stress runs (load 115-145, cc8bcd3bd0's report); theoretical flake margin only; the bounds and their tuples are unchanged.
* L4 - observation: the tearDown reaps changed from `p.wait(10)` (raises TimeoutExpired, erroring the test, if the budget expired) to `wait_gone(p, 10)` (returns None, cleanup proceeds) - serve/test_starting.py:393, serve/test_load_crash.py:302, serve/test_switch.py:118. SIGKILL is unignorable outside D-state, and the following assertions still catch functional regressions; a slightly more forgiving cleanup, not a weakened assertion.
* L5 - observation: `real_wait_s`'s scaling arithmetic (serve/test_starting.py:59-69) has no direct unit test; it is exercised end-to-end by every RealStart/RealCrash/SwitchStart wait (wait_health at serve/test_starting.py:419, serve/test_load_crash.py:326, serve/test_switch.py:133; every exit through wait_gone) and by the branch's stress runs. Adequate for a test helper.

Observations:

* I1 - the int-1312a N3 sha256-cache rotation did not fire in my tools run either: test_setup_ling and test_setup_hy4 are not among the three failures. Third rotation outcome observed; the environment question stays open, carried in the report (REPORT-int-1312b.md:82-83).
* I2 - the plan's literal tools-suite command fails on the loader on this tree, verified first-hand: `discover -s tools -t .` raises ImportError "Start directory is not importable" (Python 3.13; tools/__init__.py confirmed absent from git ls-tree); the equivalent `discover -s tools` ran it. The deviation claim is accurate, matching int-1312a.
* I3 - the report's mangonel citations are exact: at base 7446aafbfa the `p.wait(15)` sat at serve/test_starting.py:451 and serve/test_load_crash.py:348 (verified with git show) - the two lines that raised subprocess.TimeoutExpired under load.
* I4 - the plan says "the two changed modules alone"; the merge changed three files. The coder ran the two named modules (the report's section 2); the branch's own report ran all three alone and under stress; I ran all three alone (test_switch 13 OK, scratch/review1312b/test_switch.log). The intent is met.
* I5 - the "FAIL: the on arm's mean KL ..." line at tools-suite.log:126 is test stdout (a verdict-path exercise), not a unittest failure: the run's summary is failures=3 and the three failure headers are at :1797, :1855, :1869.

## What is verified sound (file:line)

* Merge provenance: d5d3e01c42's parents are 7446aafbfa + cc8bcd3bd0, merge-base 71b8f7b5ca; the merge's diff against its first parent is exactly the branch's own three test files (+46/-20); `git diff cc8bcd3bd0..d5d3e01c42` over those files is 0 lines - byte-identical, no evil-merge drift. The branch's REPORT-serve-real-tests-load.md is not in the merge tree (tests only, per the plan); the residual branch-tip-vs-merge diff is exactly the mainline's own post-branch-point files.
* Tests only: `git diff 7446aafbfa..HEAD -- tools/ serve/server.py serve/qfn_engine.py saguaro.py engines/` is empty; VERSION stays 1.3.11. The generated file serve/qfn_engine.py is untouched - no source+generator path needed.
* No assertion weakened, nothing answered->refused: every expected tuple is byte-identical to base (serve/test_starting.py:452,459,477,481,495,506; serve/test_load_crash.py:348,356; serve/test_switch.py:166); wait_gone's None-on-expiry fails the same assertIn/assertEqual (docstring serve/test_starting.py:74-75); my runs leave all three modules and the whole serve suite green.
* Feature-OFF behaviour: unchanged - product code is 0-line; the diff touches test waits only.
* Locks/threads/stdout: no locks introduced, no new threads; children's stdout stays in PIPE read via communicate(); the helpers print nothing - no interleaving surface. The wait deadlines moved time.time() -> time.monotonic() (serve/test_starting.py:419, serve/test_load_crash.py:326, serve/test_switch.py:133) - clock-jump proof, an improvement.
* real_wait_s matches the branch plan's REAL_WAIT_S: floor itself, `max(floor, floor * load / cpus * 4)`, 120 s ceiling, 0.2 s poll, read at wait start (serve/test_starting.py:59-69); OSError on getloadavg and None cpu_count guarded (:63-66).
* No secrets, no out-of-repo paths introduced (diff scan clean; the tempfile usage is pre-existing and unchanged).
* Named-path commits: 580a960e3c touches exactly the two dropped task files, ce750f29c2 exactly REPORT-int-1312b.md; no Co-Authored-By / Claude-Session / Assisted-by trailer lines in the range (anchored grep: 0).
* The report's run counts reproduce exactly: test_load_crash 18 OK (mine 4.851 s vs reported 4.790 s), test_starting 24 OK (27.549 s vs 27.693 s), serve suite 2068 OK skipped=24 rc 0 (mine 1205.4 s vs 1285.7 s), tools suite 3067 tests, 3 failures + 44 skips (647.4 s vs 642.1 s). The two named tests - RealCrash.test_a_direct_start_stands_with_the_crash_page and RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config - pass ("ok" in scratch/review1312b/test_load_crash.log, test_starting.log).

## Plan conformance (PLAN-int-1312b.md)

1. "Base: int-1312a" - done. Base 7446aafbfa is the int-1312a line's tip; the merge's first parent is it.
2. "Merge saguaro/q1-serve-real-tests-load (passed review: tests only)" - done (d5d3e01c42, the manager's merge; the coder verified it rather than redoing it, per the int-1312a precedent - I re-verified the verification: provenance above, tests-only, branch report dropped).
3. "Run the two changed modules alone" - done. Coder: test_load_crash 18 OK, test_starting 24 OK. My re-runs: both OK including the two named tests, plus test_switch 13 OK (the third changed file; I4).
4. "then the serve suite + tools suite" - done. Serve: 2068 tests OK (skipped=24), rc 0. Tools: 3067 tests, 3 failures + 44 skips - the two inherited rename-gate failures (L2) and the tracked-report consequence (L1); no merge regression, the merge touched only serve/. The literal command's loader failure is real and disclosed (I2).
5. "Remove task files from the tree" - done for the previous line's files (580a960e3c: REPORT-int-1312a.md, REVIEW-RESULT.md; git ls-files confirms).
6. "REPORT-int-1312b.md untracked" - NOT done as written: the report is tracked, committed at ce750f29c2 per the task message ("write and commit"), disclosed at REPORT-int-1312b.md:70-72. I rule this NOT FIX-FIRST, and state the reasoning so the manager can overrule: nothing is missing or deferred - the report exists and its content verifies - and the conflict is plan-vs-task-message, which this chain has already adjudicated twice on exactly this point: the int-1312a review's N2 (7446aafbfa) ruled the instructed report-commit "not FIX-FIRST, untracking belongs to the rc final commit" (3f0bdc9dc1), and int-p9a O2 called it "the manager's policy call". The brief's FIX-FIRST trigger targets required items skipped or deferred; item 6's substance (the report written and verified) is done, its form follows the task message over the plan. The concrete consequence (test_repo_tidy red at HEAD) is L1, flagged for the manager; the remedy is one `git rm --cached` at the rc final commit, no code change.

No other item missing or deferred; no test changed from answered to refused/fails; no assertion weakened - the brief's FIX-FIRST terms are not met (item 6 is a disclosed plan-vs-task-message conflict with settled precedent, not skipped work).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py are absent from this worktree - verified; the diff touches neither SPEC rules nor the lint tool).

## GPU list for the manager

* This merge changes test waits only: no GPU test was run here and none is owed by it - the serve suite, including the real-subprocess serve tests with mock engines, ran green CPU-only. The standing GPU lists of the earlier lines are unchanged.
* Fold the `strata::kernels` exception-list entry into tools/saguaro/rename_rules.py before the release gate (L2).
* test_repo_tidy is red at HEAD solely on the tracked report/review files (L1) - untrack at the rc final commit per 3f0bdc9dc1.
* The N3 sha256-cache rotation (sha256_checked's size+mtime_ns memory on ZFS) remains an open environment question; it fired in neither of the last two runs (I1).

## Reviewer compliance

REVIEW-RESULT.md is the only file written; committed by named path (`git add -f` past the shared info/exclude, which names it at line 42 - the house pattern the prior reviews 7446aafbfa and b7a3aad87f followed); no other file edited or committed, never `git add -A`. Runs: /opt/llm/saguaro/.venv/bin/python only, CPU only, one at a time (logs scratch/review1312b/: test_load_crash.log, test_starting.log, test_switch.log, serve-suite.log, tools-suite.log, rename_check_head.log); no GPU, no engine, no nvidia-smi. Relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked. No Co-Authored-By / Claude-Session / Assisted-by lines.