# REVIEW-RESULT.md - int-1312c review: MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**

Read-only review of `git diff f8505488ba3298767f02b1190d82bc4e2f08de90..HEAD` (HEAD 49ec0f3205; 8 files,
+373/-151: serve/server.py +6, serve/telemetry.py +24, serve/test_telemetry.py +145, serve/test_starting.py +10,
serve/test_load_crash.py +9, REPORT-int-1312b.md -90, REPORT-int-1312c.md +179, REVIEW-RESULT.md -61 - the base's
int-1312b review, dropped by the merge) against PLAN-int-1312c.md and REPORT-int-1312c.md, every load-bearing claim
re-verified first-hand; the plan's serve-suite run re-run here in the background with the NVML stub (CPU only), one
at a time, on a box I waited for to be quiet. No code edited; REVIEW-RESULT.md the only file written and committed;
my run log under scratch/review1312c/.

## The merge is provably clean

* `e645797028`'s parents are `f8505488ba` (the int-1312b review, the plan's base) + `8ce25a2e5d` (the branch tip),
  merge-base `d5d3e01c42` - as MERGE-STATUS.md and the report say. `git diff 8ce25a2e5d e645797028` over the branch's
  four code files (telemetry.py, test_telemetry.py, test_starting.py, test_load_crash.py) is 0 lines: byte-identical,
  no evil-merge drift. The merge dropped the branch's task files: `git ls-files` at HEAD names no agent task file
  except REPORT-int-1312c.md itself (the report, committed per the task message - see conformance item 6).
* What the branch carries is what its plan and review say (re-verified at HEAD): the two Real* WRAPPERs restore
  SIGINT/SIGHUP to SIG_DFL in the child before `import serve.server` (serve/test_starting.py:342-349,
  serve/test_load_crash.py:269-275, getattr-guarded for Windows; serve/test_switch.py:35 imports test_starting's
  WRAPPER, so it is covered), the same trap test_stop.py's `signals_default` guards; the server's
  ignored-stays-ignored design is untouched (stop_signals' `is not signal.SIG_IGN` guard, serve/server.py:12142 -
  the review's :12136 plus this line's +6, consistent); `end_readers` (serve/telemetry.py:187-204, atexit at :207)
  kills the reader, waits at most grace=2.0 s, takes no lock, prints nothing, and is a no-op without a reader.

## The two nit folds are correct

* **N1 (commit `82a6d656f4`, serve/server.py +6):** `telemetry.end_readers()` before `os._exit(RESTART_EXIT)` at
  all three restart paths - `_restart_on_port` (:5012-5014), `_restart_for_models` (:5372-5374),
  `_restart_after_answer` (:11698-11700); grep confirms these are the only `os._exit(RESTART_EXIT)` sites. The lazy
  `from serve import telemetry` is this file's house pattern (:3467, :13051 predate the fold), and the import is
  side-effect-free: serve/telemetry.py's module level is stdlib imports + constants only (no threads, no NVML, no
  I/O), and its `atexit.register` is inert under `os._exit` - so the feature-OFF restart path is unchanged in
  behaviour (with no reader, `_READER` is None and `end_readers` returns at serve/telemetry.py:195-196 without
  touching the process). The fold is the review's first remedy, correctly chosen: the `end_spawned` alternative
  would not have covered the two `close_for_restart` paths. Locks: `end_readers` acquires no lock - the sampler may
  hold `r.lock` for a 20-120 s call and this never nests on it; `p.kill()`/`p.wait(timeout=2.0)` are bounded and
  their failure modes (OSError, TimeoutExpired) caught. The 2 s wait inside `_restart_on_port`/`_restart_for_models`'
  `with self.fifo:` holds the fifo at most 2 s longer on a path that ends the process anyway - no deadlock class.
  The `os._exit(UPDATE_EXIT)` sibling (serve/update.py:345) is untouched - correctly: the review did not name it,
  and the report discloses it as open question 1.
* **N4 (commit `9413511242`, serve/test_telemetry.py +5):** the integration test's finally now reads the pidfile
  itself when `stuck` is None and SIGKILLs that pid (serve/test_telemetry.py:608-617), same bounded cleanup,
  ProcessLookupError/PermissionError/OSError caught - a no-op when no child started or it is already gone. The
  pidfile lives in the test's own TemporaryDirectory, so a stale pid from another run cannot be named. No assertion
  changed, the test's flow is untouched.
* Tests are purely additive: numstat over the three test files is +9/-0, +10/-0, +145/-0 - zero deletions, no
  weakened assertion, nothing from answered to refused; the existing exit-code tuples are untouched.

## The plan's runs, re-verified and re-run

* **The backgrounded serve suite (the plan's ask):** the coder's run is in the log as claimed -
  scratch/int1312c/serve-tests.log: `Ran 2070 tests in 727.782s`, `OK (skipped=24)`, zero `^FAIL`/`^ERROR` lines,
  the two named tests `... ok` by name (line 1149 test_load_crash.RealCrash, line 5217 test_starting.RealStart),
  1545 ResourceWarning lines (the disclosed cosmetic /proc/stat, /proc/cpuinfo class). The SIG_IGN failure condition
  under the plan's launch shape is real: scratch/int1312c/sigprobe.log shows SIGINT/SIGHUP/SIGQUIT ignored. The stub
  is a valid ELF shared object with 0 NVML symbols (`file` + `nm -D`), so every reader child took the no-driver
  path - no real NVML, no GPU. **I re-ran the suite myself**, backgrounded setsid/nohup with
  `LD_LIBRARY_PATH=scratch/nvml-stub`, after waiting ~25 minutes for two other sessions' suites on this shared box
  to finish (one-at-a-time; their runs were in other worktrees, untouched): `Ran 2070 tests in 711.627s`,
  `OK (skipped=24)`, zero FAIL/ERROR, at launch load ~20 (peak ~35 mid-run from concurrent work elsewhere). The two
  named tests pass by name (scratch/review1312c/serve-tests.log:1151, :5216), both ReaderOnExit tests pass
  (:5400-5401), and test_this_machine passes on the stub (":5417-5418, ... ok"). Identical outcome to the coder's
  run; the manager's merge-run failure (test_stop.ScreenStops.test_maya_killed) did not reproduce - that module is
  0-line vs base.
* **The tools suite:** verified from the log, not re-run by me. scratch/int1312c/tools-tests.log:
  `Ran 3067 tests in 670.274s`, `FAILED (failures=3, skipped=44)`; the three are exactly the report's set -
  test_rename_upstream.RealTree x2 (:1798, :1856, the inherited int-1312a N1 `strata::kernels` exception-list gap,
  the manager's to fold before the release) and test_repo_tidy (:1870, failing on `['REPORT-int-1312b.md']` being
  tracked, cleared by `aa8bf31cd0` - at HEAD the test's own regex over `git ls-files` names
  REPORT-int-1312c.md instead, the disclosed deviation's consequence). The line-126 `FAIL: the on arm's mean KL`
  is test stdout, as the report says. Why I did not re-run it: the diff touches nothing under tools/ (0-line), the
  failure set is inherited and identical to the int-1312b review's run, and the suite's only GPU-adjacent contact -
  the import-time `gpu_present()` nvidia-smi probe (tools/test_alloc_recovery.py:46-52, evaluated by the skipIf at
  :115) - is outside my run instruction's bounds. The serve suite's only nvidia-smi-adjacent test is mocked
  (serve/test_server.py:2889-2898 patches subprocess.run), and `gpu_free_bytes` is reachable only on the real
  server's ik2 path (serve/server.py:12917), which no suite test drives - the serve suite is CPU-only under the
  stub, verified by reading, as the prior reviews' runs assert.
* The commits: five (`e645797028` merge, `82a6d656f4`, `9413511242`, `aa8bf31cd0`, `49ec0f3205`), each touching
  only its expected files (`git show --stat`), named-path adds, no Co-Authored-By / Claude-Session / Assisted-by
  trailer in any (0 matches over the range). VERSION untouched (1.3.11). MERGE-STATUS.md and .merge-rc left
  untracked as found.
* Generated files: serve/qfn_engine.py, engines/qfn/serve/server.py, saguaro.py, tools/ all 0-line in the diff;
  qfn_engine.py still declares itself the source and the generator pair is still absent (no
  tools/saguaro/extract_qfn_engine.py) - nothing generated changed.
* No secrets, no out-of-repo paths in the code: the new test's temp is `tempfile.TemporaryDirectory` (the house
  pattern the existing Real* tests use) with ROOT-derived paths; the report's absolute paths are quoted
  observations, and its one `/opt/llm/saguaro` mention is the live production server's healthy child, observed
  read-only.

## Findings

None high, none medium. Two lows and five observations - all for the manager, none blocking.

### L1 - the report's tools tally is stale against the final HEAD (the instructed deviation's consequence, disclosed)

test_repo_tidy.test_no_task_files_tracked fails at HEAD on `['REPORT-int-1312c.md']` being tracked (verified:
`git ls-files` piped through the test's own regex, tools/test_repo_tidy.py:21-22) - the report is committed per
the task message against the plan's "untracked" line, disclosed at REPORT section 6. Same shape as int-1312b L1;
the remedy is one `git rm --cached` at the rc final commit - the manager's policy call per the three-line
precedent (int-1312a N2, int-1312b item 6, serve-child-exit-hang N2). Not a new finding, recorded so the tally at
HEAD is on the record: 3 failures, the same three names.

### L2 - trivial citation drift in the report

REPORT section 3 cites the /proc/cpuinfo read at serve/telemetry.py:1027; it is at :1025 (the `elif` is :1024, the
`open` :1025; the /proc/stat cite :1044 is exact). Same class as the branch review's note on the ref's :1003.
Cosmetic, no action owed.

### Observations (for the manager, no action owed by the coder)

* **O1 - the N1 fold has no direct test, and the UPDATE_EXIT sibling stands.** No serve test drives
  `_restart_on_port` / `_restart_for_models` / `_restart_after_answer` to their `os._exit`, so the fold is pinned
  only by `end_readers`' unit test (serve/test_telemetry.py:516-529) and by reading - the same situation the
  branch's review left ("the manager's call whether to fold it here or at the release"); the fold itself is the
  review's own one-line remedy, executed exactly. The `os._exit(UPDATE_EXIT)` path (serve/update.py:345) is the
  same atexit-skip class, unfixed and disclosed (report open question 1) - fold at the release or leave, the
  manager's call.
* **O2 - concrete evidence for open question 4, and one live leftover on the box.** The manager's merge-run
  `test_maya_killed` failure pid - 4023543, named at MERGE-STATUS.md:11,13 - is still alive at my check, 5 h 12 m
  old, reparented to init (PPID 1), cwd `/data/llm/saguaro-q1-int-1312c` (read via a /proc symlink, same
  read-only ps-class observation the report's own post-run check made), holding the now-deleted config
  `scratch/merge/tmphewvgakf/maya-fake.json`, listening on port 60987. It is a fake-engine server (no GPU, no NVML
  child), but it shows the flake is not only a 30 s budget question: the server never ended when its screen
  wrapper was killed, and the test's own cleanup missed it - `kill_all(descendants(maya.pid) + [maya.pid])`
  (serve/test_stop.py:481) finds nothing once the process reparents to init. The report's section 3 claim ("no
  wrapper or reader child of this worktree survived") is true of the coder's run - this is a server child of the
  *manager's* merge run - but the manager reading it should know the orphan is still there: observed, never
  signalled by me; killing it and looking at the teardown is the manager's (the module is 0-line vs base, this
  line does not touch it).
* **O3 - my re-run's conditions are on the record.** Launch at load ~20 after waiting for the box to quiet (two
  other sessions' suites, other worktrees - one int-14e, whose runs I neither joined nor touched, observed via
  ps only), peak ~35 mid-run from concurrent work elsewhere; stub NVML; result identical to the coder's (2070 OK,
  skipped=24; 1543 ResourceWarnings vs the run's 1545 - the same cosmetic class). Post-run, no wrapper or reader
  child of this worktree from my run survived (plain ps, nothing signalled).
* **O4 - the commit-time hook noise (report open question 3) is outside the worktree and unverifiable from
  inside**; my own commits below print the same class of message, and each commit's contents are verified by
  `git show --stat` before moving on. The manager may want to look at the hook.
* **O5 - the report's GPU list (section 7) is accurate and complete** for what this line owes: test_this_machine
  on a real card, the post-run --nvml-child check after a real-NVML run, the rename-gate fold, the UPDATE_EXIT
  sibling, the rc-final untracking, and the loaded-GPU-box suite run. Nothing in it is a plan item this run could
  have done inside the no-GPU rule.

## Plan conformance (binding, Ken 12-15)

PLAN-int-1312c.md is one paragraph; its required items, and each one's state:

1. **Merge saguaro/q1-serve-child-exit-hang onto int-1312b (base f8505488ba)** - DONE. The merge
   `e645797028` was committed by the manager before the run and verified not redone (the report's disclosed,
   precedent-followed division): parents/merge-base and the four files' byte-identity re-verified first-hand here.
2. **Fold the review's nits in as separate commits** - DONE. N1 -> `82a6d656f4` (its own commit, serve/server.py
   +6), N4 -> `9413511242` (its own commit, serve/test_telemetry.py +5); N2 is moot in the tree (the merge dropped
   the branch's report; this line's report deviation is disclosed and adjudicated at item 6); N3 is item 3's run,
   done. No nit was skipped or deferred by the coder.
3. **Run the full serve suite IN THE BACKGROUND (setsid/nohup, as the merges do) to show the two RealCrash/
   RealStart tests now pass there** - DONE. Coder's run: scratch/int1312c/serve-tests.log, Ran 2070 OK
   skipped=24, both named tests `... ok` (:1149, :5217), SIG_IGN probe under the same launch shape
   (scratch/int1312c/sigprobe.log). My independent re-run: scratch/review1312c/serve-tests.log, Ran 2070 OK
   skipped=24, both named tests `... ok` (:1151, :5216).
4. **tools suite** - DONE. scratch/int1312c/tools-tests.log: Ran 3067, 3 failures + 44 skips, all three the
   inherited/disclosed set (L1 above for the HEAD-time state). Not re-run by me, for the stated reason (the diff
   is 0-line under tools/; the suite's import-time nvidia-smi probe is outside my run instruction's bounds; the
   failure set matches the int-1312b review's run exactly).
5. **Remove task files** - DONE. `aa8bf31cd0` removes REPORT-int-1312b.md (the merge had already dropped
   REVIEW-RESULT.md and the branch's report); `git ls-files` names no tracked agent task file except the report
   itself (item 6). MERGE-STATUS.md/.merge-rc left untracked as found, the precedent.
6. **"REPORT-int-1312c.md untracked"** - NOT DONE AS WRITTEN: committed per the task message ("write and
   commit"), force-added by named path past the shared info/exclude, disclosed (REPORT section 6). This is the
   plan-vs-task-message conflict adjudicated twice before on this exact point (int-1312a N2: "not FIX-FIRST,
   untracking belongs to the rc final commit"; int-1312b item 6: "the manager's policy call") - it is an
   instructed deviation, not a missing or deferred required item, so it is NOT a FIX-FIRST trigger here; the
   consequence (L1) is on the record and the untracking is the manager's call at the rc final commit. Flagged for
   Ken exactly as the prior reviews flagged it.

No PLAN-UPDATE or RCA is named by the plan or present; none named as binding. Nothing else the run rules allowed
is missing or deferred, so no FIX-FIRST trigger.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py absent from the worktree).

## My run's compliance

The plan's serve-suite run re-run first-hand, CPU only, backgrounded setsid/nohup with the NVML stub exactly as
the plan shapes it, one at a time (waited for the box's other suites to finish first; log
scratch/review1312c/serve-tests.log); the tools suite not run (reason at item 4 above). No GPU, no engine, no
CUDA/HIP binary, no nvidia-smi, nothing signalled; processes observed read-only via plain ps and one /proc
symlink. REVIEW-RESULT.md the only file written and committed (named path force-added past the shared
info/exclude, never `git add -A`); no code edited; relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.