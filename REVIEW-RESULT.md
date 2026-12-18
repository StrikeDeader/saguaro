# REVIEW-RESULT.md - serve-child-exit-hang review: MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**

Read-only review of `git diff d5d3e01c424125abcd6184eea11d9609ab58b252..HEAD` (HEAD 1b33b84893; 3 commits, 5
files, +347/-0: serve/telemetry.py +24, serve/test_telemetry.py +140, serve/test_starting.py +10,
serve/test_load_crash.py +9, REPORT-serve-child-exit-hang.md +164) against PLAN-serve-child-exit-hang.md and
REPORT-serve-child-exit-hang.md, every load-bearing claim re-verified first-hand (the cause reading, the repro
logs, the stub, the commits, and the plan's modules re-run on this box). No code edited; REVIEW-RESULT.md the
only file written; my run logs under scratch/review-child-exit/.

## The change is sound

- **The cause is verified, not just asserted.** The server keeps an inherited-ignored signal ignored:
  `stop_signals` installs a handler only `if signal.getsignal(sig) is not signal.SIG_IGN` (serve/server.py:12136),
  so a child of a backgrounded suite (`&`/nohup/setsid - POSIX leaves SIGINT/SIGQUIT SIG_IGN) never got the
  tests' `p.send_signal(2)`. Nothing in the server's exit path waits on the telemetry reader either: the pump
  thread is a daemon (serve/telemetry.py:111), the sampler a daemon (serve/telemetry.py:1140), `end_spawned`
  only walks `_SPAWNED` and `track_spawned` is called for the engine processes only (serve/server.py:1829, :3221
  - telemetry never calls it), and the signal path is `end_spawned()` + `SystemExit` (serve/server.py:12130-12132).
  A healthy reader child ends by itself on its stdin's EOF (serve/telemetry.py:447-450); the leak is the child
  stuck in a driver call that never returns to readline - exactly the plan's 44-minute `--nvml-child` and the
  D-state `--nvml-child` processes the report observed in other worktrees. The house knew the SIG_IGN trap:
  test_stop.py's `hup_default`/`signals_default` (serve/test_stop.py:72-83) exist for it.
- **Fix 3a (e0b9920346) is harness-side, per the house precedent.** Both WRAPPERs restore SIGINT/SIGHUP to
  SIG_DFL before `import serve.server` (serve/test_starting.py:342-349, serve/test_load_crash.py:269-275),
  getattr-guarded for Windows (no SIGHUP), so `stop_signals` now installs its handlers even from a backgrounded
  suite. The only signals these children ever receive: SIGTERM at serve/test_starting.py:461, :468 and
  serve/test_load_crash.py:356 (SIGINT) - the reset changes nothing else; serve/test_switch.py:35 imports
  test_starting's WRAPPER (covered; it signals SIGTERM only, serve/test_switch.py:165); no other module imports
  the WRAPPERs (serve/test_load_progress.py:23 imports `req` only). No server change: the ignored-stays-ignored
  design stands for genuinely detached runs.
- **Fix 3b (516302d0bd) does what the plan's step 3 asks.** `end_readers(grace=2.0)` (serve/telemetry.py:187-204,
  registered with atexit at :207) kills the reader child, waits at most `grace` seconds, and goes on whatever it
  does: it takes no reader lock (the sampler may hold `r.lock` for a 20-120 s call - no nested acquire, no
  deadlock), joins no thread, and prints nothing. It is idempotent (kill/wait on a dead child raise OSError/
  TimeoutExpired, both caught) and a no-op when no reader exists (`_READER` None -> return, :193-196) - the
  feature-OFF path is unchanged byte-for-byte, and the hook is equally a no-op in the `--nvml-child` process
  itself (it never creates a `_Reader`). The reader child is already in the server's process group: `_start`'s
  Popen has no setsid/start_new_session (serve/telemetry.py:97-101; CREATE_NO_WINDOW on Windows does not move a
  process group), so a group-directed stop reaches it - the new test pins the pgid (serve/test_telemetry.py:581).
  The bounded 2 s wait fits inside the plan's 5 s exit budget.
- **Generated files untouched.** serve/qfn_engine.py is 0-line in the diff (the 5 changed files above are all),
  and the report's claim checks out: qfn_engine.py declares itself the source ("This file is the source: edit it
  directly.", serve/qfn_engine.py:2), the generator pair was deleted by 3b064de7d (verified in history), and
  tools/saguaro/extract_qfn_engine.py does not exist in this tree. No QFN path involved.
- **Tests really exercise the change.** `ReaderOnExit` (serve/test_telemetry.py:479-608): the integration test
  (:532) runs a real serve.server.main() child whose reader child answers its one info request and then hangs
  (a sleeping script - no NVML); it asserts the server ends within 5 s of SIGTERM (:583-590, rc in (0, 143, -15)
  at :591), the stuck child is gone (:592-600, "the stuck reader child N outlived its server"), and the child is
  in the server's process group (:581); the unit pin (:516) checks end_readers ends and reaps a running reader
  in under 4 s. The test flow is deterministic for the mock server: the stuck child answers the one info call
  (Telemetry's construction, serve/telemetry.py:1111-1112), cards come back empty, no AMD sysfs card on this
  box, `idx` stays empty so `_gpu_reads` never calls the reader again (serve/telemetry.py:1159-1160), and
  `gpu_pids`/`wait_gpu_release` are StrataEngine paths MockEngine never reaches - one call, one child. Without
  the atexit hook the stuck child sleeps 3600 s and :600's check fails - the report's verified-fails-without
  claim is sound. Nothing was weakened: the diff is purely additive to the tests (347 insertions, 0 deletions);
  the existing assertion tuple (130, 143, 1, -2, -15) is untouched, no test went from answered to refused.
- **Locks / threads / stdout.** No lock is acquired anywhere in the diff; no thread is joined; nothing new is
  printed by the changed code or by the new test's children (the stuck child's pid goes to a pidfile), so no
  stdout interleaving is possible.
- **No secrets, no out-of-repo paths.** The new test's temp is `tempfile.TemporaryDirectory` (the house pattern
  the existing Real* tests already use, serve/test_starting.py:393) with paths derived from ROOT; the report's
  absolute paths are quoted traceback/log text. Commits are clean: each touches only its expected files, and no
  Co-Authored-By / Claude-Session / Assisted-by trailer exists in any of the three (the only match is the
  report commit's compliance sentence saying they are absent).

## Findings

None high, none medium. Three low nits and five observations - all for the manager, none blocking.

### N1 - the os._exit(RESTART_EXIT) restart paths skip atexit: a stuck reader child can still leak there

`_restart_after_answer` calls `end_spawned()` then `os._exit(RESTART_EXIT)` (serve/server.py:11692-11694), and
the other two restart paths do the same (serve/server.py:5012 `_restart_on_port`, :5370 `_restart_for_models`);
`os._exit` skips atexit, so `end_readers` never runs there. A healthy reader still ends on its stdin's EOF when
the process dies; a reader stuck in a driver call would outlive the restart - the leak class this branch fixes.
Disclosed by the report (Open questions 1) and out of the plan's letter (its test targets SIGTERM); the remedy
is one line per path (`end_readers()` before `os._exit`, or moving the reader-kill into `end_spawned`). The
manager's call whether to fold it here or at the release.

### N2 - the report is committed, where the plan's report line says "untracked" - the instructed deviation, house precedent

The plan (PLAN-serve-child-exit-hang.md:20) says "REPORT-serve-child-exit-hang.md untracked"; the run
instruction ("commit after each numbered step") required the opposite, and the coder followed the instruction,
force-added the report by named path past the shared info/exclude, and disclosed it (REPORT:156-164, commit
1b33b84893). The house precedent is the int-1312a review (7446aafbfa, N2): the same instructed deviation was
"not FIX-FIRST, untracking belongs to the rc final commit" / "the manager's policy call" - I carry the same
reading here. Consequence to remember at the release: a tracked REPORT file is what tools/test_repo_tidy flags
(per that precedent); the manager decides the untracking at the rc final commit.

### N3 - "the two Real* tests in the full suite under load" (the plan's report line) is deferred to the manager

The report is explicit: "The two Real* tests in the full suite under load (the plan's report line): the
manager's - the full suite is 2068 tests / ~22 min, outside this run's 'only the plan's named modules' scope"
(REPORT:118-122). What the coder ran instead: the two Real* tests' modules on this loaded box with three other
suites concurrent (REPORT:101-102, :114-115), and - stronger than a load-correlated suite run - a
deterministic repro of the exact failure condition (SIGINT ignored, the backgrounded-suite shape): before the
fix both tests fail with the int-1312b shape (scratch/repro/sigint-ignored-repro.log: "None not found in
(130, 143, 1, -2, -15)", test_load_crash.py:348 / test_starting.py:477, 66.6 s - matching ref/int-1312b-fails.txt
line for line), after the fix both pass in 4.3 s (scratch/repro/final-sigint-ignored.log; my re-run: OK 4.3 s,
scratch/review-child-exit/sigint-ignored-rerun.log). I judge this a scope deferral, not a skipped plan item, so
it is not a FIX-FIRST trigger: the run instruction binds the coder to "run ONLY the test modules the plan names"
(the 2068-test full suite is not a named module) and "never run anything that uses a GPU" (the suite includes
GPU tests - test_this_machine runs the real reader, serve/test_telemetry.py:268-276 - and this box's cards
serve other work), and the plan's own step 2 says "NEVER call real NVML/GPU"; the coder listed the deferred run
under "GPU tests left to the manager" (REPORT:129-130 item 1) exactly as the instruction requires. Flagged
here so Ken sees the deferral explicitly: if the deferral rule is read to cover this, the verdict upgrades to
FIX-FIRST - but the only path to running the full suite is the manager's, which is where the report routes it.

### N4 - trivial: the integration test's cleanup can miss the stuck child if it fails before the pidfile read

The finally block kills the stuck child only `if stuck is not None` (serve/test_telemetry.py:603-607); a
failure before :577 (the pidfile read) would kill the wrapper but leave a sleeping child (reparented) for up to
3600 s. The window is negligible - the stuck child writes its pidfile during `start_telemetry`, before /health
answers 200, so every post-start failure path has the pid - and the suite's own exit would not care. Observation
only, no action owed.

### Observations (for the manager, no action owed by the coder)

- **O1 - the plan's hypothesis was tested first and disproved, with evidence** - the house pattern the plan
  itself prescribes ("Hypothesis to test first"). The load correlation was the backgrounded launch, not the
  load: 16 concurrent wrapper copies never hung (REPORT:98-100, scratch/repro/child_hang.py), and both modules
  ran green on this box at load ~20 with three other suites concurrent (REPORT:101-102; my re-runs below). The
  real cause (inherited SIG_IGN) is the house-documented trap, and the fix follows the house precedent
  (harness-side, server design untouched).
- **O2 - the second, real bug is fixed as the plan's step 3 asks**: the reader child is in the server's process
  group (pinned at serve/test_telemetry.py:581) and is killed on shutdown with a bounded wait
  (serve/telemetry.py:187-207); the server's exit never waits on telemetry (no join, no lock, 2 s bound).
- **O3 - the report's open questions 2-5 are accurate as stated.** A D-state child cannot be killed promptly:
  end_readers bounds the server's wait at 2 s but such a child can linger until the driver call returns (the
  report's 7-11+ min observations on this box); nothing in user space fixes that. The ignored-stays-ignored
  design is kept (a genuinely detached server still ignores SIGINT by design). The failed runs' launch line is
  not recorded in ref/int-1312b-fails.txt - the repro shows the identical failure shape, but the runner's
  launch line is not in this tree to confirm. The /proc/cpuinfo ResourceWarning is cosmetic and now sits at
  serve/telemetry.py:1025 (the report cites the ref's line 1003 - correct as a citation; the tree moved +22
  lines with end_readers); its sibling /proc/stat warning is at :1044.
- **O4 - the ref failure lines shifted**: ref/int-1312b-fails.txt names test_load_crash.py:348 and
  test_starting.py:477; at HEAD the same assertions are at serve/test_load_crash.py:357 and
  serve/test_starting.py:487 (the WRAPPER additions moved them). The report cites the ref's lines - correct as
  cited.
- **O5 - no leftovers from my runs, and the box's other --nvml-child processes are legitimate**: plain ps (no
  pkill/pgrep) shows no wrapper/reader child of this worktree after my runs. Two --nvml-child processes exist
  on the box: one is the healthy child of the live production server (/opt/llm/saguaro, port 5812, ~10 h old,
  parent alive - a running server, not a leak; the main tree does not carry this branch's fix yet), one belongs
  to the concurrent worktree saguaro-q1-p11-server-split-e. Both observed read-only, never signalled.

## Plan conformance

The plan's three numbered items, each done (committed), plus its report line:

1. **Read serve/telemetry.py and how server.py starts/stops it; find what can block the server's exit after
   SIGTERM/SIGINT** - DONE: the report's Cause section (REPORT:8-52) and commit e0b9920346; re-verified
   first-hand above (stop_signals at serve/server.py:12117-12139, the daemon threads, end_spawned's _SPAWNED
   scope, the reader's EOF exit). The plan's hypothesis was tested first and disproved for the two named
   tests - as the plan instructs ("Hypothesis to test first").
2. **Reproduce on CPU, never real NVML/GPU** - DONE: the load/concurrency variant ran (16 concurrent wrapper
   copies, 0 hung - disproving the hypothesis) and the hang itself was reproduced deterministically under the
   real cause (scratch/repro/sigint_ignored_suite.py; the before-fix log shows the exact int-1312b failure
   shape, lines 348/477, 66.6 s). NVML was stubbed everywhere: scratch/nvml-stub/libnvidia-ml.so.1 is a valid
   ELF shared object with zero nvml symbols (verified: `file` + `nm -D`), so every reader child takes the
   no-driver path (CDLL loads it at serve/telemetry.py:354, every lookup misses, the child answers
   {"ok": false}); the new test's stuck reader is a sleeping script. No real NVML call in any run, mine
   included (I ran with the same stub).
3. **Fix so the server always exits promptly on its signal; the telemetry child in the server's process group /
   killed on shutdown with a bounded wait; the server never blocks exit on telemetry; a test that a server with
   a stuck telemetry child exits within 5 s of SIGTERM and leaves no child behind** - DONE: commits e0b9920346
   (the named tests' cause, harness-side) + 516302d0bd (end_readers + the plan's test,
   serve/test_telemetry.py:479-608). Every clause re-verified above; the test passes with the fix and fails
   without it.
4. **REPORT-serve-child-exit-hang.md: cause, fix, tests run** - DONE, with two disclosed deviations: the report
   is committed rather than untracked (the run instruction required it - N2, house precedent), and its "tests
   run" carry the two Real* tests under the failure condition and under load but not the literal full-suite
   run, which the run's named-modules/no-GPU rules put with the manager (N3 - flagged explicitly, routed to
   the manager's list, not hidden).

No PLAN-UPDATE or RCA is named by the plan or present in the tree (the only other PLAN file is
docs/QUANT-PLAN.md, unrelated). No test was changed from answered to refused; no assertion weakened (the diff
is purely additive to the tests). Nothing the coder's run rules allowed is missing or deferred, so no
FIX-FIRST trigger applies; the two deviations above are both instructed/scope-bound and flagged for the
manager's answer (N2's untracking at the rc final commit; N3's full-suite run, owed per the report's own list).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py absent from this
worktree; the diff changes no SPEC rule's subject).

## The plan's runs, re-run first-hand by this review (CPU only, one at a time, NVML stubbed)

Python: /opt/llm/saguaro/.venv/bin/python 3.13.5 (the task's one path exception; it has jinja2 + psutil),
LD_LIBRARY_PATH=scratch/nvml-stub so no reader child can reach the real driver. Logs: scratch/review-child-exit/.

1. serve.test_telemetry: **28 OK** in 6.5 s - the report's 28, including both new ReaderOnExit tests and
   test_this_machine on the stub. Log: test_telemetry.log.
2. serve.test_load_crash: **18 OK** in 4.9 s - the report's 18, including the named RealCrash test. Log:
   test_load_crash.log.
3. serve.test_starting: **24 OK** in 27.6 s - the report's 24, including the named RealStart test. Log:
   test_starting.log.
4. The plan's step-2 repro (scratch/repro/sigint_ignored_suite.py - the suite process with SIGINT ignored, the
   two named tests): **both OK** in 4.3 s, rc 0 - the failure condition passes on the fixed tree (the coder's
   before-fix log shows it failing with the exact int-1312b shape). Log: sigint-ignored-rerun.log.

No GPU, no engine, no CUDA/HIP binary, no nvidia-smi anywhere in this review; the other worktrees' processes
were observed read-only (ps) and never signalled.

## GPU tests left to the manager

Carried from the report (REPORT:124-134), verified accurate, plus this review's two manager calls:

1. The full serve suite on a loaded GPU machine, launched as a background job (`&`/nohup/setsid - the exact
   condition that produced the failures): the two Real* tests should pass (the plan's report line, N3).
2. After that run, ps for --nvml-child processes older than the run whose server has ended - expect none (the
   leak end_readers addresses; note the main tree /opt/llm/saguaro does not carry this fix until it merges).
3. serve/test_telemetry.py's test_this_machine on a real GPU machine (it runs the real reader; every run here
   stubbed NVML, as required).
4. N1: whether to fold the one-line end_readers() into the three os._exit(RESTART_EXIT) paths here or at the
   release. N2: the untracking of the committed report at the rc final commit (house precedent).

## Compliance

Unattended, no questions asked; no sub-agents; worktree only, relative paths only (the task's one exception:
/opt/llm/saguaro/.venv/bin/python for Python); no cd, no git stash, no pkill -f/pgrep -f; scratch under
scratch/review-child-exit/ (gitignored, .gitignore:22); the plan's modules run one at a time, CPU only, NVML
stubbed; no code edited; REVIEW-RESULT.md the only file written and committed (named path, never git add -A);
no Co-Authored-By / Claude-Session / Assisted-by lines.