# REPORT-serve-real-tests-load - the two real-subprocess serve tests get load-scaled waits

Branch `saguaro/q1-serve-real-tests-load`, base `71b8f7b5ca` (Saguaro 1.3.11, the rel-1311-final line; no
`rel-1311-final` tag exists in this tree, HEAD is that line's tip). The plan: two tests that start a real server
process and wait fixed short spans raised `subprocess.TimeoutExpired` under load on mangonel (seen 12-18 in the
int-1312a / int-p6b serve runs) - `serve/test_load_crash.py` RealCrash's
`test_a_direct_start_stands_with_the_crash_page` and `serve/test_starting.py` RealStart's
`test_a_failed_load_stands_with_the_error_and_offers_the_last_config`; alone they pass in seconds. The failure
sites are the `p.wait(15)` after the closing signal - test_load_crash.py:348 / test_starting.py:451 before the
fix - the same two errors REPORT-int-137b and int-135d's run recorded (load average 46 there, both modules OK in
isolation). Fixed the TESTS only: no server change, no engine change, `serve/qfn_engine.py` untouched (the
re-extraction rule is moot - nothing under `engines/qfn/serve` moved). CPU only throughout - mock-engine and
fake-script children, Node page logic; no CUDA/HIP binary, no engine, no `nvidia-smi`; modules run one at a
time; scratch under `scratch/`; named-path commits, no `git add -A`; no sub-agents; no questions asked; no
`cd`, no `git stash`, no `pkill -f`/`pgrep -f`; nothing outside the worktree read, listed or written.

## 1. The fix (commits `5db948ace4` step 1, `e6728a0d6c` step 2)

`serve/test_starting.py` gains the plan's helper, as a function read when the wait starts rather than a
module-level constant - a suite run's load moves while it runs, and the plan's "e.g." leaves the shape open:

* `real_wait_s(floor=15.0, ceiling=120.0)` - the plan's `max(15, 15 * os.getloadavg()[0] / os.cpu_count() * 4)`,
  with each wait's original fixed span as its floor (so an idle box budgets exactly what the fixed wait allowed)
  and the plan's own 120 s alternative ceiling as the cap (a pathologically loaded host cannot stretch a budget
  without bound).
* `wait_gone(p, floor=15.0)` - the child's exit code, polling `p.poll()` every 0.2 s up to a `real_wait_s(floor)`
  budget; `None` if it never ended, which fails the caller's `assertIn`/`assertEqual` exactly where the
  `TimeoutExpired` used to error. No assertion changed, nothing weakened: every wait still polls its condition,
  so a fast box still finishes in seconds.

Applied to every fixed wait of the real-subprocess harnesses:

* `serve/test_starting.py` (RealStart): `wait_health`'s deadline (45 s default floor; the one explicit
  `timeout=30` call site scales from its 30), the six `p.wait(15/15/15/15/20/30)` exit waits
  (`wait_gone(p)` / `wait_gone(p, 20)` / `wait_gone(p, 30)` - the two named-test waits among them), and the
  tearDown reap `p.wait(10)` (`wait_gone(p, 10)`).
* `serve/test_load_crash.py` (RealCrash): same helper imported from `test_starting`; `wait_health`'s 30 s floor
  scaled; both `p.wait(15)` (the named test's, and load-again's RESTART_EXIT 76 wait) → `wait_gone(p)`; the
  tearDown reap scaled.
* `serve/test_switch.py` (SwitchStart): see section 2 - the same helper on the one other module with the pattern.

## 2. The survey - other serve tests with the same pattern

The pattern the plan names: a real `serve.server.main()` child (the WRAPPER script) started by the test, then a
fixed-span wait on its start or its end. It lives in exactly three modules - `test_starting.py` (RealStart,
owns the WRAPPER), `test_load_crash.py` (RealCrash, its own copy), and `test_switch.py` (SwitchStart, imports
the WRAPPER from `test_starting`) - so `test_switch.py` is the one other test the plan's "find any other"
turns up, and the helper is applied to it in commit `e6728a0d6c`: its `wait_health` deadline (45 s floor),
the `p.wait(20)` after the SIGTERM stop, and the tearDown reap. `test_load_progress.py` imports only `req`
from `test_starting` and starts no server child.

Examined and deliberately left as they are (listed per the plan's "list them"):

* `serve/test_stop.py` - starts real `serve/server.py` children too, but waits the stop-signal lifecycle on
  30-60 s line-pump budgets (`Proc.until(..., 60)`, `p.p.wait(60/30)`, `gone(..., 30/20/15/10)`): a different
  shape from the start-and-stand pattern, its budgets are already 2-4x the 15 s floor, and it is not among the
  recorded failures (the load-46 and mangonel runs failed only the two `p.wait(15)` sites).
* The qfn family (`test_restart_recovery`, `test_engine_stopped`, `test_shutdown_inflight`, `test_lone_in_main`,
  `test_slot_solo`, `test_batch_admit_fallback`, `test_qwen4_yield`) - the server runs in-process with
  `QE.subprocess.Popen` patched to a fake engine script; their `eng.proc.wait(10)`s wait a fake engine ending,
  not a server start.
* The Node page-logic runs in the three changed modules (`subprocess.run(node, timeout=60)`) - page tests, not
  server starts, 60 s budget.
* The two fixed timing assertions left in place: `test_sigterm_while_loading_stops_at_once`'s
  `assertLess(elapsed, 12)` and `test_a_failed_load_ends_under_llama_swap_once_its_health_saw_it`'s
  `assertLess(elapsed, 20)` - they held under this run's stress (section 3). The 12 s bound must stay under the
  child's 30 s engine sleep (`W20_SLOW=30`) to prove "not the engine's remaining minutes", so scaling it with
  `real_wait_s` would break what the test shows; left fixed, with the stress evidence below.

## 3. Tests run and their results (box: 40 cores, Python 3.13.5 from `/opt/llm/saguaro/.venv`; ~20 load from
other work at the start - the box's, not this run's)

Alone, one at a time, at the committed state (logs `scratch/realtests/alone_*.txt`):

* `serve.test_starting` - Ran 24 tests, OK (27.1 s) - includes both named-test siblings.
* `serve.test_load_crash` - Ran 18 tests, OK (4.6 s).
* `serve.test_switch` - Ran 13 tests, OK (10.0 s).

Under CPU stress (logs `scratch/realtests/stress_*.txt`): 120 background spinners - the plan's 3 per core x 40
cores, `python -c` busy loops, each also self-expiring after 30 min as an unattended-run backstop - started with
their PIDs recorded in `scratch/stress_pids.txt`; load climbed 54 → 100.7 within 30 s and stood at 115-145
(~3-3.6x oversubscription) across the three runs:

* `serve.test_starting` - Ran 24 tests, OK (51.1 s; load 115.4 at start) - the plan's named
  `test_a_failed_load_stands_with_the_error_and_offers_the_last_config` passed, as did
  `test_sigterm_while_loading_stops_at_once` with its fixed 12 s bound.
* `serve.test_load_crash` - Ran 18 tests, OK (10.1 s; load 141.2) - the plan's named
  `test_a_direct_start_stands_with_the_crash_page` passed.
* `serve.test_switch` - Ran 13 tests, OK (17.0 s; load 144.5).

All 120 spinners then killed by their recorded PIDs (no `pkill -f`/`pgrep -f`) and verified gone
(`os.kill(pid, 0)` over the pid list: none alive); the box's load fell back toward its ~20 baseline. No
assertion was scaled beyond the waits themselves - no follow-up commit was needed.

## 4. GPU

Nothing GPU was touched or owed by this change: test-only edits under `serve/`, no engine or build change, so
the manager's existing GPU list stands unchanged (no CUDA/HIP test binary, no engine build or run, no
`nvidia-smi` from this run).

## 5. Deviations and open questions

1. The plan's last line says "REPORT-serve-real-tests-load.md untracked"; the run instruction says commit it.
   Committed, per the run instruction and the house pattern int-1311b/c/e and int-137b established (the report
   joins the tracked task files until the release commit; force-added by named path if the shared exclude names
   `REPORT-*.md`).
2. `real_wait_s` is read at wait time, not frozen at import as a module-level constant would be - the plan's
   "e.g." offered the constant, the formula and the 120 s ceiling are the plan's.
3. The 120 s ceiling is the knob if a host runs hotter than mangonel's recorded load: at mangonel's load 46 the
   budgets scale to ~60 s (floor x 46/cores x 4); a box at load/cores > 2 caps at 120 s. If mangonel's next
   serve run still flakes, the numbers to look at are the ceiling and the two fixed `assertLess` bounds
   (section 2) - the latter only with the `W20_SLOW` caveat.
4. Merge-forward: `saguaro/q1-int-1312a` carries `test_starting.py`/`test_load_crash.py` byte-identical to this
   base (verified `git diff` empty before the fix), so these commits apply there cleanly; `saguaro/q1-int-p6b`'s
   copy differs only by the `SAGUARO_SERVER_LOG="0"` line in `RealStart.start()` - a different hunk from every
   change here, so the merge should auto-resolve. Whether mangonel's serve runs are re-run to confirm is the
   manager's call.
5. `test_stop.py`, the qfn family and the Node runs are left as they are by the section-2 judgement; applying
   the helper there too is a small follow-up if the manager wants it.