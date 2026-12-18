# REPORT-serve-child-exit-hang

Branch `saguaro/q1-serve-child-exit-hang`, base `d5d3e01c42` (int-1312b = 1.3.11 + the tool fixes +
serve-real-tests-load). The plan (PLAN-serve-child-exit-hang.md, left untracked per the house pattern)
carried out: step 1 read, step 2 reproduced, step 3 fixed and tested. Commits: `e0b9920346` (the two
named tests' cause), `516302d0bd` (the telemetry child's end + the plan's test), and this report.

## Cause

The plan's hypothesis - the server's exit path waits on (or does not reap) the telemetry/NVML child, and
under the full suite that wait blocks - was tested first and **disproved for the two named tests**:

- Both failing tests are the failed-load ones: their wrapper child (serve.server.main() with the mock
  engine made to raise) never reaches take_over(), so start_telemetry() never runs and the child spawns
  **no children at all** (verified: `ps --ppid <wrapper>` -> NONE while the failed page stands; the
  wrapper writes ~420 B to stdout and ends 0.2 s after SIGINT via the signal handler's SystemExit(130)).
- Nothing in the server's exit path waits on the reader either: the sampler and the pump threads are
  daemons and nothing joins them; end_spawned() only knows the engine/vision processes (_SPAWNED -
  telemetry never calls track_spawned); the signal path (end_spawned + SystemExit) never touches
  telemetry. The server's exit never blocked on a telemetry child - the children leaked instead.

**The actual cause, reproduced deterministically:** the suite process ran with SIGINT **ignored**. A
suite run in the background (`&`, nohup, setsid) has SIGINT (and SIGHUP) ignored - POSIX sets
SIGINT/SIGQUIT to SIG_IGN for a shell's backgrounded jobs without job control - and the wrapper child
inherited SIG_IGN. The server **by design** keeps an ignored signal ignored (stop_signals: "a signal
that is ignored (nohup) stays ignored" - the detached-server contract), so the tests'
`p.send_signal(2)` never landed: the child stood on its failed page for ever and wait_gone() returned
None after the load-scaled budget (the fixed `p.wait(15)` of the earlier runs raised TimeoutExpired -
the same hang). The house already knew the trap: test_stop.py's `signals_default()`/`hup_default()`
preexec_fns exist for exactly it ("a suite run in the background (`&`, nohup) inherits them ignored,
and the server keeps an ignored signal ignored (by design)"), and its signal tests use them - but the
RealStart/RealCrash/test_switch WRAPPER did not.

This explains every piece of the evidence: the failures only in the backgrounded (hence loaded)
mangonel/int serve runs; the ~4 s passes when run alone in the foreground; the load-scaled waits not
helping (a child that never gets the signal fails any budget); and why only the two SIGINT tests
failed while the SIGTERM siblings (test_starting's slow-engine stop, test_switch) passed - background
jobs ignore SIGINT/SIGQUIT, not SIGTERM. Load itself was never the trigger: 16 concurrent wrapper
copies, and the two modules run on this box at load ~20 with three other worktrees' suites running
concurrently, produced no hang (before the fix, with the old WRAPPERs).

**The second, real bug** - the telemetry child that outlived its server (the plan's 44-minute
`--nvml-child`): nothing killed the NVML reader child when its server ended. A healthy child ends by
itself (its stdin pipe gets EOF when the server dies), but a child stuck in a driver call - a contended
`nvmlInit` under many servers starting at once, which is why INIT_TIMEOUT is 120 s - never returns to
readline() and outlives the server. Live evidence found on this machine during this run (observed
read-only, never touched - other worktrees'): three `--nvml-child` processes of
saguaro-q1-p11-server-split-d / saguaro-q1-int-p3d / saguaro-q1-int-p11b, in D state inside the
driver's locks (`os_acquire_mutex` / `os_acquire_rwlock_read`), 7-11+ minutes old and still moving
between the two locks over minutes of sampling. (In-process test servers keep their readers' children
even when healthy - the suite process lives on and nothing stops them; the ref output's ResourceWarning
family is the same class.) The server's exit is not blocked by them - they leak.

## Fix

- **`e0b9920346` (step 3a)** - serve/test_starting.py, serve/test_load_crash.py: the WRAPPERs restore
  SIGINT/SIGHUP to SIG_DFL before serve.server is imported (getattr-guarded: Windows has no SIGHUP), so
  the tests' stop signal lands even when the suite ran in the background. The house precedent is
  test_stop.py's signals_default. test_switch.py's SwitchStart imports test_starting's WRAPPER, so it
  is covered too (it signals SIGTERM, which was never affected). **No server change**: the
  ignored-stays-ignored design stands for genuinely detached runs; the fix is in the test children.
- **`516302d0bd` (step 3b)** - serve/telemetry.py: `end_readers(grace=2.0)`, registered with atexit at
  module import: kills the reader child, waits at most `grace` seconds for it, and goes on whatever it
  does - it takes no reader lock and joins no thread, so the server's exit never waits on telemetry and
  the reader never outlives it. The reader child is already in the server's process group (Popen
  default, no setsid - a group-directed stop reaches it too); the new test pins that.

Files: serve/telemetry.py (+24), serve/test_telemetry.py (+140, the plan's test + a unit pin),
serve/test_starting.py (+10), serve/test_load_crash.py (+9). serve/qfn_engine.py untouched - it
declares itself the source in this tree (the generator pair was deleted by 3b064de7d;
tools/saguaro/extract_qfn_engine.py does not exist here), and no QFN path was involved.

## Tests run and their results

All CPU-only, one module at a time, **NVML stubbed everywhere**: scratch/nvml-stub/libnvidia-ml.so.1 is
a valid ELF shared library with no NVML symbols, so every reader child takes telemetry's no-driver path
(CDLL loads it, every nvml* lookup misses, the child answers {"ok": false}, readings off) - no real
NVML/driver/GPU call in any run; the new test's stuck reader is a sleeping Python script. No engine, no
CUDA/HIP binary, no nvidia-smi. Logs: scratch/repro/. Python: /usr/bin/python3 3.13.5 - the
/opt/llm/saguaro/.venv python is refused by this run's sandbox permission rules, so jinja2 + psutil were
installed into scratch/deps (PYTHONPATH) for the system python.

Before the fix:

- the two named tests alone (foreground): OK, 4.4 s (the evidence's "~4 s" reproduced).
- **the repro** (scratch/repro/sigint_ignored_suite.py - sets SIGINT to SIG_IGN, then runs the two
  tests, exactly the backgrounded-suite condition): **both FAIL with the int-1312b shape** -
  `AssertionError: None not found in (130, 143, 1, -2, -15)` at test_load_crash.py:348 and
  test_starting.py:477, 66.6 s (the scaled budgets expiring). The hang, reproduced deterministically:

      import signal, sys, unittest
      sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
      signal.signal(signal.SIGINT, signal.SIG_IGN)   # (a backgrounded job: `cmd &`, `setsid nohup cmd &`)
      unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames([
          "serve.test_load_crash.RealCrash.test_a_direct_start_stands_with_the_crash_page",
          "serve.test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config"]))

- 16 concurrent wrapper copies (scratch/repro/child_hang.py - the RealStart/RealCrash pattern: real
  serve.server.main() child, stdout=PIPE unread, /health waited for, SIGINT, exit measured): 0 hung,
  every exit 0.2 s - the concurrency/load hypothesis disproved.
- test_load_crash 18 OK / test_starting 24 OK on this loaded box (load ~20, three other suites
  concurrent): no hang - with the old WRAPPERs, foreground (SIGINT at default).

After the fix:

- the SIG_IGN repro: **both OK, 4.3 s** (scratch/repro/final-sigint-ignored.log) - the failure
  condition now passes.
- serve.test_telemetry: **28 OK** (6.6 s), including the plan's test (ReaderOnExit): a real
  serve.server.main() child whose reader child answers its one info and then hangs - SIGTERM ends the
  server **within 5 s** and **leaves no child behind** (the stuck child's pid is gone); the child is in
  the server's process group; end_readers() ends a running reader promptly and reaps it (< 4 s). The
  integration test was verified to **fail without the atexit hook** ("the stuck reader child N outlived
  its server", 6.4 s) - it pins the fix, and its finally cleans up any leaked child.
- serve.test_load_crash: **18 OK** (4.7 s). serve.test_starting: **24 OK** (27.6 s). One at a time,
  loaded box.
- 8 concurrent wrapper copies on the final tree: 0 hung, exits 0.2 s; `ps` shows no leftover wrapper or
  reader child of this worktree.
- The two Real* tests **in the full suite under load** (the plan's report line): the manager's - the
  full suite is 2068 tests / ~22 min, outside this run's "only the plan's named modules" scope. What
  stands in its place: the modules named by the plan ran on a loaded box (three concurrent suites),
  and the failure condition itself (backgrounded SIGINT-ignored suite) is reproduced and fixed
  deterministically without needing the suite.

## GPU tests left to the manager

The change touches no GPU path (NVML behaviour is unchanged apart from the exit hook), so none are
owed by it. On a GPU box, for completeness:

1. The full serve suite on a loaded GPU machine, **launched as a background job** (`&` / nohup /
   setsid - the exact condition that produced the failures): the two Real* tests should pass.
2. After that run, `ps` for `--nvml-child` processes older than the run whose server has ended - the
   leak end_readers addresses; expect none.
3. serve/test_telemetry.py's test_this_machine on a real GPU machine (it runs the real reader; this
   run stubbed NVML, as required).

## Open questions

1. The `os._exit(RESTART_EXIT)` path (the crash page's "load again" button, server.py's
   _restart_after_answer) skips atexit: a stuck reader child can still leak there (a healthy one ends
   by stdin EOF). One line (end_readers() before os._exit) would close it; left out of scope - the
   plan's test targets SIGTERM.
2. A child in D state (inside a driver call) cannot be killed promptly: end_readers' wait(2) bounds
   the server's exit, but such a child can still linger until the driver call returns (observed 7-11+
   minutes on this box under three-suite NVML contention). Nothing in user space can fix that; if the
   fleet sees it often, throttling concurrent NVML readers is a design question.
3. The server's ignored-stays-ignored design is kept: a genuinely detached server (nohup/`&`) still
   ignores SIGINT by design. Making the server treat even an inherited-ignored SIGINT as a stop would
   be a stop_signals design change - not done; the fix is harness-side, per the house precedent.
4. The failed runs' actual launch is not recorded in ref/int-1312b-fails.txt. The repro shows SIG_IGN
   produces the identical failure shape (same lines, same message) and the house's own test_stop
   docstrings record the trap for `&`/nohup runs - but the mangonel/int runner's launch line is not in
   this tree to confirm it.
5. The ref output's ResourceWarning (telemetry.py:1003, the unclosed /proc/cpuinfo in _cpu_name) is a
   cosmetic leak (closed on GC); not addressed (out of scope).

## Compliance

Worktree only, relative paths (no /tmp, no /opt/llm - the venv python is refused by the sandbox rules,
so /usr/bin/python3 + scratch/deps were used); no GPU (NVML stubbed; no CUDA/HIP test binary, no
engine, no nvidia-smi); the other worktrees' stuck children observed read-only (ps), never signalled;
scratch under scratch/ (gitignored, per the house pattern - the repro's essence is pasted above);
commits by named path (`git add -f` for this report past the shared info/exclude that names
REPORT-serve-child-exit-hang.md at line 1799 - the house way); no Co-Authored-By / Claude-Session /
Assisted-by lines; no sub-agents; no questions asked; the PLAN file left untracked.