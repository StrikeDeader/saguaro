#!/usr/bin/env python3
"""tools/run_tests.py - the tools suite in one command, on the setup's own .venv python.

The suite the release check and CI run - every test_*.py under tools/, the card_tests / qwen4 / saguaro_top packages
included - needs the packages the setup pip-installs into .venv (setup.py's PY_PACKAGES: jinja2, regex, ...).  Under
the system python they are missing: tools.test_setup_qfn errors its three serve.server tests (No module named
jinja2) and tools.test_setup_qwen4 fails to import at all (no regex).  This runs the suite on the .venv python
saguaro.sh makes (Windows: START-SAGUARO.bat), discovers it the way the documented command does -
`python -m unittest discover -s tools -p "test_*.py"` from the checkout, with tools/ itself the top level, since a
start directory without an __init__.py is not importable as a package - and ends with one summary line on stdout,
exiting nonzero on any failure or error:

    python3 tools/run_tests.py
    tools: 4436 tests in 328.8s - 4346 ok, 86 skipped, 4 failed

The suite runs in parallel by default: each discovered test module runs in its own process (the unittest discovery
of one module, `python -m unittest <module>`, the same tests the in-process run would run - the count, the pass/
skip/fail set and the skip reasons come out the same for all but the suite's machine-load-sensitive tests,
only the order changes; the verdict comparison and its exceptions are in REPORT-tools-suite-fast.md), -j workers
at a time, default min(8, cpus/4).  Every worker gets its own temp dir and its own card-hold dir under a per-run
system-temp dir - not under scratch/: chromium's headless singleton socket lives at
<TMPDIR>/org.chromium.Chromium.XXXXXX/SingletonSocket, a UNIX socket whose path the kernel caps at 107 chars
(sun_path), and a worker dir under scratch/ overflows it on this checkout - test_page_check's chromium page loads
died SIGABRT on every pool run until the worker temp dirs moved (ALONE_MODULES below has the full account); the
run's own child-output files stay under the ignored scratch/ (the suite's starts read SAGUARO_HOLD_DIR, never the
box's live hold; every port the suite binds is an ephemeral one, bind(..., 0) - no two modules can meet on a
port), and the slowest modules go first so the tail is not one module alone.  `-j 1` (or `--serial`) is the old
one-process run; `--results-out PATH` writes the per-test verdict list (one `test id<TAB>ok|skipped|failed|errored[<TAB>reason]`
line per test, sorted) the two runs are compared with - the equivalence proof of PLAN-tools-suite-fast.md.  No
module runs alone: ALONE_MODULES below - the plan's "modules that cannot share the machine" list - is empty.
test_page_check was on it while its chromium aborts went unexplained; the root cause turned out to be the worker
temp dirs' path length, not machine contention, and the module shares the machine again.  The mechanism stays for
a module that genuinely cannot share one: its child would run before the parallel wave, one at a time, its output
to files under the run's scratch dir rather than the pool's pipes.  Every module is CPU-only by construction (no
GPU, no engine, no network), and every port is an ephemeral bind.

The unittest progress and any failure traceback go to the child's stderr (shown for a failing module); the line
above is the run's verdict on stdout.  A test whose optional module is missing (jinja2, regex, Textual, psutil,
gguf) skips with the module named in its reason instead of erroring - the setup's .venv carries them all, so under
it they run.  CPU only: no GPU, no engine, no network; the suite writes only under scratch/ and the temp dir.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = "tools"                  # (the suite's folder: every test_*.py under it, the packages inside included)
PATTERN = "test_*.py"                # (the release check's and CI's pattern: docs/RELEASE-CHECKS.md, tests.yml)
MARKER = "SAGUARO_TESTS_VENV"        # (set in the child: it is the .venv python now - run the suite, do not re-exec)
RESULT_MARK = "SAGUARO_TEST_RESULT\t"   # (the child's per-test verdict line's prefix on its stdout)
SUMMARY_MARK = "SAGUARO_TEST_SUMMARY\t" # (the child's unittest count line: testsRun, failed, errored, skipped)
STDOUT_AT_IMPORT = sys.stdout           # (the verdict line's way out even if a test left sys.stdout replaced)
MODULE_TIMEOUT = 3600                # (one module's wall-clock cap: the slowest measured is ~300 s serial; the cap
                                     #  is a hang-net, never a budget - subprocess.run kills the child when it hits
                                     #  the cap, and the except branch below reports that module as crashed)

# (PLAN-tools-suite-fast.md's measure: the slowest modules of the 2026-12-22 serial run, wall seconds -
#  scratch/module_times.txt.  They start first so the 8 workers' tail is not one of them landing last; the
#  rest keep the discovery order.  A stale list costs scheduling only, never correctness.)
SLOW_FIRST = ("test_rename_upstream", "card_tests.test_port_batch", "test_page_check", "test_setup_dash",
              "test_setup_tui", "test_raw_alloc_lint", "test_hip_compat", "qwen4.test_restore_check")

# (PLAN-tools-suite-fast.md: "modules that cannot share the machine run alone, listed by name with the reason."
#  Empty.  The one module ever listed here, test_page_check, failed for a reason nothing to do with sharing the
#  machine: chromium's headless singleton socket lives at <TMPDIR>/org.chromium.Chromium.XXXXXX/SingletonSocket
#  - a UNIX socket whose path the kernel caps at 107 chars (sun_path, NUL included) - and this runner put the
#  children's TMPDIR under scratch/, where <root>/scratch/saguaro-tests-par-XXXXXXXX/w0 is 75 chars on this
#  checkout: socket path 120, "Socket path too long" (process_singleton_posix.cc:315), SIGABRT on every page
#  load, in every pool run (par_run{2,3,4} 2026-12-22 22:56-23:50, the review's 02:07 re-run) and in the alone
#  phase's own child (a0 is as long as w0) - the 2026-12-23 03:35/03:53 suite runs.  Caught first-hand 04:07 by
#  scratch/watch_chrome_window.py's stderr-capturing wrapper (scratch/chrome_wrap/chromium) at its 10th
#  iteration - the one whose TMPDIR, scratch/watch_window/it10, is 63 chars and makes the socket path 108, one
#  over the cap; iterations 1-9 (62 chars, socket path exactly 107) passed, which is also why the earlier
#  "intermittent machine-load windows" reading was wrong: every probe dir under 63 chars passed and every
#  runner-context dir (75+) failed, deterministically, in any context - pool, alone-phase, or a plain --run-one
#  child under the runner's work dir (scratch/exp_parent_discover.py: the same child passes from a 56-char
#  TMPDIR whether the parent ran discovery or not).  The fix is the worker temp dirs moving to the system temp
#  (run_parallel below: 34 chars, 28 under the cap at any checkout depth, the serial path's own precedent); the
#  module shares the machine again and the list is empty.  The mechanism stays for a module that genuinely
#  cannot share one.)
ALONE_MODULES = ()


def venv_python() -> str:
    """The interpreter to run the suite on: the .venv python the setup makes and pip-installs into, or - when this
    checkout has no .venv - the running python if it is itself a venv's (the caller chose one); "" when neither:
    there is no python here the suite's packages can be imported on."""
    cand = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    if cand.exists():
        return str(cand)
    return "" if sys.prefix == sys.base_prefix else sys.executable


def default_jobs() -> int:
    """-j's default: min(8, cpus/4) (PLAN-tools-suite-fast.md) - the suite's modules are mostly one busy process
    each, so more workers than a quarter of the cores just contend."""
    return max(1, min(8, (os.cpu_count() or 4) // 4))


def discover():
    """The suite as the documented command discovers it: every test_*.py under tools/, tools/ the top level."""
    return unittest.TestLoader().discover(str(ROOT / SUITE_DIR), pattern=PATTERN, top_level_dir=str(ROOT / SUITE_DIR))


def module_units(suite) -> list[str]:
    """The parallel run's units: the discovered test files, each under its discovery name.  One module object per
    file, except a test file another module imports (test_setup_plan pulls tools.test_setup_qfn's SetupFlow in):
    that import's module object names the same file as the file's own - the file's own name is the unit, and the
    imported class's tests travel with the importing module, exactly as the in-process run has them."""
    import sys as _sys
    first: dict = {}                       # {resolved file: the module name chosen as the file's unit}
    order: list = []                       # the module objects in discovery order
    seen: set = set()

    def walk(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                walk(t)
                continue
            mod = type(t).__module__
            if mod in seen:
                continue
            seen.add(mod)
            f = getattr(_sys.modules.get(mod), "__file__", None)
            if f is None:
                continue
            f = str(Path(f).resolve())
            order.append(mod)
            if f not in first:
                first[f] = mod
            elif not mod.startswith("tools.") and first[f].startswith("tools."):
                first[f] = mod             # (the file's own discovery name wins over an import's)
    walk(suite)
    units, got = [], set()
    for m in order:
        u = first[str(Path(_sys.modules[m].__file__).resolve())]
        if u not in got:
            got.add(u)
            units.append(u)
    return units


class VerdictResult(unittest.TextTestResult):
    """The in-process run's per-test verdicts in the --results-out shape: one (id, ok|skipped|failed|errored,
    reason) per test id - the list the parallel and the serial runs are compared with."""
    verdicts: dict = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.verdicts = {}

    def _record(self, test, outcome, reason=""):
        self.verdicts[test.id()] = (outcome, reason)

    def addSuccess(self, test):
        self._record(test, "ok")
        super().addSuccess(test)

    def addFailure(self, test, err):
        self._record(test, "failed")
        super().addFailure(test, err)

    def addError(self, test, err):
        self._record(test, "errored")
        super().addError(test, err)

    def addSkip(self, test, reason):
        self._record(test, "skipped", str(reason))
        super().addSkip(test, reason)

    def addExpectedFailure(self, test, err):
        self._record(test, "ok")
        super().addExpectedFailure(test, err)

    def addUnexpectedSuccess(self, test):
        self._record(test, "failed")
        super().addUnexpectedSuccess(test)


def write_results(path: str, verdicts: dict) -> None:
    lines = [f"{tid}\t{v[0]}" + (f"\t{v[1]}" if v[1] else "") for tid, v in sorted(verdicts.items())]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def verdict_line(text: str) -> None:
    """The run's summary line on stdout: out the wrapper sys.stdout started as - a test may leave sys.stdout
    replaced in this process (the serial run's summary was once lost that way), and the import-time wrapper is the
    real stdout either way."""
    out = STDOUT_AT_IMPORT if not getattr(STDOUT_AT_IMPORT, "closed", False) else sys.stdout
    print(text, file=out, flush=True)


def run_suite(results_out: str | None) -> int:
    """The serial run: the whole suite in this process, as before - `--results-out` also writes its per-test
    verdict list."""
    os.chdir(ROOT)                                    # (the suite runs from the checkout, as CI and the release check do)
    # the card hold (PLAN card-hold): the suite's starts read a file of its own, never the box's live hold
    os.environ.setdefault("SAGUARO_HOLD_DIR", str(Path(tempfile.mkdtemp(prefix="saguaro-tests-hold-")) / "cards.hold.d"))
    os.environ.pop("SAGUARO_HOLD_TOKEN", None)
    suite = discover()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=1, resultclass=VerdictResult).run(suite)   # (tracebacks to stderr)
    ran, failed, errored = result.testsRun, len(result.failures), len(result.errors)
    skipped = len(getattr(result, "skipped", []))
    secs = time.monotonic() - started
    if results_out:
        write_results(results_out, result.verdicts)
    verdict_line(f"tools: {ran} tests in {secs:.1f}s - {ran - failed - errored - skipped} ok, {skipped} skipped, "
                 f"{failed + errored} failed")
    return 0 if result.wasSuccessful() else 1


def run_one_module(name: str) -> int:
    """The child: one module's tests, `python -m unittest <name>`'s set, one SAGUARO_TEST_RESULT line per test on
    stdout (the parent's pool parses them); the module's own progress and tracebacks stay on stderr."""
    os.chdir(ROOT)
    suite = unittest.TestLoader().loadTestsFromName(name)
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=1, resultclass=VerdictResult,
                                     stream=sys.stderr).run(suite)
    # (the verdict lines go out the stdout this process started with, not sys.stdout: a test may have left
    #  sys.stdout replaced - test_check_non_linux's two-threads redirect_stdout leaks a StringIO that way, which
    #  once cost this child its whole verdict list)
    out = STDOUT_AT_IMPORT if not getattr(STDOUT_AT_IMPORT, "closed", False) else sys.stdout
    for tid, (outcome, reason) in sorted(result.verdicts.items()):
        out.write(RESULT_MARK + f"{tid}\t{outcome}" + (f"\t{reason}" if reason else "") + "\n")
    skipped = len(getattr(result, "skipped", []))
    out.write(SUMMARY_MARK + f"{result.testsRun}\t{len(result.failures)}\t{len(result.errors)}\t{skipped}\n")
    out.flush()
    ran, failed, errored = result.testsRun, len(result.failures), len(result.errors)
    secs = time.monotonic() - started
    sys.stderr.write(f"[{name}] {ran} tests in {secs:.1f}s, {failed + errored} failed\n")
    return 0 if result.wasSuccessful() else 1


def run_parallel(jobs: int, results_out: str | None, target: str) -> int:
    """The parallel run: the modules in -j worker processes.  Each worker gets its own temp dir and card-hold dir
    under a per-run system-temp dir (TMPDIR: the tests' tempfile calls and chromium's singleton socket - under
    scratch/ the latter overflowed the kernel's 107-char sun_path cap and killed test_page_check's page loads,
    ALONE_MODULES above has the account; the run's child-output files stay under scratch/); the slowest modules
    start first (SLOW_FIRST); any ALONE_MODULES run before the wave, one at a time, each in its own child with
    its output to files (the list is empty - see ALONE_MODULES above)."""
    os.chdir(ROOT)
    suite = discover()
    units = module_units(suite)
    alone_set = set(ALONE_MODULES)
    alone = [m for m in units if m in alone_set]
    shared = [m for m in units if m not in alone_set]
    rank = {m: i for i, m in enumerate(SLOW_FIRST)}
    shared.sort(key=lambda m: (rank.get(m, len(rank)), m not in rank))
    # (scratch/ is git-ignored and untracked: on a fresh clone it does not exist yet, and the parallel path's
    #  one documented command would crash in the parent before any test runs - the old serial path used the
    #  system temp and never needed it)
    (ROOT / "scratch").mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="saguaro-tests-par-", dir=str(ROOT / "scratch")))
    # (the children's own temp dirs: the system temp, not under scratch/ above - chromium's headless singleton
    #  socket is <TMPDIR>/org.chromium.Chromium.XXXXXX/SingletonSocket, capped at 107 chars by the kernel's
    #  sun_path, and a worker dir here made that path 120 on this checkout: test_page_check's page loads died
    #  SIGABRT in every pool run and in the alone phase's child alike (ALONE_MODULES above has the full
    #  account).  The system temp keeps it 34 chars at any checkout depth - the serial path's own precedent.)
    tmpwork = Path(tempfile.mkdtemp(prefix="saguaro-tests-par-"))
    verdicts: dict = {}
    totals = [0, 0, 0, 0]              # (summed over the modules: unittest's own testsRun, failures, errors, skipped)
    crashed: list[str] = []
    started = time.monotonic()
    lock = threading.Lock()

    def one(idx: int, name: str, capture: bool = True) -> tuple:
        wdir = tmpwork / f"{'w' if capture else 'a'}{idx}"
        wdir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, MARKER: "1",
               # (tools/ the top level - the suite's own imports - and the checkout root: a few test modules import
               #  `from tools.x import ...` / `from serve... import ...`, which the serial run resolves because other
               #  modules leave the root on sys.path; each child sees both from the start)
               "PYTHONPATH": os.pathsep.join([str(ROOT / SUITE_DIR), str(ROOT)]),
               "TMPDIR": str(wdir), "TMP": str(wdir), "TEMP": str(wdir),
               "SAGUARO_HOLD_DIR": str(wdir / "cards.hold.d"), "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("SAGUARO_HOLD_TOKEN", None)
        argv = [target, str(Path(__file__).resolve()), "--run-one", name]
        t0 = time.monotonic()
        got = 0
        try:
            if capture:
                p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True,
                                   timeout=MODULE_TIMEOUT)
                out, err, rc = p.stdout, p.stderr, p.returncode
            else:
                # (the ALONE_MODULES child: its output to files under this run's scratch/ - the context the
                #  module's direct-child reproductions passed in - not the pool's pipes)
                out_f, err_f = work / f"{name}.out", work / f"{name}.err"
                with open(out_f, "wb") as fo, open(err_f, "wb") as fe:
                    p = subprocess.run(argv, cwd=ROOT, env=env, stdout=fo, stderr=fe,
                                       timeout=MODULE_TIMEOUT)
                out = out_f.read_text(encoding="utf-8", errors="replace")
                err = err_f.read_text(encoding="utf-8", errors="replace")
                rc = p.returncode
            for line in out.splitlines():
                if line.startswith(RESULT_MARK):
                    parts = line[len(RESULT_MARK):].split("\t")
                    with lock:
                        verdicts[parts[0]] = (parts[1], parts[2] if len(parts) > 2 else "")
                    got += 1
                elif line.startswith(SUMMARY_MARK):
                    parts = line[len(SUMMARY_MARK):].split("\t")
                    with lock:
                        for i in range(4):
                            totals[i] += int(parts[i])
        except Exception as e:                                    # (a crash is this module's verdict, not the run's)
            out, err, rc = "", f"{name}: {type(e).__name__}: {e}", -1
        secs = time.monotonic() - t0
        if rc not in (0, 1) or (rc == 1 and got == 0):
            crashed.append(name)
        print(f"[{name}] {secs:.1f}s, {got} tests, rc {rc}", file=sys.stderr, flush=True)
        if rc != 0:
            sys.stderr.write((err or "")[-4000:] + ("\n" if err else ""))
        return name, rc, got

    def count(s):
        return sum(count(t) if isinstance(t, unittest.TestSuite) else 1 for t in s)

    expected = count(suite)
    try:
        for i, name in enumerate(alone):
            one(i, name, capture=False)          # (the ALONE_MODULES: one at a time, before the wave)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(lambda a: one(*a), enumerate(shared)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(tmpwork, ignore_errors=True)
    ran, failed, errored, skipped = totals    # (unittest's own counts summed over the modules: the serial run's
                                              #  `Ran N ... skipped=` numbers per module - a parameterized test's
                                              #  skipped subtests count once each there, while the verdict list's
                                              #  subtest-id lines are the equivalence artifact, not these counts)
    secs = time.monotonic() - started
    if results_out:
        write_results(results_out, verdicts)
    note = ""
    if ran != expected:                       # (every test of the discovery must report: a silent module is a bug)
        note = f" - EXPECTED {expected}, GOT {ran}"
    crashed_note = f" - {len(crashed)} module(s) crashed: {', '.join(crashed)}" if crashed else ""
    verdict_line(f"tools: {ran} tests in {secs:.1f}s - {ran - failed - errored - skipped} ok, {skipped} skipped, "
                 f"{failed + errored} failed{crashed_note}{note}")
    return 1 if note or crashed or failed or errored else 0


def real_tempdir() -> None:
    """The temp folder by its real path, here and in every child: macOS's TMPDIR is under /var, a link to
    /private/var, and a test that compares a path it made with one the code resolved failed on the spelling."""
    tempfile.tempdir = os.path.realpath(tempfile.gettempdir())
    os.environ["TMPDIR"] = tempfile.tempdir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description=__doc__.split("\n")[0])
    ap.add_argument("-j", "--jobs", type=int, default=None,
                    help=f"worker processes for the module-parallel run (default min(8, cpus/4) = {default_jobs()}); "
                         "1 is the old serial run")
    ap.add_argument("--serial", action="store_true", help="the old one-process run (= -j 1)")
    ap.add_argument("--results-out", default=None,
                    help="write the per-test verdict list here (the parallel/serial equivalence comparison)")
    ap.add_argument("--run-one", default=None, help=argparse.SUPPRESS)   # (the child's mode: one module)
    a = ap.parse_args(argv)
    real_tempdir()
    if a.run_one is not None:
        return run_one_module(a.run_one)
    target = venv_python()
    if target == "":
        sys.exit("no .venv in the checkout and this python is not a venv's: run ./saguaro.sh --setup "
                 "(Windows: START-SAGUARO.bat) - it makes .venv and pip-installs the suite's packages into it")
    if target != sys.executable and not os.environ.get(MARKER):
        try:
            p = subprocess.run([target, str(Path(__file__).resolve()), *sys.argv[1:]],
                               env={**os.environ, MARKER: "1"})
        except OSError as e:
            sys.exit(f"the .venv python ({target}) would not run ({e}): run ./saguaro.sh --setup again - it "
                     "rebuilds a .venv that failed half-way")
        return p.returncode
    jobs = 1 if a.serial else (a.jobs if a.jobs is not None else default_jobs())
    if jobs < 1:
        sys.exit(f"-j must be at least 1 (got {jobs})")
    if jobs == 1:
        return run_suite(a.results_out)
    return run_parallel(jobs, a.results_out, target)


if __name__ == "__main__":
    sys.exit(main())