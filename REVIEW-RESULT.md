# REVIEW-RESULT.md - snapshot-copy-p2p (issue #28), round-3 review of git diff 8f4c781c2e3af615ab8f5013d5c703c2071178fb..HEAD

FIX-FIRST - one ground, unchanged from the two prior reviews (75300eee4, 3e74178ea): the plan-named HIP syntax check
(the Verify line, PLAN-snapshot-copy-p2p.md:20) is not run. The fix pass's disposition (FIX-REPORT.md B1, rounds
b41406b91 and 13c21cfb1) is that the check is unrunnable on this host and is left manager-owed with its exact
command; I re-verified that disposition first-hand at this tip (below) and endorse it as the honest handling - but
the brief's binding rule is what it is: a required item missing or deferred by the coder is FIX-FIRST, never
MERGE / MERGE-WITH-NITS, whatever the reason given. The p4-unit-13 precedent (5cdb514a3, 3eda7e441, df67c8a23,
5a933fd36, as FIX-REPORT.md:16-18 records) returned FIX-FIRST on this same ground round after round with each
FIX-REPORT the accepted disposition; a further coder round cannot run the check on a host without ROCm, so the
ground goes to the manager with the command recorded under B1 - it is not new work for the coder. Everything else
is clean: no high or medium finding, the prior reviews' N1/N2 are fixed and verified (below); one new low doc nit
(N1: the FIX-REPORT's `hip_backend.cmake:101` citation is off - the line is :58).

Scope: the seven commits d8e3814c3 (the fixes) + 75300eee4 (review 1) + d5c2b2853 / e639a10ab (nits) + b41406b91
(fix report 1) + 3e74178ea (review 2) + 13c21cfb1 (fix report 2) against PLAN-snapshot-copy-p2p.md (the plan of
record: items 1-3, UPDATE 1, RULE D-054), REPORT-snapshot-copy-p2p.md and FIX-REPORT.md. The code is byte-identical
to review 2's tip b41406b91 (`git diff b41406b91..HEAD` over engines/, CHANGELOG.md, VERSION, serve/, tools/,
include/, src/ is empty - the delta since is FIX-REPORT.md alone), so every claim re-verified below was re-checked
against the same bytes the two prior reviews verified; I still re-ran the CPU verification first-hand at this tip
(under "My runs").

## Findings

### B1 (FIX-FIRST) - the plan-named HIP syntax check is not run; unrunnable on this host, manager-owed

The plan's Verify line (PLAN-snapshot-copy-p2p.md:20) names four checks: CPU ctest, serve suite, CUDA sm_75 build,
HIP syntax check. The first three are done (below). The fourth is not run by the coder in any round, and cannot be
run by the coder or by me on this host. I re-verified the un-runnability first-hand at this tip, every step inside
the worktree:

- The tool drives ROCm's clang at its own first gate: `tools/hip_syntax_check.py:94-97`
  (`clang = rocm / "llvm" / "bin" / "clang++"`, `FileNotFoundError` when absent); `--rocm` defaults to
  `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` / `/opt/rocm` (`hip_syntax_check.py:118`). printenv-checked in my shell:
  neither env var is set (only `HIP_VISIBLE_DEVICES`, empty). `/opt/rocm` itself was never probed - outside the
  worktree, barred by this run's bounds; the unset env vars and the in-worktree demo below settle un-runnability
  without it.
- No ROCm tree is in-tree: `git ls-files '*clang*'` names only `tools/test_setup_clangcl.py` (a test, not a
  compiler tree).
- The tool's second prerequisite is also absent: `--ggml` defaults to `third_party/llama.cpp`
  (`hip_syntax_check.py:95`, gate at :98-99) - `third_party/` holds beellama.cpp, exllamav3, ggml, wheels; no
  llama.cpp. It is gitignored (`.gitignore:34`) and setup.py-fetched at `LLAMA_CPP_COMMIT` `3cf03257f2...`
  (`setup.py:30-31`, `get_llama_cpp()` at :773-775) - fetching it would write outside the tracked tree and still
  would not supply ROCm.
- In-worktree demo re-run at this tip, nothing outside the worktree touched (`--rocm` and `TMPDIR` both point
  inside, the sanctioned venv interpreter): `TMPDIR=scratch/review28-round3/tmp
  /opt/llm/saguaro/.venv/bin/python tools/hip_syntax_check.py --rocm scratch/review28-round3/rocm-absent <the three
  changed files>` fails at the tool's own first gate - `FileNotFoundError:
  scratch/review28-round3/rocm-absent/llvm/bin/clang++ not found` (`hip_syntax_check.py:97`), log
  `scratch/review28-round3/hip_syntax_check_demo.log`. The gate is above the tool's tempdir use, so the tempdir was
  never reached and nothing was written.
- The check is not a GPU test either (it runs no binary and no GPU - `-fsyntax-only`), so it is not among the
  GPU-owed tests my run instructions hand to the manager; it is simply unrunnable on this host, full stop.

Risk evidence (the fix pass's, re-verified): the diff's only new CUDA API name is `cudaGetLastError` - zero
occurrences in `conversation_copy.hpp` at the base (8f4c781c2), three at HEAD - and it is already mapped for the
qfn HIP build: `engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83`, `#define cudaGetLastError
hipGetLastError` (read first-hand). `std::atexit` (`<cstdlib>`) and `std::snprintf` (`<cstdio>`) are standard with
the headers included; the CUDA sm_75 build compiles all three changed sources (my incremental build at this tip is
a complete no-op, rc=0, 0 Building/Linking lines, `scratch/review28-round3/build-incremental.log`). Low risk - but
the rule does not weigh risk; running the check is the manager's.

Manager-owed command (on a ROCm host; the tool's default scope is the top-level `src/*.cu`, so the engines/qfn
files must be passed explicitly):

    python tools/hip_syntax_check.py --rocm <rocm-install> --ggml third_party/llama.cpp \
        engines/qfn/src/core/conversation_copy.hpp \
        engines/qfn/include/strata/program/vram_live.hpp \
        engines/qfn/src/core/conversation_snapshot.cpp

and/or the engines/qfn HIP build itself as the check: `cmake -S engines/qfn -B <dir> -DSAGUARO_ENABLE_HIP=ON`
(the option at `engines/qfn/CMakeLists.txt:102`, read first-hand; `find_package(hip REQUIRED)` at :334;
`find_package(hip CONFIG REQUIRED)` at `cmake/hip_backend.cmake:58`, read first-hand - see N1 for the FIX-REPORT's
off citation) on a host with ROCm's hip/hipblas.
Also available on any CPU host: `tools/test_hip_compat.py` - the name-mapping scanner, "No ROCm or GPU needed";
not run by the coder rounds and not run by me: it is not the plan's named check.

### High / medium findings: none

The three fixes were verified sound by the two prior reviews against these same bytes; I re-verified their load-
bearing parts first-hand at this tip:

- **Report-and-clear** (`engines/qfn/src/core/conversation_copy.hpp:134-146`): every failure return (stream
  creation, enqueue, sync) consumes the thread's last-error slot with `(void) cudaGetLastError()` (:140, :146)
  before returning `e`; the caller still reports `e` unchanged. The success paths are byte-identical to the base
  (the diff restructures only the failure arms; `if (queued) return e;` keeps the queued semantics - read in the
  diff). All three callers report the returned error and never re-read the slot: `transfer()`
  (`conversation_snapshot.cpp:250-256`), `copy()` (`conversation_state.cpp:63-70`), `conversation_kv_copy()`
  (`conversation_snapshot.cpp:469`). The exit chain that the fix severs is as the report says: the give's
  `(void) persist_slot(...)` (`generate.cpp:25179`, read first-hand) ignores the failed save, `session_zero` ->
  `kv_stream_reset` -> `check()`'s `cudaGetLastError()` + `std::exit(1)` (`engines/qfn/src/kernels/cuda/kv_stream.cu:16-22`,
  read first-hand). A sticky fault is not cleared by the consume (the report's claim; CUDA semantics), so D-054's
  "request-level error only when the alternative is a crash" is untouched.
- **atexit stop** (`engines/qfn/include/strata/program/vram_live.hpp:72`): `std::atexit(&stop)` before the thread
  starts (read first-hand); atexit handlers and static destructors share one LIFO stack, so `stop()` runs before
  any static constructed before the beat - the field's `static strata::program::VramLive vram_live`
  (`generate.cpp:16479`, read first-hand) qualifies; the normal teardown's explicit `stop()`
  (`generate.cpp:30453-30454`, read first-hand) is unchanged. `stop()` is idempotent and bounded (waits up to 3 s,
  `vram_live.hpp:86-89`), so a repeated beat()/exit registration is harmless. The new test pins it in both
  directions (the coder verified both; the test is CPU and passes here).
- **Enriched failure line** (`conversation_snapshot.cpp:252-254`, read first-hand): ` (dst=%p src=%p n=%zu)` via
  `std::snprintf` into a 160-byte stack buffer; no test or doc pins the old shape (the prior review grepped; the
  code is unchanged since).

### Nits

- **N1 (low, doc)** - FIX-REPORT.md:52-53 cites `cmake/hip_backend.cmake:101` for `find_package(hip CONFIG
  REQUIRED)`; the actual line is `cmake/hip_backend.cmake:58` (read first-hand - :101 is the continuation of the
  compat-header gate's FATAL_ERROR at :99-102, not a find_package). The prior review (3e74178ea) recorded "B1's citations re-checked with no inaccuracy found
  (hip_backend.cmake:101, ...)", so the miss passed two rounds. The manager-owed command itself is unaffected
  (the citation is context, not the command), and the engines/qfn HIP build is a manager action either way - but
  the fix pass should not re-cite a line it has not read. No code impact.
- No other nit: no new finding this round beyond N1. The prior reviews' nits stay fixed and re-verified at this
  tip: round-1 N1 (d5c2b2853) - both new test files end with a trailing newline (xxd-checked: both end `7d0a`);
  round-1 N2 (e639a10ab) - the REPORT's Step-1 figures reconcile to one cell count (4004 cells
  `conversation_snapshot.cpp:91`; K/V 2,050,048 B; scales 64,064 B;
  idx 512,512 B - the products at `conversation_snapshot.cpp:107-110` read first-hand; the kept-count/GGUF caveats
  said).

## Checks the brief names (each with what I did)

- **Correctness bugs**: none found (above).
- **Feature OFF unchanged**: there is no feature flag; the behavioural change is only on failure paths. The success
  paths of `copy_nonblocking` are byte-identical (diff read); the enriched line appears only on failure; the atexit
  registration changes exit-time behaviour on every path - which is the fix's purpose (the field crash was an exit
  path), and the explicit teardown stop is unchanged. No existing test was modified (the diff adds two new test
  files; `git diff --stat` over the range shows no edits to any existing test).
- **Locks / threads / stdout**: no new locks; the detached beat thread pre-exists (the diff only adds the atexit
  registration); no new stdout surface in engine code (the one new line is a single `snprintf` into one string).
  The new CPU test forks and reads the child's stdout through a pipe - no interleaving risk.
- **Generated files**: 0 lines across `serve/qfn_engine.py`, `serve/`, `tools/saguaro/`, `engines/qfn/serve/`,
  `wire/`, `tuning/` (`git diff --name-only` over the range for those paths is empty).
- **Tests exercise the change**: yes, directly. `vram_live_exit_test` (CPU, passes here, 1.3 s) reproduces the
  field's exit(1)-under-a-ticking-beat and pins FN-COMPLETED-before-teardown; `conversation_copy_fail_quiet_test`
  (GPU lane) pins report-and-clear on a real failed copy - it skips 77 with no device visible (the latched
  `cudaErrorNoDevice` cannot be cleared; measured by the coder on CUDA 13.1), so its contract path is GPU-owed.
  Nothing answered->refused, no assertion weakened: both test files are new; no existing test changed.
- **No paths outside the repo, no secrets**: the code diff contains no absolute path (`grep` over the diff: none)
  and no secret-like string (grep: none). The REPORT's build commands name `/usr/local/cuda-13.1/bin/nvcc` (a
  compiler path, as the plan itself directs) and the sanctioned venv interpreter; no secrets anywhere.
- **Plan conformance**: below.

## Plan conformance (every numbered item the PLAN and its binding UPDATE/RULE require)

- **Item 1** (read the save path; name the faulting copy with file:line): **done** (d8e3814c3; REPORT Step 1 -
  the suspect named: part 4 `idx_pooled`, src from the slot's VMM spool `layer.cpp:3452` - read first-hand; the
  five exclusions with evidence; the bisect's weakness stated; the report's caveat that the root cause needs the
  manager's GPU run is honest and stands).
- **Item 2** (why a failed save ends the engine): **done** (REPORT Step 2 - the exit chain re-verified end to end
  at this tip: `generate.cpp:25179` -> session_zero per stage -> `kv_stream.cu:16-22`'s `check()` exit(1); the
  SIGABRT mechanism (beat vs statics at exit) verified; UPDATE 1's vector<string>-assignment hypothesis corrected
  to the VramLive teardown race, matching the frames and the code).
- **Item 3** (fix both with the smallest change; CPU tests; the manager's repro): **done** (d8e3814c3 - three
  fixes, two new tests, the repro section in REPORT with the config, the two-prompt sequence, the expected
  before/after lines, and the UPDATE 1 variant; the repro is GPU-owed, listed below).
- **UPDATE 1** (the cache-save investigation with P2P_HANDOFF unset; find and fix the SIGABRT race; the repro
  variant; the mode-2 note-only item): **done** (the report's Step 1/2 cover the cache-save path; the atexit fix
  removes the SIGABRT; the repro section carries the variant; the P2P_HANDOFF=2 note is in REPORT's note-only
  section, per the plan).
- **RULE D-054**: **conforms** - a failed save is skipped and logged, the give proceeds, no request-level error is
  introduced, sticky faults still end the request (the consume does not clear them).
- **Verify: CPU ctest**: **done** - the coder's full run (296 tests, 83 failures all environmental, triaged in
  REPORT) plus my re-run at this tip: the eleven diff-relevant modules one at a time, GPUs hidden - 8 pass
  (`vram_live_exit_test`, `conversation_host_copy_test`, `conversation_split_failure_test`,
  `conversation_validation_test`, `slot_sizing_test`, `session_save_reclaim_test`,
  `conversation_cache_publication_test`, `device_error_test`), 3 skip-77 as designed (`conversation_copy_fail_quiet_test`,
  `conversation_snapshot_test`, `conversation_copy_streams_test`); logs `scratch/review28-round3/ctest-*.log`.
- **Verify: serve suite**: **done** - my run at this tip, NVML-stubbed (stub verified zero nvml symbols), GPUs
  hidden, TMPDIR inside the worktree: `Ran 2070 tests in 687.291s ... OK (skipped=24)`, zero FAIL/ERROR
  (`scratch/review28-round3/serve-suite.log`); the version gate
  (`serve/test_update.py::test_version_file_is_the_changelog_s_release`, :112-119) passes explicitly
  (`scratch/review28-round3/test_update.log`, 31 tests OK).
- **Verify: CUDA sm_75 build**: **done** - the build cache matches the plan's flags
  (`CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`,
  `SAGUARO_BUILD_TESTS`/`SAGUARO_BUILD_CONVERSATION_TESTS` ON, Release); my incremental build at this tip is a
  complete no-op, rc=0, 0 Building/Linking lines (the engine binary built in earlier rounds, never run - not by me
  either).
- **Verify: HIP syntax check**: **MISSING** - the sole FIX-FIRST ground, B1 above.
- **CHANGELOG line under 1.3.12 (credit issue #28)**: **done** (the `### Saguaro 1.3.12 (unreleased)` section,
  issue #28 named in the entry; `VERSION` = `1.3.12-dev`; the gate passes - above).
- **REPORT-snapshot-copy-p2p.md**: **done** (present, tracked; its claims are the ones verified here).
- **Named paths, plain messages, no attribution, no push**: **done** - the commit messages over the range name
  their paths; trailers grepped over `8f4c781c2..HEAD`: no Co-Authored-By / Claude-Session / Assisted-by lines;
  the branch has no upstream (never pushed).

## Observations for the manager (no action required of the coder)

- **O1 - the GPU/HIP-owed list** (nothing in any round touched a GPU): (1) the HIP syntax check on a ROCm host -
  B1's command above - and/or the engines/qfn HIP build (`SAGUARO_ENABLE_HIP=ON`); optionally
  `tools/test_hip_compat.py` (CPU-only). (2) The GPU repro on mangonel (REPORT's "Repro for the manager": 2 x T4,
  uneven 28/12 `--layer-split`, the issue's settings, the two-prompt sequence, `SAGUARO_P2P_HANDOFF=1`, and the
  UPDATE 1 variant with it unset) - the enriched `(dst=... src=... n=...)` line is what names the failing part:
  `src` in the slot's VMM spool range = part 4 (`idx_pooled`, the suspect); `src` in a host pool piece = parts
  0-3 (reopens that analysis - send the line back). (3) `conversation_copy_fail_quiet_test` with a device visible
  (should pass, not skip - the contract path). (4) `conversation_snapshot_test` and `conversation_copy_streams_test`
  with a device (GPU lane, should pass).
- **O2 - the disclosed queued-path follow-up** (REPORT's open question 2): `copy_stream_done`, `narrow_sync`,
  `order_after_queued` still return sync errors without consuming the slot; not the field path (the save syncs
  inside `copy_nonblocking`, which now consumes); left alone for the minimal change - the prior reviews endorsed
  this, I concur.
- **O3 - the sibling `maya::program::VramLive`** (`include/maya/program/vram_live.hpp`, no stop()/atexit) is out
  of scope for this diff (issue #28 is the qfn engine's); flagged like the UPDATE_EXIT sibling precedent - the
  manager's call whether the same exit-path class deserves a look there.
- **O4 - the stray untracked root copy of `issue-28-comment-0419.md`** - left as found by every round (untracked,
  not part of the diff; the `ref/` copy is the house location).
- **O5 - the tracked task files** (REPORT/FIX-REPORT/REVIEW-RESULT on this branch) vs
  `tools/test_repo_tidy.py`'s `test_no_task_files_tracked` - the rc-final untracking is the manager's policy call;
  this task's instructions direct these files to be committed. The gate already failed on this branch's tracked
  task files before this round (disclosed by the prior rounds, not new).
- **O6 - the copy's root cause is deliberately not speculatively fixed** (REPORT's caveat): the skip-and-log is
  the safe D-054 avoidance; a targeted fix (e.g. a registered bounce for a confirmed part-4/VMM cause) follows
  the manager's GPU evidence. I concur - a speculative retry could escalate a clean failure to a sticky fault.

## Rules checked

Rules checked: D-054 (conforms: skip-and-log - the failed save is logged and the give proceeds,
`generate.cpp:25179`; no request-level error introduced; sticky faults still end the request - the consume does
not clear them. `plans/arch-next/SPEC-saguaro.md` and `tools/review_lint.py` are absent from this worktree -
ls-checked - so the rule ids come from the plan's own RULE D-054 paragraph.)

## My run (conditions)

CPU only; one test module at a time; no GPU, no engine, no CUDA/HIP test binary, no nvidia-smi (the incremental
build compiles only; the CUDA-visible devices were hidden with `CUDA_VISIBLE_DEVICES=-1` for every ctest and serve
run; the NVML stub `scratch/review28/nvml-stub/libnvidia-ml.so.1` verified zero nvml symbols before use). No path
outside the worktree read, listed or written - `/opt/rocm` was never probed (the unset env vars and the in-worktree
demo settle B1); the interpreter is the sanctioned `/opt/llm/saguaro/.venv/bin/python`; the serve suite's TMPDIR
pointed inside the worktree. Relative paths only; no cd, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
no questions asked. Logs under `scratch/review28-round3/` (`build-incremental.log`, `ctest-*.log` x11,
`serve-suite.log`, `test_update.log`, `hip_syntax_check_demo.log`, `code.diff`). REVIEW-RESULT.md the only file
written and committed (named path, never `git add -A`); no code edited; no Co-Authored-By / Claude-Session /
Assisted-by lines.