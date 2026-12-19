# REVIEW-RESULT.md - snapshot-copy-p2p (issue #28), round-4 review of git diff 8f4c781c2e3af615ab8f5013d5c703c2071178fb..HEAD

FIX-FIRST - one ground, unchanged from the three prior reviews (75300eee4, 3e74178ea, b939eb49b): the plan-named HIP
syntax check (the Verify line, PLAN-snapshot-copy-p2p.md:20) is not run. The coder's disposition (FIX-REPORT.md B1,
rounds b41406b91 / 13c21cfb1 / 8e3bfd8b7) is that the check is unrunnable on this host and is left manager-owed with
its exact command; I re-verified that disposition first-hand at this tip (below) and endorse it as the honest
handling - but the brief's binding rule is what it is: a required item missing or "deferred" by the coder is
FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given. The p4-unit-13 precedent (5cdb514a3, 3eda7e441,
df67c8a23, 5a933fd36, as FIX-REPORT.md records) returned FIX-FIRST on this same ground round after round with each
FIX-REPORT the accepted disposition; a further coder round cannot run the check on a host without ROCm, so the ground
goes to the manager with the command recorded under B1 - it is not new work for the coder. Everything else is clean:
no high or medium finding, no new nit (round-3's N1 - the FIX-REPORT's `hip_backend.cmake:101` citation - is fixed
by 74b85ffc7 and re-verified below); the three fixes, the tests and the plan's other Verify lines all re-verified
first-hand at this tip (under "The fixes", "Tests", "My runs").

Scope: the commits d8e3814c3 (the fixes) + d5c2b2853 (nit N1, EOF newlines) + e639a10ab (nit N2, report figures) +
the review/fix-report documentation commits (75300eee4, b41406b91, 3e74178ea, 13c21cfb1, b939eb49b, 74b85ffc7,
8e3bfd8b7) against PLAN-snapshot-copy-p2p.md (items 1-3, UPDATE 1, RULE D-054, the Verify line),
REPORT-snapshot-copy-p2p.md and FIX-REPORT.md. The code is byte-identical to the round-3 review's tip: the only
commit since b939eb49b is 74b85ffc7 + 8e3bfd8b7, both FIX-REPORT.md alone (`git diff b939eb49b..HEAD --stat` is
FIX-REPORT.md only). I still re-ran the CPU verification first-hand at this tip rather than rest on the prior runs.

## Findings

### B1 (FIX-FIRST) - the plan-named HIP syntax check is not run; unrunnable on this host, manager-owed

The plan's Verify line (PLAN-snapshot-copy-p2p.md:20) names four checks: CPU ctest, serve suite, CUDA sm_75 build,
HIP syntax check. The first three are done (under "Plan conformance"). The fourth is not run by the coder in any
round, and cannot be run by the coder or by me on this host. Re-verified first-hand at this tip (8e3bfd8b7), every
step inside the worktree:

- The tool's first gate is ROCm's clang: `tools/hip_syntax_check.py:96-97` - `clang = rocm / "llvm" / "bin" /
  "clang++"`, `raise FileNotFoundError` when absent. `--rocm` defaults to the unset `SAGUARO_HIP_SYNTAX_ROCM` /
  `ROCM_PATH` or `/opt/rocm` (`tools/hip_syntax_check.py:118`); `printenv` shows neither variable set, and
  `/opt/rocm` was never probed - it is outside the worktree, off-limits to this review.
- No ROCm tree is in-tree: `git ls-files` matching clang yields only `tools/test_setup_clangcl.py`.
- The tool's second prerequisite, the llama.cpp checkout at `third_party/llama.cpp` (`tools/hip_syntax_check.py:98`),
  is absent here (`ls`: no such directory) - it is setup.py-fetched, not in the repository.
- In-worktree demo re-run at this tip (TMPDIR and --rocm inside `scratch/review28-round4/`, the sanctioned venv
  python, the three changed engines/qfn files passed explicitly): fails at the tool's own first gate -
  `FileNotFoundError: scratch/review28-round4/rocm-absent/llvm/bin/clang++ not found`, `tools/hip_syntax_check.py:97`,
  rc=1; the log is `scratch/review28-round4/hip_syntax_check_demo.log`. The tool's tempdir (`:100`) is never reached.
- The check is not a GPU test either (`-fsyntax-only`, no binary produced, no device touched), so it is not among
  the GPU-owed tests below - it is simply unrunnable on a host without ROCm.

Risk evidence for the manager (why the omission is low-risk while still blocking): the diff's only new CUDA name is
`cudaGetLastError` - zero occurrences in `conversation_copy.hpp` at the base 8f4c781c2, three at HEAD (the two
calls at `engines/qfn/src/core/conversation_copy.hpp:140` and `:146`, plus the comment at `:137`) - and it is
already mapped for the qfn HIP build: `#define cudaGetLastError hipGetLastError`,
`engines/qfn/include/strata/platform/hip_compat/strata_hip.h:83`. `std::atexit` / `std::snprintf` are standard with
the headers included (`engines/qfn/include/strata/program/vram_live.hpp:13` `<cstdlib>`,
`engines/qfn/src/core/conversation_snapshot.cpp:19` `<cstdio>`). The CUDA sm_75 build compiles all three changed
sources (the plan's own build line; my incremental build at this tip is a complete no-op, rc=0 - under "My runs").

Manager-owed command (unchanged from the prior rounds; run on a ROCm host, TMPDIR inside the worktree):
`/opt/llm/saguaro/.venv/bin/python tools/hip_syntax_check.py --rocm <rocm-root>
engines/qfn/include/strata/program/vram_live.hpp engines/qfn/src/core/conversation_copy.hpp
engines/qfn/src/core/conversation_snapshot.cpp` (the tool's default scope is the top-level `src/*.cu`, so the three
files are passed explicitly), and/or the engines/qfn HIP build itself: `SAGUARO_ENABLE_HIP`
(`engines/qfn/CMakeLists.txt:102`), included at `engines/qfn/CMakeLists.txt:161` ->
`engines/qfn/cmake/hip_backend.cmake`, where `find_package(hip CONFIG REQUIRED)` is at `:58` and the compat-header
gate's FATAL_ERROR at `:99-102`; `find_package(hip REQUIRED)` also at `engines/qfn/CMakeLists.txt:334`. All of these
citations re-read first-hand at this tip.

No other finding. Nothing else in the range is missing, deferred or weakened (under "Plan conformance" and "Tests").

## The fixes - re-verified first-hand at this tip

1. **Report-and-clear on copy failure** - `engines/qfn/src/core/conversation_copy.hpp:126-148`
   (`copy_nonblocking`): on any failure return (stream creation at `:132`, enqueue at `:133`, sync at `:144`) the
   thread's last-error slot is consumed - `(void) cudaGetLastError()` at `:140` and `:146` - before the error `e` is
   returned; the callers report `e` unchanged. The success paths are byte-identical to the base (the restructure at
   `:133-143` is equivalent: `queued` still returns before the sync; `progress_beat` still runs after a successful
   enqueue). Sticky errors are not cleared by `cudaGetLastError` and still end the request at the next sync. All
   three callers report the returned error and never re-read the slot: `transfer()`
   (`engines/qfn/src/core/conversation_snapshot.cpp:250-256`), `copy()`
   (`engines/qfn/src/core/conversation_state.cpp:63-70`), `conversation_kv_copy()`
   (`engines/qfn/src/core/conversation_snapshot.cpp:469-470`). House precedents 52acea3f5 (#3350) / de7ba1407 (#5636)
   verified by subject in the prior rounds; the mechanism is the same shape.
2. **The heartbeat stops before the statics on every exit path** - `engines/qfn/include/strata/program/vram_live.hpp:72`:
   `std::atexit(&stop)` before the detached thread starts. The LIFO order is correct: atexit handlers and static
   destructors share one reverse-order stack, and the field's `static strata::program::VramLive vram_live`
   (`engines/qfn/src/program/generate.cpp:16479`) is constructed before the beat call at `:16480`, so its destructor
   is registered first and runs last - `stop()` always runs before the static it protects is destroyed, including on
   `check()`'s `exit(1)` (`engines/qfn/src/kernels/cuda/kv_stream.cu:16-22`). `stop()` is idempotent and bounded
   (`vram_live.hpp:86-89`: flag + at most 3 s wait on the shared running counter), so the two `beat()` call sites
   (`generate.cpp:16344` the RAM-pressure monitor, `:16480` the VRAM lines) registering it twice is harmless, and the
   normal teardown's explicit `stop()` (`generate.cpp:30454`) is unchanged. The exit chain that ended the engine is
   re-read end to end: the failed save's stale error -> `persist_slot`'s ignored return (`generate.cpp:25179`,
   `(void) persist_slot(...)`) -> `session_slot_fit` / `session_zero` per stage (`:25194-25201`) -> `kv_stream`
   `check()`'s `cudaGetLastError()` + `exit(1)` (`kv_stream.cu:16-22`); with the consume at `conversation_copy.hpp:140`
   the stale error can no longer reach that read. The SIGABRT mechanism (the beat's `last_ = fp` assignment,
   `vram_live.hpp:45`/:57, against the destroyed static's vector) matches the frames the report quotes.
3. **The failure line names the copy** - `engines/qfn/src/core/conversation_snapshot.cpp:252-256`: the error string
   now appends ` (dst=%p src=%p n=%zu)` via `snprintf` into a 160-byte buffer (ample for two pointers and a size_t;
   `<cstdio>` included at `:19`). No test or doc pins the old message shape (re-grepped `serve/`, `tools/`,
   `engines/qfn/`: the only occurrence is the construction site itself).

Feature-OFF behaviour: the change set has no runtime switch, and every edit is on a failure or exit path - the copy's
success path is byte-identical, the error-line change fires only when a copy already fails, and the atexit handler
only acts at process exit. Nothing on a healthy path changes. Locks/threads/stdout: no new locks, no new threads;
`stop()` takes no lock (atomics only, bounded); no new stdout writes on engine paths (the enriched line goes through
the existing error-string logging).

## Tests - purely additive, nothing answered->refused, no assertion weakened

The range adds two test files and their CMake registrations; no existing test is touched
(`git diff --stat 8f4c781c2..HEAD` over the test sources shows only the two new files + `engines/qfn/CMakeLists.txt`).

- `engines/qfn/src/program/vram_live_exit_test.cpp` (new; CPU; `TIMEOUT 60` at `engines/qfn/CMakeLists.txt:2026`):
  a forked child starts a beat whose fn ticks, pauses 300 ms in flight, ticks again (the `vector<string>` assignment
  - the field's crash site), prints `FN-COMPLETED`, then takes the field's `std::exit(1)` path; the parent asserts
  the child exited 1 and `FN-COMPLETED` is in the output. It pins fix 2 directly on CPU and discriminates by
  analysis: without the `atexit` line nothing calls `stop()` on the child's exit path, the process dies before the
  fn's 300 ms sleep wakes and the marker is missing - the check at `vram_live_exit_test.cpp:73-74` fails. The coder
  verified both directions in round 1 (the line removed -> FAIL; restored -> pass); I re-ran it at this tip: pass
  (1.3 s class, under "My runs").
- `engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp` (new; GPU lane, `SKIP_RETURN_CODE 77` at
  `engines/qfn/CMakeLists.txt:1859`): with a device visible, `copy_nonblocking` on a pointer that is neither host
  nor device memory fails synchronously (the field's error class), and the test pins that the error is reported AND
  the last-error slot is left clean (`cudaGetLastError()` -> `cudaSuccess` after). With no device visible the
  device-less runtime latches `cudaErrorNoDevice` (code 100), which `cudaGetLastError()` cannot clear (the coder
  measured this on CUDA 13.1 in round 1), so the test skips (77) - the contract is only observable where errors are
  clearable. The skip is by design and disclosed; the contract path is GPU-owed (below).
- Fix 3 (the message shape) has no pinning test - none existed for the old shape either, and the report says so.

## Plan conformance (binding) - every numbered item, done (commit) or missing

- **Item 1** (read the save path; name the faulting copy with file:line) - **done** (d8e3814c3; REPORT step 1). The
  error string's single construction site is named (`conversation_snapshot.cpp:252`, now :252-256 with the
  enrichment); the suspect is named - part 4, `idx_pooled`, whose src is a pointer inside the slot's VMM spool range
  (`engines/qfn/src/core/layer.cpp:3452`), the save's one device-memory source - with the peer-VRAM, cross-card,
  host-alias, idx-tail and VMM-rejection alternatives ruled out with citations, and the bisect's weakness (both
  "passes" mean no save ran: `generate.cpp:20449` early-true; elastic-slots-off finds no candidate) explained. The
  plan itself scopes the GPU confirmation to the manager's repro (item 3), so naming the suspect with the evidence
  chain and the enriched line that will confirm it discharges the item; the root cause is deliberately not
  speculatively fixed (a retry could escalate a clean failure to a sticky fault - the opposite of D-054), which the
  report states.
- **Item 2** (why a failed save ends the engine; a failed save must leave the engine running) - **done**
  (d8e3814c3). The exit chain is named end to end (REPORT step 2; re-verified above) and fixed: the stale error is
  consumed at its source (`conversation_copy.hpp:140`), and even an exit from another path can no longer race the
  heartbeat (`vram_live.hpp:72`). `persist_slot`'s return remains ignored by design (`generate.cpp:25179`) - the
  save is a cache, the give proceeds, the engine lives.
- **Item 3** (smallest fix; CPU tests where possible; the manager repro) - **done** (d8e3814c3). Two tests added
  (above); the repro for the manager is written with before/after expected lines, including UPDATE 1's variant with
  `SAGUARO_P2P_HANDOFF` unset (REPORT:183-201). "A fake two-device copy where possible": the copy contract's
  observable end (a clearable last-error slot) needs a device - the test skips 77 without one, disclosed - and the
  CPU-observable half (the exit-race fix) is tested on CPU.
- **UPDATE 1** (bisect follow-up: the cache save on a 2-card split; the `free(): invalid pointer` / SIGABRT) -
  **done**. The cache-save investigation is step 1's analysis (the bisect isolates the elastic slot's give-save
  path, REPORT:78-83); the crash is found, fixed (`vram_live.hpp:72`) and pinned by `vram_live_exit_test`; the
  repro variant with the cache on and P2P unset is in the manager section (REPORT:189-190). The report corrects
  UPDATE 1's first hypothesis (a status vector shared with the beat) with the frames' actual mechanism - the beat
  only touches its own `VramLive` state; `tick()` has one caller (`generate.cpp:16506`) - which matches the code.
- **UPDATE 1's note-only item** (P2P_HANDOFF=2's 160 MiB buffers not in the fit) - **done** as a note only
  (REPORT:203-207), as the plan directs.
- **RULE D-054** - **conforms**: the failed save is skipped and logged (the existing "not saved" line, now naming
  the copy), the conversation re-reads from 0 next time (the slower logged path), the give proceeds, no
  request-level error is introduced, and a sticky device fault still ends the request at its next sync (the consume
  does not clear sticky errors).
- **Verify line (PLAN:20)** - CPU ctest **done**: my eleven diff-relevant modules one at a time, GPUs hidden
  (`CUDA_VISIBLE_DEVICES=-1`): 8 pass, 3 skip-77 as designed (under "My runs"); the round-1 full-suite triage
  (83/296 environmental, failure set by name) stands because the code is unchanged since. Serve suite **done**: my
  run at this tip, Ran 2070 OK skipped=24, zero FAIL/ERROR (under "My runs"). CUDA sm_75 build **done**: the plan's
  flags are in the cache (`scratch/build-qfn/CMakeCache.txt`: Release, `CMAKE_CUDA_ARCHITECTURES=75`, nvcc
  cuda-13.1, tests ON) and my incremental build at this tip is a complete no-op (rc=0, 0 Building/Linking lines) -
  the tree builds with the plan's flags; the engine binary was built, never run. HIP syntax check **MISSING /
  deferred by the coder - the sole FIX-FIRST ground** (B1).
- **CHANGELOG line under 1.3.12, crediting issue #28** - **done** (`CHANGELOG.md:22-37`: `### Saguaro 1.3.12
  (unreleased)` with the #28 entry; `VERSION` = `1.3.12-dev`; the ad8b6a851 pattern re-verified first-hand - that
  commit created `### Saguaro 1.3.11 (unreleased)` + `1.3.11-dev` the same way; the gate
  `serve/test_update.py::test_version_file_is_the_changelog_s_release` passes explicitly at this tip, under "My
  runs"; the release owner's commit owns the final number and date).
- **REPORT-snapshot-copy-p2p.md** - **done**, present and tracked.
- **Named paths, plain messages, no attribution, no push** - **done**: the fix commit d8e3814c3 names its 8 files;
  `git log --format trailers` over the range shows no Co-Authored-By / Assisted-by / Claude-Session lines; the branch
  has no upstream configured (not pushed).

No PLAN-UPDATE or RCA file is named by the plan beyond UPDATE 1 (in the plan itself) and the two ref/ issue files
(`ref/issue-28.md`, `ref/issue-28-comment-0419.md` - both present; the stray untracked root copy of the comment
file is byte-identical to the ref/ copy, left as found). Nothing else is missing or deferred, so B1 is the only
FIX-FIRST trigger.

## Observations for the manager (no action demanded of the coder)

- **O1 - the GPU/HIP-owed list** (all left to the manager per the task): the mangonel repro below with the enriched
  `dst=/src=/n=` line and the UPDATE 1 variant; `conversation_copy_fail_quiet_test` with a device (should pass,
  not skip); `conversation_snapshot_test` and `conversation_copy_streams_test` with a device (GPU lane); the HIP
  syntax check on a ROCm host + the engines/qfn HIP build (B1's command), optionally `tools/test_hip_compat.py`
  (CPU-only, not run here - it is not the plan's named check). The repro: 2 x T4, uneven 28/12 `--layer-split`,
  `SAGUARO_P2P_HANDOFF=1`, `SAGUARO_ELASTIC_SLOTS=1`, `SAGUARO_ELASTIC_SLOTS_GIVE=1`, `SAGUARO_IDLE=1`,
  `--batch 1 --max-context 153600 --kv int8 --kv-resident 32768 --conversation-cache-mib auto`, the issue's model;
  a ~3.9K chat then a fresh ~35K prompt. After the fix, expected: the "not saved" line with the named copy, no
  "kv_stream: reset" line, no exit, no SIGABRT; `src` inside the slot's VMM spool range = part 4 (the suspect),
  `src` in a host pool piece = parts 0-3 (reopens the host-piece analysis).
- **O2 - the disclosed queued-path follow-up** (REPORT:214-217): `copy_stream_done()`
  (`conversation_copy.hpp:153-160`), `narrow_sync` and `order_after_queued` return sync errors without consuming
  the slot; a queued copy's async failure could in principle leave a stale error for a later `check()`. Not the
  field path (the save syncs inside `copy_nonblocking`, which now consumes) - left alone for the minimal change,
  disclosed; worth a follow-up only if a queued-path exit is ever seen.
- **O3 - the sibling `maya::program::VramLive`** (`include/maya/program/vram_live.hpp:65`, `beat()` with no
  stop/atexit) has the same exit-race shape; out of scope for this plan (engines/qfn only), flagged as the
  prior rounds flagged it.
- **O4** - the stray untracked root copy of `issue-28-comment-0419.md` (identical to the ref/ copy) left as found.
- **O5** - the tracked task files (REVIEW-RESULT.md / REPORT-snapshot-copy-p2p.md / FIX-REPORT.md) vs
  `test_repo_tidy`: the rc-final untracking is the manager's call, as the prior rounds recorded.
- **O6 - my run conditions**: load ~20/40 at launch, no GPU work of any kind (no CUDA/HIP binary, no engine, no
  nvidia-smi; `CUDA_VISIBLE_DEVICES=-1` on every test run; the serve suite NVML-stubbed with the round-1 stub,
  re-verified zero nvml symbols), one module at a time; two read-only exceptions to disclose: none beyond the
  sanctioned venv python and the never-probed `/opt/rocm` (the demo's --rocm pointed inside the worktree); logs
  under `scratch/review28-round4/`, no leftovers (the suite's own children exited with it).

## My runs (all first-hand at this tip 8e3bfd8b7, CPU only)

- ctest, one module at a time, `CUDA_VISIBLE_DEVICES=-1` (logs `scratch/review28-round4/ctest-*.log`):
  `conversation_host_copy_test`, `conversation_split_failure_test`, `conversation_validation_test`,
  `slot_sizing_test`, `session_save_reclaim_test`, `conversation_cache_publication_test`, `device_error_test`,
  `vram_live_exit_test` - 8 pass; `conversation_snapshot_test`, `conversation_copy_streams_test`,
  `conversation_copy_fail_quiet_test` - skip (77) as designed.
- Serve suite (backgrounded, setsid/nohup, `LD_PRELOAD` = the round-1 NVML stub - 0 nvml symbols - ,
  `CUDA_VISIBLE_DEVICES=-1`, TMPDIR inside the worktree): **Ran 2070 tests, OK (skipped=24), 0 FAIL/ERROR, 868.6 s**
  (`scratch/review28-round4/serve-suite.log`).
- Version gate explicit: `serve.test_update` - Ran 31 tests, OK, the gate
  `test_version_file_is_the_changelog_s_release` ran and passed (`scratch/review28-round4/test_update.log`).
- CUDA sm_75 incremental build: `cmake --build scratch/build-qfn -j 32` - rc=0, 0 Building/Linking lines (a
  complete no-op; the cache matches the plan's flags) (`scratch/review28-round4/build-incremental.log`). Build
  only - no binary run, no GPU.
- HIP syntax check demo: fails at the tool's own first gate, `tools/hip_syntax_check.py:97`, rc=1
  (`scratch/review28-round4/hip_syntax_check_demo.log`) - under B1.

Rules checked: D-054 (conforms: the failed save is skipped and logged, the give proceeds - `generate.cpp:25179` -
no request-level error is introduced, and a sticky device fault still ends the request at its next sync;
plans/arch-next/SPEC-saguaro.md and tools/review_lint.py are absent from this worktree - ls-checked - so D-054, as
named by the plan itself, is the only rule to check against).

My run: CPU only, one module at a time, no GPU/engine/CUDA/HIP binary/nvidia-smi, nothing signalled;
REVIEW-RESULT.md the only file written and committed (named path, never git add -A); no code edited; relative paths
only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; `scratch/review28-round4/` for
this review's outputs; no Co-Authored-By / Claude-Session / Assisted-by lines.