# REVIEW-RESULT.md - snapshot-copy-p2p round-5 review at 263122779

## Verdict: FIX-FIRST

One ground, unchanged from the four prior reviews (75300eee4, 3e74178ea, b939eb49b, 5d39ee2b2): the plan-named
HIP syntax check (the Verify line, PLAN-snapshot-copy-p2p.md:20) is not run - the coder deferred it as unrunnable
on this host. The brief's binding rule: a required item missing or deferred by the coder is FIX-FIRST, whatever
the reason given. Everything else in the diff is sound: no high or medium finding, no new nit.

Scope read: `git diff 8f4c781c2e3af615ab8f5013d5c703c2071178fb..HEAD` (the code commit d8e3814c3, the whitespace/
prose folds d5c2b2853/e639a10ab/74b85ffc7, the FIX-REPORT disposition passes, and the prior REVIEW-RESULT.md
commits), against PLAN-snapshot-copy-p2p.md (UPDATE 1 + RULE D-054) and REPORT-snapshot-copy-p2p.md. The code at
this tip is byte-identical to the round-4 review's verified tip 8e3bfd8b7 (`git diff 8e3bfd8b7..HEAD` over
engines/, serve/, tools/, CHANGELOG.md, VERSION: empty; the delta since is FIX-REPORT.md alone) - but every
load-bearing claim below was re-verified first-hand at this tip, not carried on trust.

## B1 (FIX-FIRST, the sole ground) - the plan-named HIP syntax check (PLAN:20) is not run

The fix pass's disposition (FIX-REPORT.md B1, round 5) is re-verified first-hand and endorsed as the honest
handling: the check is genuinely unrunnable on this host, and it is not one of the GPU tests either (it runs no
binary and no device - `-fsyntax-only`), so it is neither coder-fixable here nor manager-runnable as a "GPU test".

- The tool's first gate is ROCm's clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94, the
  `FileNotFoundError` gate at :96-97); `--rocm` defaults to `SAGUARO_HIP_SYNTAX_ROCM` / `ROCM_PATH` / `/opt/rocm`
  (:118) - `printenv` checked at this tip: neither env var is set. `/opt/rocm` itself was never probed (outside
  the worktree).
- No ROCm tree is in-tree (`git ls-files '*clang*'` -> only the test tools/test_setup_clangcl.py), and the
  second prerequisite `third_party/llama.cpp` is absent (third_party/ holds beellama.cpp, exllamav3, ggml,
  wheels; it is gitignored at .gitignore:34 and setup.py-fetched at LLAMA_CPP_COMMIT 3cf03257f2, setup.py:30-31).
- In-worktree demo re-run at this tip, nothing outside the worktree touched (`--rocm` and `TMPDIR` both inside
  scratch/review28-round5, the sanctioned venv interpreter, the three changed engines/qfn files passed explicitly
  - the tool's default scope is the top-level src/*.cu): fails at the tool's own first gate -
  `FileNotFoundError: ...rocm-absent/llvm/bin/clang++ not found` (hip_syntax_check.py:97, rc=1), log
  scratch/review28-round5/hip_syntax_check_demo.log. The gate is above the tool's tempdir use (:100), so the
  tempdir was never reached.
- The manager-owed command (recorded in FIX-REPORT.md, unchanged, citations re-read first-hand at this tip:
  engines/qfn/CMakeLists.txt:102/:161/:334, engines/qfn/cmake/hip_backend.cmake:58 and the compat gate :99-102)
  or the engines/qfn HIP build on a ROCm host resolves it. A further coder round cannot run the check on this
  host; the p4-unit-13 precedent returned FIX-FIRST on this same ground round after round with each FIX-REPORT
  the accepted disposition.
- Risk evidence (why this is safe to hold at FIX-FIRST rather than a correctness worry): the diff's only new CUDA
  name is `cudaGetLastError` (zero occurrences at the base 8f4c781c2, three at HEAD - conversation_copy.hpp:140
  /:146 and the test's skip path), already mapped for the qfn HIP build (include/maya/hip_compat/
  strata_hip.h:83); `atexit` (vram_live.hpp:72) and `snprintf` (conversation_snapshot.cpp:253) are std with the
  headers included (<cstdlib> vram_live.hpp:13, <cstdio> conversation_snapshot.cpp:20); the CUDA sm_75 build
  compiles all three changed sources (below).

## Findings by severity

High: none. Medium: none. Low/nits: none new (round-1's N1/N2 - d5c2b2853/e639a10ab - and round-3's N1 -
74b85ffc7 - re-verified fixed: both test files end with a newline; the FIX-REPORT's hip_backend.cmake citation
matches the file line for line).

### The three fixes, verified first-hand at this tip

1. **`engines/qfn/src/core/conversation_copy.hpp:126-148`, `copy_nonblocking()` - report and clear.** On every
   failure return (stream creation, enqueue, or sync) `(void) cudaGetLastError()` consumes the slot before
   returning the error; the caller still reports it. The success paths are behaviour-identical to the base (the
   old `if (e != cudaSuccess || queued) return e;` is restructured, not re-sequenced: on success the same
   memcpy_async_split -> optional early return for queued -> cudaStreamSynchronize -> progress_beat order runs).
   All three callers report the returned error and never re-read the slot: `transfer()`
   (conversation_snapshot.cpp:250-256), `copy()` (conversation_state.cpp:63-70), `conversation_kv_copy()`
   (conversation_snapshot.cpp:467-470). Sticky errors are not cleared by `cudaGetLastError` and still end the
   request at the next sync - existing behaviour kept. The exit chain the fix severs was re-read end to end:
   `vram_reclaim` ignores `persist_slot`'s return (generate.cpp:25179) -> `session_zero` per stage
   (:25194-25201) -> `kv_stream_reset`'s `check()` (engines/qfn/src/kernels/cuda/kv_stream.cu:16-22) reads
   `cudaGetLastError()` and `std::exit(1)` - with the slot consumed at the copy, `check()` sees `cudaSuccess`.
2. **`engines/qfn/include/strata/program/vram_live.hpp:65-82`, `beat()` - `std::atexit(&stop)` before the thread
   starts.** The LIFO argument holds: atexit handlers and static destructors share one stack, and the field's
   `static strata::program::VramLive vram_live` (generate.cpp:16479) is constructed before the beat starts
   (:16480), so `stop()` runs before its destructor on every exit path - including `check()`'s `exit(1)`, which
   bypassed the explicit teardown `stop()` (generate.cpp:30454, unchanged). `stop()` is idempotent and bounded
   (waits up to 3 s for an in-flight fn, :86-89); it acquires no lock (atomics only - no nested-acquire surface);
   `beat()` registering `atexit` per call is harmless (two call sites, generate.cpp:16344/:16480; `stop` runs
   twice at exit, idempotent). This removes the field's `free(): invalid pointer` / SIGABRT: the beat's fn can no
   longer assign into the destroyed `last_` vector (vram_live.hpp:45/:57) once teardown starts.
3. **`engines/qfn/src/core/conversation_snapshot.cpp:250-256`, `transfer()` - the failure line names the copy:**
   `conversation snapshot copy: <error> (dst=%p src=%p n=%zu)`. The old message shape is pinned nowhere (grepped
   serve/, tools/, engines/qfn - no test or doc matches "conversation snapshot copy" outside this file). The
   buffer is a 160-byte stack array, `snprintf`-bounded.

### Step 1's diagnosis (the report's suspect) stands as far as static analysis allows

The error string is built at exactly one place (transfer(), :252); the save path
`persist_slot` (generate.cpp:20445) -> `conversation_snapshot_save` -> per-layer `conversation_kv_save` -> five
parts -> `transfer_jobs` -> `transfer()` -> `copy_nonblocking` -> `memcpy_async_split` -> `cudaMemcpyAsync(...,
cudaMemcpyDefault, private stream)` re-read. The suspect - part 4, `idx_pooled`, the only save copy whose source
is device memory under elastic-slot management - is sourced from the slot's VMM spool range
(`st.idx_pooled = spool->range.base() + spool->arr[rows_idx].off`, engines/qfn/src/core/layer.cpp:3452, re-read);
parts 0-3 read the elastic host pool's 2 MiB-registered pieces. The exclusions (P2P peer VRAM - the reporter's
bisect fails with the handoff unset; cross-card src/dst - each stage's save runs under that stage's card, streams
and handle pool keyed by device, conversation_copy.hpp:83-104; device-mapped host alias - pieces mode,
`cudaMemcpyDefault` resolves both ends) hold on re-read. The report's sharpening that the bisect's "passes" mean
"no save ran" (ELASTIC_SLOTS=0: no elastic candidate; --conversation-cache-mib 0: persist_slot returns at once,
generate.cpp:20449) is correct and important for interpreting the manager's runs. The deliberate refusal to add a
speculative retry is right under D-054: a retry could escalate a clean non-sticky failure into a sticky fault;
the skip-and-log path is the safe avoidance, and the enriched line is what confirms the part on the GPU run.

### Tests

- **`engines/qfn/src/program/vram_live_exit_test.cpp`** (new, CPU, registered with TIMEOUT 60 at
  engines/qfn/CMakeLists.txt:2020-2026): read in full; it pins fix 2 directly - a forked child starts a beat whose
  fn ticks, pauses 300 ms in flight, ticks again (the field's crash site: `tick()`'s `last_ = fp` assignment on a
  different size), prints `FN-COMPLETED`, then takes the `std::exit(1)` path; the parent requires exit code 1 AND
  the marker. It discriminates by construction: without the atexit the child's teardown runs (and the fn is cut
  off mid-sleep or ticks against the destroyed vector) before the marker lands. **Passes here** (100% tests
  passed, log scratch/review28-round5/ctest-vram_live_exit_test.log). The coder's both-directions verification
  (line removed -> FAIL, restored -> pass) is recorded in the report.
- **`engines/qfn/src/core/conversation_copy_fail_quiet_test.cpp`** (new, GPU lane, SKIP_RETURN_CODE 77, CMakeLists
  :1852-1859): read in full; with a device it pins that a failed `copy_nonblocking` reports the error AND leaves
  the slot clean; without a device it skips (77) because the device-less CUDA 13.1 runtime latches
  `cudaErrorNoDevice` (code 100), which `cudaGetLastError` cannot clear - the contract is only observable where
  errors are clearable, so the skip is by design, not a weakened test. **Skips here as designed** (log
  scratch/review28-round5/ctest-conversation_copy_fail_quiet_test.log); the contract path is GPU-owed.
- Both tests are purely additive: no existing test changed from "answered" to "refused/fails", no assertion
  weakened anywhere in the range (the diff touches no existing test file).

### Feature OFF / unchanged behaviour

The copy's success paths are byte-identical in behaviour (fix 1 restructures only the failure branches); with the
feature-relevant paths off (no failed copy) nothing changes - `cudaGetLastError()` is only called where the base
already returned an error. The atexit registration changes behaviour only at process exit, and only by running an
already-existing, idempotent `stop()` earlier on paths that bypassed the explicit teardown. No new locks (fix 2
adds no lock; `stop()` uses the existing atomics), no new threads, no new stdout surface (the only new output is
the failure line's suffix, on the already-failing path).

### Verification re-run at this tip (CPU only, one module at a time, GPUs hidden)

- **CUDA sm_75 build** (PLAN:20): the existing scratch/build-qfn cache matches the plan's flags exactly
  (Release, 75, /usr/local/cuda-13.1/bin/nvcc, SAGUARO_ENABLE_CUDA=ON, SAGUARO_BUILD_TESTS=ON,
  SAGUARO_BUILD_CONVERSATION_TESTS=ON - CMakeCache read); my incremental build at this tip is a complete no-op
  (rc=0, 0 Building/Linking lines, log scratch/review28-round5/build-incremental.log). Build only - the engine
  binary was never run.
- **CPU ctest**: my eleven diff-relevant modules run one at a time with `CUDA_VISIBLE_DEVICES=-1`: 8 pass,
  3 skip-77 as designed (conversation_copy_fail_quiet_test, conversation_snapshot_test,
  conversation_copy_streams_test) - identical to the prior rounds (logs scratch/review28-round5/ctest-*.log).
  The round-1 full-suite triage (83/296 failures, all environmental: the no-CUDA-device class, mlock RLIMIT,
  pool_cores NUMA) stands - the code is unchanged since.
- **Serve suite** (PLAN:20): re-run at this tip, NVML-stubbed (the stub libnvidia-ml.so.1 re-verified: zero nvml
  symbols via `nm -D`; serve loads it through `ctypes.CDLL`, serve/telemetry.py:351-354, so LD_LIBRARY_PATH
  shadows the real driver - no GPU touched): **Ran 2070 tests, OK (skipped=24), zero FAIL/ERROR, 677.7 s**
  (log scratch/review28-round5/serve-suite.log). The version gate explicitly: `serve.test_update` - Ran 31, OK
  (log scratch/review28-round5/test_update.log); `test_version_file_is_the_changelog_s_release` passes with
  CHANGELOG's top heading `### Saguaro 1.3.12 (unreleased)` (CHANGELOG.md:22-37) vs VERSION `1.3.12-dev`, the
  ad8b6a851 pattern - the release owner's commit owns the final number and date.
- **HIP syntax check** (PLAN:20): MISSING - the sole FIX-FIRST ground, above.

### Plan conformance (binding list)

- Item 1 (name the faulting copy with file:line): **done** (d8e3814c3 + the report's Step 1) - transfer()
  conversation_snapshot.cpp:252 named, the suspect part 4 `idx_pooled` src layer.cpp:3452 named with the evidence
  chain and the exclusions; the plan itself scoped the GPU confirmation to the manager's repro, and the enriched
  line is the instrument for it. The root cause is deliberately not speculatively fixed - correct under D-054.
- Item 2 (a failed save must leave the conversation unsaved and the engine running): **done** (d8e3814c3) -
  fixes 1 and 2, both pinned by tests.
- Item 3 (smallest fix; CPU tests; the manager repro): **done** (d8e3814c3) - the two new tests, the repro
  section of the report (config, sequence, expected before/after lines, the UPDATE 1 variant).
- UPDATE 1 (cache-save analysis; the free()-crash fix; the repro variant; the note-only P2P_HANDOFF=2 item):
  **done** - the save-into-cache analysis (report Step 1), the VramLive crash fix + pin (fix 2 +
  vram_live_exit_test), the repro variant (P2P_HANDOFF unset), the P2P_HANDOFF=2 fit note recorded in the report
  only, per the plan.
- RULE D-054: **conforms** - the failed save is skipped and logged, the conversation re-read from 0 (the slower
  logged avoidance), the give proceeds (generate.cpp:25179), no request-level error introduced, a sticky device
  fault still ends the request at its next sync.
- Verify lines (PLAN:20-22): CPU ctest **done**; serve suite **done** (re-run at this tip); CUDA sm_75 build
  **done** (no-op at this tip, engine built never run); HIP syntax check **MISSING - the sole FIX-FIRST ground**;
  CHANGELOG line under 1.3.12 crediting issue #28 **done** (CHANGELOG.md:22-37); REPORT **present** (tracked);
  named paths, plain messages, no attribution (trailers grepped over the range: none), not pushed (no upstream
  tracking on this branch).

No required item is missing or deferred other than the HIP check; nothing else would move this verdict off
FIX-FIRST on the brief's rule.

### House checks

- Generated files: 0-line across the range - serve/, tools/saguaro/, engines/qfn/serve/, wire/, tuning/ all
  untouched (`git diff --stat` over those paths: empty); serve/qfn_engine.py unchanged, so the source+generator
  rule is not engaged.
- No secrets, no out-of-repo paths in the diff's code (scanned the diff for absolute paths, URLs, key-like
  strings: the only hits are commit-message prose and the CHANGELOG's existing credits link).
- Locks/threads/stdout: no new lock, no new thread, no interleaving surface (above).
- The stray untracked root copy of issue-28-comment-0419.md: byte-identical to the ref/ copy (`cmp`), the only
  untracked file, left as found (observation for the manager, as in the prior rounds).
- The sibling `maya::program::VramLive` (include/maya/program/vram_live.hpp, no stop/atexit) is out of this
  plan's scope - flagged for the manager as before, not a finding here.
- The report's disclosed queued-path follow-up (copy_stream_done/narrow_sync/order_after_queued return sync
  errors without consuming the slot - not the field path) is honest and correctly scoped; agreed as a follow-up,
  not a finding.

### GPU / ROCm-owed list for the manager (never run here)

1. The HIP syntax check on a ROCm host - the manager-owed command in FIX-REPORT.md - and/or the engines/qfn HIP
   build (`-DSAGUARO_ENABLE_HIP=ON`); optionally tools/test_hip_compat.py (CPU-only).
2. The mangonel repro (2 x T4, 28/12-like --layer-split, the issue's settings) with the enriched dst/src/n line,
   plus UPDATE 1's variant with SAGUARO_P2P_HANDOFF unset - the enriched line names the failing part.
3. conversation_copy_fail_quiet_test (the contract path - should pass, not skip), conversation_snapshot_test and
   conversation_copy_streams_test (GPU lane) with a device.
4. The full CPU ctest GPU-parity classes (~81 tests) on a device host, to close the round-1 environmental triage.

Rules checked: D-054 (conforms: skip-and-log - the failed save is logged and the give proceeds
generate.cpp:25179, no request-level error, sticky faults still end the request; plans/arch-next/SPEC-saguaro.md
and tools/review_lint.py are absent from this worktree - ls-checked, so no other rule ids exist to check).

My run: CPU only, one module at a time, no GPU/engine/CUDA/HIP binary/nvidia-smi; no path outside the worktree
read, listed or written (/opt/rocm never probed; the sanctioned venv python is the one interpreter used);
REVIEW-RESULT.md the only file written and committed (named path, never git add -A); no code edited; relative
paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; scratch/review28-round5/
for this review's outputs; no Co-Authored-By / Claude-Session / Assisted-by lines.