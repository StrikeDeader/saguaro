# REPORT-cuda-batch-penalties: CUDA/HIP batch slots count their own penalties (branch saguaro/q1-cuda-batch-penalties, base int-1312d 1e0d5109e)

CUDA's `Verifier::sample_rows` forced `penalty_last_n = 0` for every batch row (the old verify.cpp:4965), and serve
sends every request to a batch slot - so on NVIDIA and AMD cards, in production, the repetition/presence/frequency
penalties did nothing and the loop guard's penalty escalation was a no-op (ref/mac-note-1642.md's "DESIGN CHOICE",
the reviews' O4). The Mac fix (ref/REPORT-mac-sampling.md) gave Metal's batch slots their own window; this branch
gives CUDA and HIP the same window, the same cap (4096) and the same semantics as the solo `sample_tokens`.

Commits (base `1e0d5109e`, no tag, no push):

* `8a68fbcdf` - step 1 (+ step 2, delivered by the same change): the per-slot penalty window on CUDA and HIP.
* `85d60a4af` - step 3: the tests (the host_sampler_test fixture + the source pin).
* `71ce0a0bd` - the CHANGELOG line under 1.3.12.

## What changed

**engines/qfn/src/core/verify.cpp** - `Verifier::sample_rows` (:4966-5007) rewritten, mirroring
`metal_sample_rows` (:5047):

* each row reads its slot's sampling (`slot_sp_`) and history (`slot_hist_`, set by `set_slot_history` before the
  window launched); `h = min(penalty_last_n, 4096)` (`kPenaltyWindowCap`, generate.cpp:12212's - the solo window's
  cap);
* a row with a window builds it the Mac fix's way: `penalty_rows` over the slot's tokens then the slot's rows of
  this window up to t (:4980-4986, penalty_rows' rule - row t is exactly the history plain decode counts when it
  picks the token after window[t]), the last row copied into a scratch vector;
* the row is uploaded to a lazily allocated 16 KiB device buffer (`b_hist_d_`, :4987-4996, freed in `~Verifier`
  :789) and handed to `sample_tokens` as its history with `sp.penalty_last_n = h` (:4997, :5001-5002) - the same call the
  solo path makes (generate.cpp:29358-29363 does penalty_rows -> host buffer -> H2D for the solo window), so a
  greedy+penalty row takes `sampler_greedy_kernel`'s penalised argmax (sampler.cu:119-163, the tail window) and a
  sampled row the split/one-block sampler with the window;
* a greedy request WITHOUT penalties keeps the graph's pick and runs nothing extra (:4978 - the `continue` as
  before, so greedy T=0 no-penalty traffic is byte-identical and pays nothing); a sampled request without a window
  keeps `penalty_last_n = 0` and the nullptr history it had (:4998-5000);
* allocation or copy failure returns false with the engine's err (:4989-4990, :4994-4995 -> batch_poll :5638 `batch_ended();
  return -1` - the request ends, the engine goes on; D-054: a sampling failure never crashes the engine);
* the `metal_sample_rows` comment (:5042-5046) no longer claims CUDA takes no penalties.

**engines/qfn/include/strata/core/verify.hpp** - `set_slot_history` (:331-340) and `slot_hist_` (:659) move out of
`#if defined(SAGUARO_GPU_METAL)` - every backend now hands the slot's tokens over; the doc names both consumers and
the lifetime (Metal reads it inside `batch_launch_rows`; CUDA/HIP reads it in `sample_rows` once the window's last
stage is served - the ids change only once the window's verdict is processed). `set_slot_sampling`'s doc (:323-326)
no longer says penalties are not applied in CUDA batch windows. New member `b_hist_d_` (:660).

**engines/qfn/src/program/generate.cpp** - the batch launch's `set_slot_history` hook (:20281-20288) loses its
`#if defined(SAGUARO_GPU_METAL)` guard: every stage of every backend now receives each row's slot tokens before
`batch_launch_rows` (:20289), as Metal already did.

**Step 2 - the loop guard's escalation reaches the batch slot's sampler** with no code of its own: the guard
(serve/loop_guard.py, `LOOP_PENALTY` 1.15 over `PENALTY_MIN_N` 128) acts on the server - it resumes the request
with the raised sampling (serve/server.py `_sliced`, `guard.sampling`), and a resumed request is a normal engine
request: its `penalty_last_n` / `penalty_repeat` / `penalty_freq` / `penalty_present` keys parse (generate.cpp
:26005-26008), build `req_sp` (:28357-28360) and admission hands it to the slot (`set_slot_sampling`, :29945 -
every admission path does: :23051, :23241, :23941, :29945). The values were always in `slot_sp_`; only
`sample_rows`' zeroing dropped them. The pin `test_the_loop_guards_values_reach_the_slots_sampler` holds that path.

**engines/qfn/tests/core/host_sampler_test.cpp** - the batch slot window fixture (:217-303): for random slots
(tokens with repeats, ids outside the vocabulary, drafts in the window), each row t's window - `penalty_rows` over
the slot's tokens + the rows up to t, capped - must equal the plain definition (last h of the concatenated tokens,
-1 padded), and the pick built on it must equal both the kernels' mirror's pick on the same window and the solo
decode's pick at the same position (the same tokens as one history, the same draw), greedy and sampled alike, plain
and `SAGUARO_SPEC_GUMBEL=1`; three iterations go past the cap (5000 asked, 4096 counted); and the loop guard's
shape - greedy, a short repetition penalty over the last 128 - moves the pick off the repeated argmax only with the
window. The existing tallies are untouched; the fixture adds 811 row windows.

**serve/test_batch_slot_penalties.py** (new, 4 tests) - the house source-pin pattern (test_paul_kv_giveway.py):
the batch path no longer passes `penalty_last_n = 0` (sample_rows builds the window and passes it as the history;
the old `n_vocab_, nullptr, 0, sp,` call is refused; a greedy row without penalties keeps the graph's pick; the
window buffer is freed with the verifier); the launch hands the slot's tokens over on every backend (the hook out
of the Metal guard, the old "CUDA's batch rows take no penalties" claim refused); `set_slot_history` is out of the
Metal guard and no doc claims the gap; the loop guard's values reach the slot's sampler end to end (request keys ->
`req_sp` -> `set_slot_sampling`).

**CHANGELOG.md** - the plan's line under 1.3.12 (:27-31): repetition, presence and frequency penalties now apply to
every request on NVIDIA and AMD cards (batch slots ignored them before), and the loop guard's escalation takes
effect; a greedy request without penalties is unchanged.

## Tests run (CPU only, one at a time, logs under scratch/cuda-batch-penalties/)

No GPU was touched: no CUDA/HIP test binary run, no engine, no nvidia-smi; the serve suite ran NVML-stubbed
(`scratch/cuda-batch-penalties/libnvidia-ml.so.1` - an ELF, 0 nvml symbols, the reader children take the no-driver
path); `TMPDIR` under scratch for every run; the build compiled only (the `saguaro-qfn` binary was never run).

* **host_sampler_test (the plan's CPU test, named)** - built standalone (`g++ -std=c++20 -O2`, the project's
  standard; 0 cuda libs in `ldd`): pass plain, rc 0 - "3000 rows, 9000 lists, 5691 sampled picks (3854 not the raw
  argmax), 3309 greedy picks: all match the mirror" + "811 batch slot row windows, each agreeing with the plain
  definition, the mirror and the solo decode" (hostsampler-plain.log) - and with `SAGUARO_SPEC_GUMBEL=1`, rc 0,
  3855 + 811 (hostsampler-gumbel.log). The existing tallies are identical to every prior run; the fixture's 811
  windows are new.
* **serve.test_batch_slot_penalties (the pin)** - 4/4 OK standalone (0.012 s).
* **CPU ctest (the plan's "CPU ctest")** - the engines/qfn 149-entry CPU subset, reconstructed the same way the
  prior runs split it (all 263 ctest entries classified by `ldd`: 149 link no libcudart/libcuda, 114 do - the exact
  149/114 split on record): **98% passed, 3 failed of 149, rc 8** (ctest_cpu.log, ctest_cpu.rc) - the three
  documented environment failures only, identical to every prior run: `platform_memory_test` (mlock ulimit 8192
  KiB), `pool_tasks_test` (NUMA timeout), `pool_cores_test` (the NUMA topology assertion), plus the 5 skips by
  design (iq_parity_fixtures, expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2).
* **serve suite (the plan's "serve suite")** - NVML-stubbed, `python -m unittest discover -s serve -t .`:
  **Ran 2074 tests in 677.6 s, OK (skipped=24), rc 0, zero FAIL:/ERROR: lines** (serve-tests.log,
  serve-tests.rc) - the prior 2070 plus this branch's 4 new pins, all green; the 24 skips are the suite's own.
* **CUDA sm_75 build of saguaro-qfn (the plan's item, build only)** - `cmake -S engines/qfn -B
  scratch/cuda-batch-penalties/build-cuda -DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DSAGUARO_BUILD_TESTS=ON`
  (the plan's exact configure; nvcc 13.1.115, host g++ 14.2.0, "Strata: CUDA enabled, arch 75" - configure.log),
  then `make -j16`: **rc 0, 100% built, zero errors, 24 warnings** - the two in the touched files are both
  pre-existing and identical at the base (`verify.cpp:4172` unused 'f' in `raise_flag`, `generate.cpp:19162`
  -Waddress); none new (build-all.log). `saguaro-qfn` 116,941,944 bytes, carries both new failure strings
  (`strings`), never run.
* **HIP syntax check (the plan's item)** - NOT runnable on this host, as every prior record found: the tool drives
  ROCm's clang (`<rocm>/llvm/bin/clang++`, tools/hip_syntax_check.py:94-97), no ROCm tree is in the worktree, and
  the in-worktree demo (`--rocm scratch/cuda-batch-penalties/rocm-absent`, `TMPDIR` under scratch) fails at the
  tool's own first gate, hip_syntax_check.py:97 (hip_syntax_check_demo.log) - nothing outside the worktree was
  touched. The runnable HIP gate stands in its place and is green: **tools/check_hip_compat.py rc 0** - every CUDA
  name the HIP build compiles has a mapping (check_hip_compat.log); this change adds no CUDA name the file did not
  already use (cudaMalloc/cudaFree/cudaMemcpyAsync/cudaMemcpyHostToDevice/cudaSuccess, all in verify.cpp today).
  The exact command for the ROCm box is in the manager list below.
* **house lints** - tools/check_non_linux.py rc 0 (640 entry points declared, 562 called, all defined in CUDA +
  HIP + Metal - identical to the prior run; check_non_linux.log); tools/gen_env_switch_table.py --check rc 0
  (env-check.log).

## GPU / Metal work left to the manager (none run here, by the no-GPU rule)

1. **The plan's two GPU checks** (item 3's second half): greedy byte-identical vs v1.3.11 on mangonel (one load,
   the same prompts), and a looping-prompt A/B with repetition_penalty 1.5 showing the output changes - the
   change's live proof on a card. Greedy no-penalty traffic runs the old code path (the `continue` at :4978), so
   the byte-identity is expected by construction; the penalised A/B is the new behaviour.
2. **The parity tests bearing on the sampler** (from the 114 libcudart/libcuda-linking ctest entries, listed in
   scratch/cuda-batch-penalties/gpu_tests.txt): `sampler_parity` (+ `sampler_parity_one_block`,
   `sampler_parity_old`), `verify_parity`, `verify_batch_parity`, `spec_verify_parity`, `batch_rows_parity`,
   `decode_cluster_parity`. The kernels themselves are unchanged - `sample_tokens` is called as the solo path calls
   it - but `verify_batch_parity` / `batch_rows_parity` cover the batch row path this change touches.
3. **The HIP syntax check on a ROCm box**: `python tools/hip_syntax_check.py --ggml third_party/llama.cpp` (the
   tree's default arch gfx1201; the tool needs ROCm's clang and the llama.cpp checkout, both absent here).
4. **The Metal build + the Mac live-checks**: `verify.hpp`'s member moved out of the Metal guard (Metal's behaviour
   is unchanged - it consumed `slot_hist_` exactly as before, and the generate.cpp hook ran for Metal too - but the
   Metal build has not been compiled since, and no Mac exists on this line).
5. A serve-suite run WITHOUT the NVML stub, if the manager wants one (every run on this line is stubbed so no
   reader child touched a card).

## Open questions / observations

1. **The `slot_hist_` lifetime on CUDA** (verify.hpp:331-335): `sample_rows` reads the ids pointer when the window
   is served, not when it launched. The contract - the slot's ids change only once its window's verdict is
   processed - holds on the paths traced here: ids are appended in the verdict paths (generate.cpp:19452
   `fl_verdict`, :19625 the keep loop - both after `batch_poll`), assigned in the admission paths (slot inactive;
   :21740, :22114, :23226), cleared in `slot_end`/read-drop paths (no window in flight - the grow paths run at
   group planning, before the launch, :20229-20230), and the engine already relies on the same invariant for the
   slot's sessions (the window reads and writes them while in flight). If the manager wants it belt-and-braces,
   `set_slot_history` could copy the tail (<= 4096 ids, one 16 KiB memcpy per slot per window) instead of storing
   the pointer; the pointer form mirrors the reviewed Metal fix, so this branch kept it.
2. **Speed** (unmeasured - no card here): a penalised batch row now costs one `penalty_rows` build (<= 8 x 4096
   int32) + one <= 16 KiB H2D copy + the sampler's window read per window row; a greedy no-penalty row costs
   nothing new. The Mac fix measured ~115 us/row for the host sampler (~240 us with a 256-token window); the
   manager's GPU run can put a number on the CUDA path (the plan's mangonel A/B would show it).
3. **nit 2 stands for both paths**: the per-row `all` scratch vector (the Mac fix's shape, mirrored here at
   verify.cpp:4984) - the prior review's nit (changing `penalty_rows` to compute one row), not a one-liner, Metal
   and CUDA alike now; the manager's call, unchanged.
4. **logit_bias** is still refused in batch slots on every backend (unchanged): `slot_sp_` carries no bias
   (the request parser does not parse one; `set_logit_bias` is the solo path's), so the batch rows take none.
5. The plan's step 2 needed no code of its own - the escalation values were always in `slot_sp_`; the zeroing was
   the only drop. It is pinned by `test_the_loop_guards_values_reach_the_slots_sampler` and will show in the
   manager's looping-prompt A/B (the guard's 1.15/128 is the plan's repetition_penalty 1.5 check's mechanism).

## Run discipline

CPU only - no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi (the cards serve other work); the plan's
named modules one at a time; worktree only, relative paths only, scratch for every temp file and log
(scratch/cuda-batch-penalties/); named-path commits, never `git add -A`; no `cd`, no `git stash`, no `pkill -f` /
`pgrep -f`; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no tag, no
push. `serve/qfn_engine.py` untouched (the change is in engines/qfn; the extract tool has no referent in this
tree); no test changed from answered to refused, no assertion weakened (the host_sampler_test fixture is purely
additive - the existing lines and tallies are untouched).