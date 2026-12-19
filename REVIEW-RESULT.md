# REVIEW-RESULT cuda-batch-penalties - MERGE-WITH-NITS

MERGE-WITH-NITS

Read-only review of `git diff 1e0d5109eff619299972bf7340edbbdb6a646d9f..HEAD` (4 commits on saguaro/q1-cuda-batch-penalties,
base int-1312d: 8a68fbcdf the per-slot penalty window on CUDA and HIP - plan items 1+2 in one change, 85d60a4af the
tests - the host_sampler_test fixture + the source pin, 71ce0a0bd the CHANGELOG line, 4cefdedd5 the report) against
PLAN-cuda-batch-penalties.md and REPORT-cuda-batch-penalties.md. No correctness bug found: the new
`Verifier::sample_rows` (engines/qfn/src/core/verify.cpp:4966-5007) mirrors the reviewed Mac fix's `metal_sample_rows`
(:5047-5077) line for line in shape - same 4096 cap (the solo window's, generate.cpp:12212), same `penalty_rows`
call (the slot's tokens then its rows of the window up to t, last row kept), same greedy-no-penalty `continue`
(:4978) and same sampled-no-window zeroing (:4998-5002) - so greedy T=0 no-penalty traffic stays byte-identical by
construction (nothing extra runs; the graph's pick stands) and every behaviour change is confined to requests that
carry penalties, which is the plan's point. The loop guard's escalation reaches the slot sampler with no code of its
own: the values were always in `slot_sp_` (traced end to end below), the zeroing was the only drop, and it is gone.
D-054 holds: allocation/copy failure returns false with the engine's err (verify.cpp:4987-4996 -> batch_poll:5638
`batch_ended(); return -1` - the request ends, the engine goes on), and the new code never reaches
`sample_tokens`' penalty-last-n-without-history `std::exit` (src/kernels/cuda/sampler.cu:1244-1248): `pen` implies a
non-null `b_hist_d_` and h > 0. No new locks, threads or stdout; no generated file touched; no test flipped or
weakened. Nothing is missing or deferred by the coder; the plan's one unrunnable verification (the HIP syntax check -
no ROCm on this host, O1) is disclosed with evidence, a green stand-in and the manager's exact command, the treatment
every prior record on this line gave it. Two nits for the manager (N1 carried from the last review; N2 the report's
own open question), no code finding.

## N1 (nit, carried unchanged from the int-1312d reviews, the manager's call): the per-row `all` scratch vector

verify.cpp:4984 builds `all` (n_win x h int32, up to 8 x 4096 = 128 KiB) per penalised row and keeps only its last
h entries - for a slot with n_win rows in the window the work is O(n_win^2 x h) host-side per window. This is the
Mac fix's shape mirrored deliberately (metal_sample_rows:5068 does the same), and the last review adjudicated the
remedy (change `penalty_rows` to compute one row) as not a one-liner - it changes the signature's contract and the
plan said fold only one-liner nits; it now stands for both backends alike (REPORT open question 3). Unchanged: the
manager's call.

## N2 (nit, the report's open question 1, verified safe here): `slot_hist_` is not cleared on CUDA after use

Metal drops the slot history after reading it (verify.cpp:5075 `for (auto& x : slot_hist_) x = {nullptr, 0};`);
CUDA's `sample_rows` leaves the pointers in `slot_hist_` (verify.hpp:659) until the next launch's hook overwrites
them. I traced every reader and writer to confirm no stale pointer is ever read: the sole `batch_launch_rows` caller
(generate.cpp:20289) is immediately preceded by the hook setting every row's slot (generate.cpp:20285-20288, now
every backend), `sample_rows` reads only the current window's rows (:4971-4975), and the ids behind the pointers
change only where no window is in flight - appended in the verdict paths after `batch_poll` returns (generate.cpp
:19452 fl_verdict, :19625 the keep loop - both spot-checked in their loops), assigned in the admission paths with
the slot inactive (:21740, :22114), cleared in `slot_end`/read-drop paths whose callers are all verdict/launch-
failure/planning-time (the ten `slot_end(` call sites: 18833, 18881, 19166, 19193, 19448, 19458, 19510, 19619,
19636, 19921). The doc names the contract (verify.hpp:331-335: the ids change only once the window's verdict is
processed) and the engine already relies on the same invariant for the slot's sessions. The report's belt-and-braces
option (copy the <= 4096-id tail, one 16 KiB memcpy per slot per window) is the manager's call; the pointer form
mirrors the reviewed Metal fix, so keeping it is defensible.

## Verified this run (CPU only, one module at a time, logs scratch/review-cuda-batch-penalties/)

Conditions on the record: 40 cores; load ~10-18 through the run (the box's other work); python 3.13.5
(/opt/llm/saguaro/.venv); the serve suite NVML-stubbed via LD_LIBRARY_PATH=scratch/cuda-batch-penalties - the
coder's stub re-verified first-hand an ELF with 0 nvml symbols (`nm -D | grep -c nvml` = 0), so every reader child
took the no-driver path and nothing touched a GPU; TMPDIR under scratch for every run.

* **host_sampler_test (the plan's CPU test, named)**: rebuilt standalone (`g++ -std=c++20 -O2 -I
  engines/qfn/include`, the project's standard; 0 cuda/hip libs in `ldd`): rc 0 plain - "3000 rows, 9000 lists, 5691
  sampled picks (3854 not the raw argmax), 3309 greedy picks: all match the mirror" + "811 batch slot row windows,
  each agreeing with the plain definition, the mirror and the solo decode" (hostsampler-plain.log) - and with
  SAGUARO_SPEC_GUMBEL=1, rc 0, 3855 + 811 (hostsampler-gumbel.log). The prior tallies are byte-identical to every
  recorded run (the base review's 5691/3854/3309 plain, 3855 gumbel), so the fixture (host_sampler_test.cpp:217-303,
  purely additive - the existing lines and tally printfs untouched) changed no existing outcome. The fixture checks
  what the plan asks: each row's window against the plain definition (last h of the slot's tokens + the window's
  rows, -1 padded), the pick against the kernels' mirror (greedy: mirror_select; sampled: mirror_select +
  mirror_pick) and the solo decode's pick at the same position; three iterations past the cap (5000 asked, 4096
  counted); the loop guard's shape (greedy, repetition_penalty 1.5 over the last 128) moves the pick off the
  repeated argmax (42 -> 7) only with the window, and is a no-op without it - the old batch path.
* **serve.test_batch_slot_penalties (the pin)**: 4/4 OK standalone, 0.016 s (the house source-pin pattern of
  serve/test_paul_kv_giveway.py). The pins refuse the old shape (`n_vocab_, nullptr, 0, sp,` gone), hold the new one
  (cap, penalty_rows call, history handed to sample_tokens, the greedy `continue`, the buffer freed in ~Verifier at
  verify.cpp:789), and hold the loop guard's path end to end (keys parsed generate.cpp:26005-26008 -> req_sp
  :28357-28360 -> set_slot_sampling :29945).
* **CPU ctest (the plan's item)**: the 149-entry CPU subset re-run twice from the build tree. Run 1: 97%, 4 failed
  of 149, rc 8 (ctest_cpu.log, ctest_cpu.rc) - the three documented environment failures (platform_memory_test's
  mlock ulimit, pool_tasks_test's NUMA timeout, pool_cores_test's NUMA - identical to every prior run) plus
  ple_reader_selftest, characterised as a load flake and NOT this diff's: it passed on immediate re-run and alone
  (11.0-11.1 s vs the 15.6 s failure under load 14-18), and ple_reader_test links only strata_kernels
  (engines/qfn/CMakeLists.txt:1859-1862) - none of the diff's translation units (verify.cpp/generate.cpp live in
  strata_engine/strata) and not verify.hpp on its include path. Run 2: 98%, the three documented failures only, rc 8
  (ctest_cpu2.log, ctest_cpu2.rc), 5 skips by design as always. The 149/114 split re-derived independently: all 263
  ctest entries' binaries classified by my own `ldd` pass - 149 link no libcudart/libcuda, 114 do - identical to the
  coder's list entry for entry (cpu_tests_review.txt vs gpu_tests_review.txt).
* **serve suite (the plan's item)**: NVML-stubbed, `python -m unittest discover -s serve -t .`: **Ran 2074 tests in
  644.9 s, OK (skipped=24), rc 0, zero FAIL:/ERROR: lines** (serve-tests.log, serve-tests.rc) - the base's 2070 plus
  this branch's 4 new pins, reproducing the coder's run exactly.
* **CUDA sm_75 build of saguaro-qfn (the plan's item, build only - the binary never run, by me or the coder)**: the
  coder's recorded build verified coherent rather than recompiled (O4): `make -n` in scratch/cuda-batch-penalties/
  build-cuda is a no-op at HEAD (the tree is exactly what built), verify.cpp.o (04:35:44) and generate.cpp.o
  (04:39:50) post-date their sources (04:00-04:01) with a clean git tree, the configure log carries the plan's exact
  inputs (nvcc /usr/local/cuda-13.1/bin/nvcc 13.1.115, "Strata: CUDA enabled, arch 75"), the 116,941,944-byte binary
  carries both new failure strings (`strings`), and the build log's rc 0 / 100% / 24 warnings check out - the two in
  the touched files (verify.cpp:4172 unused 'f', generate.cpp:19162 -Waddress) sit in code byte-identical to the
  base (re-read both hunks at 1e0d5109e), so none is new.
* **HIP syntax check (the plan's item)**: not runnable on this host, as every prior record found - the tool drives
  ROCm's clang and raises at its own first gate with neither present (tools/hip_syntax_check.py:94-97; no /opt/rocm,
  no third_party/llama.cpp; the coder's demo log ends at that exact FileNotFoundError). The runnable stand-in re-run
  here: **tools/check_hip_compat.py rc 0** - every CUDA name the HIP build compiles has a mapping - and the diff
  adds no CUDA name verify.cpp did not already use (cudaMalloc/cudaFree/cudaMemcpyAsync/cudaMemcpyHostToDevice/
  cudaSuccess: 190 occurrences at the base). O1.
* **House lints**: tools/check_non_linux.py rc 0 (640 entry points declared, 562 called, all defined in CUDA + HIP +
  Metal - identical to the prior run); tools/gen_env_switch_table.py --check rc 0, empty output (the change adds no
  env switch - kPenaltyWindowCap is a constexpr, not a switch).
* **The loop guard's path (plan item 2), traced end to end**: serve/loop_guard.py:253-257 raises
  repetition_penalty >= LOOP_PENALTY 1.15 and penalty_last_n = penalty_window(period) >= PENALTY_MIN_N 128 on the
  resumed request; serve/server.py:2495-2524 penalty_keys emits `penalty_repeat=` / `penalty_last_n=` (its
  PENALTY_WINDOW_MAX 4096, server.py:1393, matching the engine's cap); the engine parses both keys
  (generate.cpp:26005-26008), builds req_sp (:28357-28360, clamped >= 0), and every admission path hands it to the
  slot (set_slot_sampling :29945, :23051, :23241, :23941); the values sat in slot_sp_ all along and only
  sample_rows' zeroing dropped them. A request's penalty_last_n is unclamped above on the wire, but the new code
  caps at 4096 (verify.cpp:4976) - the same cap the solo path and the server use.
* **Feature OFF unchanged**: there is no switch; the requirement is the byte-identical path for greedy T=0
  no-penalty traffic, and it holds by construction - such a row takes the `continue` at verify.cpp:4978 exactly as
  before (no kernel launch, the graph's pick stands), a sampled row without a window gets the identical old call
  (penalty_last_n = 0, nullptr history, :4998-5002), and the generate.cpp hook (:20285-20288) is pure bookkeeping
  (store pointer + size) with no device work. The behaviour changes are confined to rows with penalty_last_n > 0 and
  a handed-over history - greedy-with-penalties rows now take sampler_greedy_kernel's penalised argmax (the cluster
  path is skipped whenever the penalty bitmap sizes shared memory, sampler.cu:1249-1263) and sampled rows the
  split/one-block sampler with the window - the same calls the solo path makes. The manager's mangonel A/B (O3) is
  the live proof.
* **Locks / threads / stdout**: no new locks (none added anywhere in the diff; sample_rows takes no engine lock -
  the cudaMalloc/cudaMemcpyAsync take the driver's, as the existing calls in the same function already do, from the
  pump thread that also runs batch_poll and the launch hook - one thread per verifier, the bells thread only serving
  doorbells via batch_busy/batch_serve, generate.cpp:24292-24315); no new threads; no new stdout/stderr in the engine (the
  failure paths return err for the caller's existing ERR line; the only new printf is the test's own tally line).
* **Lifetime / bounds**: `last_rows_`/`last_tokens_`/`last_pos_b_` are [8] arrays (verify.hpp:490,563,740) and
  batch_launch_rows enforces 1 <= S <= 8 (verify.cpp:5104), so `last_tokens_ + first` with n_win <= 8 stays in
  bounds; `penalty_rows` reads at most the tail's last h tokens per row (sampler.hpp:113-124), so a long
  conversation's ids are never walked whole; `b_hist_d_` is 16 KiB (kPenaltyWindowCap x int32) and every copy is
  h <= 4096 int32 into it, ordered on cs_ before the row's sample_tokens and synchronised before sample_rows
  returns (:5005); the pageable-host memcpy is staged by the runtime before the call returns, so hrow's reuse next
  row is safe; the buffer is freed in ~Verifier (:789) beside the other device buffers.
* **Generated file**: serve/qfn_engine.py is 0-line across the range, and in this tree it is source, not generated -
  its own header says "This file is the source: edit it directly", and the extraction flow the task message names
  (engines/qfn/serve/server.py, tools/saguaro/extract_qfn_engine.py) has no referent here (neither path exists);
  the report discloses this. serve/server.py is also 0-line across the range.
* **No secrets, no out-of-repo paths in code**: the diff's added lines carry no absolute paths, no key/token/password
  material; the pin test reads only repo files via `Path(__file__).resolve().parents[1]`.
* **Commit hygiene**: each commit touches only its named paths (8a68fbcdf: verify.hpp + verify.cpp + generate.cpp;
  85d60a4af: host_sampler_test.cpp + test_batch_slot_penalties.py; 71ce0a0bd: CHANGELOG.md; 4cefdedd5:
  REPORT-cuda-batch-penalties.md); no Co-Authored-By / Claude-Session / Assisted-by trailers on any of the four
  (queried per commit); messages plain; `git tag --points-at HEAD` empty and no tag contains 8a68fbcdf; no remote
  branch contains HEAD and the branch carries no upstream - nothing pushed.
* **The report's file:line references spot-checked** and accurate: verify.cpp:4966-5007 (sample_rows), :789 (the
  free), :5047 (metal_sample_rows), :5638 (the batch_poll call); verify.hpp:331-340 (set_slot_history), :659-660
  (slot_hist_, b_hist_d_); generate.cpp:20281-20289 (the hook + launch), :12212 (the solo cap), :26005-26008,
  :28357-28360, :29945; sampler.cu:119 (sampler_greedy_kernel), :1239-1263 (sample_tokens' routing); the CHANGELOG
  line at CHANGELOG.md:27-31 under "### Saguaro 1.3.12 (unreleased)" (:22), the plan's sentence present.

## Plan conformance (every numbered item of PLAN-cuda-batch-penalties.md; no PLAN-UPDATE or RCA is named or present)

1. **The per-slot penalty window on CUDA and HIP - each slot its own window the Mac fix's way (same cap 4096, same
   semantics as the solo sample_tokens); greedy T=0 no-penalty byte-identical** - DONE (8a68fbcdf): verify.cpp:4966-5007
   as verified above; the cap is the solo window's (generate.cpp:12212) and the server's (server.py:1393); HIP
   served by the same backend-neutral code with every CUDA name already mapped (check_hip_compat rc 0).
2. **The loop guard's escalation (the penalty values it raises) reaches the batch slot's sampler** - DONE
   (8a68fbcdf, no code of its own needed - the trace above shows the values were always in slot_sp_; the zeroing was
   the only drop, and it is gone); pinned end to end (serve/test_batch_slot_penalties.py:83-92, 4/4 OK re-run).
3. **Tests** - DONE (85d60a4af): (a) the CPU test of the per-slot penalty window, host_sampler_test style against
   the kernels' mirror (host_sampler_test.cpp:217-303; re-run green plain + gumbel, 811 new row windows, prior
   tallies untouched); (b) the pin that the batch path no longer passes penalty_last_n = 0
   (serve/test_batch_slot_penalties.py, 4/4 OK re-run); (c) the two GPU checks are the plan's own "for the manager"
   half - listed in the REPORT and O3 below, not runnable here by the no-GPU rule, so not a coder omission.
4. **Rule D-054: a sampling failure never crashes the engine** - VERIFIED: verify.cpp:4987-4996 (alloc/copy failure
   -> err + return false) -> batch_poll:5638 (`batch_ended(); return -1` - the request ends, the engine goes on);
   the new code cannot reach sampler.cu:1244-1248's std::exit (pen implies non-null b_hist_d_ and h > 0); the
   pre-existing launch-failure exits of sample_tokens are unchanged and unreachable here.
5. **Verify: CPU ctest** - DONE: the coder's run (98%, the three documented environment failures, rc 8) and my two
   re-runs (run 1's fourth failure a load flake unrelated to the diff, O2; run 2 identical to the coder's).
6. **Verify: serve suite** - DONE: the coder's run and my NVML-stubbed re-run both Ran 2074, OK (skipped=24), rc 0,
   zero FAIL/ERROR.
7. **Verify: CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc)** - DONE,
   compiled only: the coder's rc 0 / 100% / 24-warning build verified coherent at HEAD (O4); the binary was never
   run.
8. **Verify: HIP syntax check** - NOT RUNNABLE ON THIS HOST (O1): disclosed by the coder with the demo log at the
   tool's own first gate, stood in by check_hip_compat.py (rc 0, re-run here), handed to the manager as the exact
   ROCm-box command. This is an environmental impossibility, not a coder omission or deferral - see the verdict
   note below.
9. **CHANGELOG line under 1.3.12** - DONE (71ce0a0bd): CHANGELOG.md:27-31, under "### Saguaro 1.3.12 (unreleased)",
   the plan's sentence ("Repetition, presence and frequency penalties now apply to every request on NVIDIA and AMD
   cards (batch slots ignored them before), and the loop guard's escalation takes effect") present with the case
   adjusted after the bold lead-in, plus one clarifying sentence.
10. **REPORT-cuda-batch-penalties.md** - DONE (4cefdedd5): the plan's name exactly (no substitution this time);
    the references spot-checked accurate; the GPU/Metal list and the open questions carried.
11. **Named paths, plain messages, no attribution, no push** - DONE: the per-commit file lists, the empty trailer
    queries, the empty tag queries and the absent upstream/remote containment above.

No required item is missing or deferred by the coder; no test was changed from answered to refused; no assertion was
weakened (the host_sampler_test fixture is purely additive - the existing lines, tallies and printfs untouched and
reproducing every prior run byte for byte; the four serve tests are new). No FIX-FIRST trigger fires. On item 8: the
brief makes an item the coder "missing or deferred" FIX-FIRST whatever the reason - this item is neither: it is
impossible on this host for anyone (no ROCm tree, no llama.cpp checkout, the tool raises at its first gate), the
coder ran it as far as it runs, disclosed the blocker with evidence, ran a green stand-in that covers exactly what
the change could break on HIP (unmapped CUDA names - there are none), and left the manager the exact command. Every
prior record on this line treated it the same way. The manager can still treat it as a hard gate; the fix path is
the named command on a ROCm box, not a change to this branch.

## Observations for the manager (no verdict impact)

* O1 - the HIP syntax check (item 8 above): `python tools/hip_syntax_check.py --ggml third_party/llama.cpp` on a
  ROCm box (the tree's default arch gfx1201). The stand-in (check_hip_compat.py) is green and the change adds no
  CUDA name the HIP build did not already compile.
* O2 - my ctest run 1's flake is on the record for the flake ledger, beside the last review's test_priority one:
  ple_reader_selftest failed once under load 14-18 (15.6 s vs its usual 11.0-11.1 s), passed on re-run and alone;
  it links only strata_kernels (CMakeLists.txt:1859-1862), so this diff cannot reach it. If it recurs under load,
  the test's own concurrency stress is the place to look, not this branch.
* O3 - the GPU/Metal list (none run here, by the no-GPU rule), as the REPORT carries it and I confirmed: (1) the
  plan's two GPU checks - greedy byte-identical vs v1.3.11 on mangonel (one load, the same prompts) and the
  looping-prompt A/B with repetition_penalty 1.5 (the guard's 1.15/128 mechanism is the same path); (2) the parity
  tests bearing on the sampler, from the 114 libcudart/libcuda-linking ctest entries - sampler_parity (+
  sampler_parity_one_block, sampler_parity_old), verify_parity, verify_batch_parity, spec_verify_parity,
  batch_rows_parity, decode_cluster_parity - all eight confirmed present in the list (gpu_tests_review.txt); the
  kernels are unchanged (sample_tokens is called as the solo path calls it) but verify_batch_parity /
  batch_rows_parity cover the batch row path this change touches; (3) the ROCm-box HIP check (O1); (4) the Metal
  build + the Mac live-checks - verify.hpp's member moved out of the Metal guard (Metal's behaviour is unchanged -
  it consumed slot_hist_ exactly as before, and the generate.cpp hook ran for Metal too - but the Metal build has
  not been compiled since, and no Mac exists on this line); (5) a serve-suite run WITHOUT the NVML stub, if wanted
  (every run on this line, including both of mine, was stubbed).
* O4 - the CUDA build was verified by coherence, not recompiled: `make -n` no-op at HEAD, the two touched
  translation units' objects newer than their sources with a clean tree, the binary carrying both new failure
  strings, the log's warnings accounted for (the two in touched files byte-identical to the base). A fresh recompile
  adds little on top of that; if the manager wants one, touching the three sources and `make -C
  scratch/cuda-batch-penalties/build-cuda -j16 saguaro-qfn` does it.
* O5 - the tracked task files at HEAD (PLAN-cuda-batch-penalties.md, REPORT-cuda-batch-penalties.md,
  REVIEW-RESULT.md): tools/test_repo_tidy.py fails on them, the known state the last reviews record; the rc-final
  untracking is the manager's policy call per the precedent. This review removed nothing.
* O6 - my own run-discipline slip, disclosed: one early command of mine redirected a failed ctest invocation's
  stdout to /tmp/x (outside the worktree) before I switched to `--test-dir`; that invocation exited 1, so the file
  is presumably empty, and policy blocked its removal (external-directory ask) - it is the one byte I cannot swear
  to inside the worktree's border. The same invocation issued a `cd` into the build directory; the persistent shell
  stayed at the worktree root (pwd re-checked), and every later command ran from the root or via the tool's workdir
  parameter. No other out-of-worktree read, write or list; every log of this review is under
  scratch/review-cuda-batch-penalties/.

Rules checked: D-054 (the plan's named rule - verified upheld above; plans/arch-next/SPEC-saguaro.md and
tools/review_lint.py are absent from the worktree, as in every prior review on this line).

My run: CPU only - no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi, the build tree examined but
nothing recompiled or run from it; the plan's named modules one at a time; REVIEW-RESULT.md the only file written
and committed (named path, never git add -A); no code edited; relative paths only (the one slip at O6); no cd in
the lasting session, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; logs
scratch/review-cuda-batch-penalties/; no Co-Authored-By / Claude-Session / Assisted-by lines.