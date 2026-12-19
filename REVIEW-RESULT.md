# REVIEW-RESULT: int-1312d (range 8f4c781c2..HEAD)

FIX-FIRST

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and tools/review_lint.py are absent from this worktree)

Read-only review of git diff 8f4c781c2..HEAD (4 commits: the merge 5b160aad6 of saguaro/q1-mac-sampling's two commits
cc3960906a + 9af1ee5cd6, plus the manager's a8f647bf4 regenerating serve/env_switches.py; 10 files, +637/-120) against
PLAN-int-1312d.md and the task's ./REPORT-int-1312d.md - which does not exist in the tree or in git (the only report
files are REPORT-int-1312c.md and the two under ref/). MERGE-STATUS.md + .merge-rc (untracked, as found) are the
merge run's record. Every load-bearing claim re-verified first-hand; the plan's named runs re-run (CPU only).

## Verdict: FIX-FIRST - three plan-required items are missing (no commit carries them)

1. The CHANGELOG line (plan: "Add a CHANGELOG line under the 1.3.12 section (create '### Saguaro 1.3.12 (unreleased)'
   if missing)"). CHANGELOG.md has no 1.3.12 section (its newest is "### Saguaro 1.3.11 (2026-12-18)", CHANGELOG.md:22)
   and no commit in the range touches CHANGELOG.md (git log -- CHANGELOG.md ends at 71b8f7b5c). Missing.
2. REPORT-int-1312d.md (plan: "REPORT-int-1312d.md"; the task message names it as the coder's report). Absent from
   the tree and from git. Missing.
3. The nit fold (plan: "the review's nits in ref/mac-sampling-REVIEW-RESULT.md - fold the nits that are one-liners").
   Nit 1 of that review - host_sampler_test.cpp:208's failure text "penalty_last_n 0 still penalises" says the
   opposite of what the assertion checks (it asserts penalty_last_n 0 DROPS the penalty: pick == 42) - is a one-line
   text fix and is NOT folded: the line stands at HEAD verbatim. (Nit 2 - verify.cpp's per-row `all` vector - is not
   a one-liner: penalty_rows' API computes all T rows, so asking for row t alone is a signature change; leaving it
   out is consistent with the plan's wording - noted, not counted.)

Per the brief's binding plan-conformance rule, missing required items are FIX-FIRST whatever the reason. The fix is
small: fold nit 1's text, add the CHANGELOG section + line, write the report - the code itself needs no change.

## Plan conformance (item by item)

1. "Merge saguaro/q1-mac-sampling (cc3960906a + 9af1ee5cd6 ...), One --no-ff merge, plain messages, no attribution"
   - DONE (5b160aad6): parents 8f4c781c2 + 9af1ee5cd, merge-base 71b8f7b5ca; the branch's nine files are
   byte-identical tip-to-merge (git diff 9af1ee5cd 5b160aad6 -- engines/ = 0 lines); message plain, no
   Co-Authored-By/Claude-Session/Assisted-by trailers on any commit in the range.
2. "fold the nits that are one-liners" - MISSING (nit 1 above; nit 2 not a one-liner, noted).
3. "Verify: CPU ctest (incl. host_sampler_test)" - MISSING from the coder's/merge run (scratch/merge/ctest.log is
   the MAIN tree's CPU-only configure - 86 tests, no host_sampler_test; engines/qfn was never configured there),
   but the reviewer ran it first-hand: CUDA sm_75 configure + build rc 0 (0 "error:" lines), host_sampler_test PASS
   (3000 rows, 9000 lists, 5691 sampled picks / 3854 not the raw argmax, 3309 greedy - identical tallies to the
   mac-sampling review's libstdc++ run; with SAGUARO_SPEC_GUMBEL=1 PASS, 3855), and the engines/qfn CPU ctest
   subset: 149 entries (classification: 114 link libcudart/libcuda - refused here, listed for the manager),
   141 passed, 5 skipped by design (iq_parity_fixtures, expert_multi_test, native_hadamard_test, tq_cpu_parity,
   tq_cpu_parity_avx2), 3 failed for the environment reasons the mac-sampling review named (platform_memory_test -
   mlock ulimit; pool_tasks_test - NUMA timeout; pool_cores_test - NUMA layout). The diff touches no platform/pool
   code. host_sampler_test, logit_bias_test, sampler_greedy_temp_test, window_plan_test, spec_prob_test,
   batch_rows_test, coupled_draft_test all pass in the subset.
4. "the serve suite" - the merge run ran it (scratch/merge/serve-tests.log: Ran 2070, FAILED failures=1 skipped=24;
   the one failure is test_legacy_env_warn.TableCurrent.test_file_is_what_the_scan_gives - the table missed
   SAGUARO_SPEC_GUMBEL). The manager's a8f647bf4 fixes it: gen_env_switch_table.py --check rc 0 at HEAD, and
   serve.test_legacy_env_warn re-run alone: 13 OK. Reviewer's full-suite re-run (NVML-stubbed, CPU only,
   backgrounded setsid/nohup - the SIGINT/SIGHUP trap's guard per the int-1312c line): Ran 2070 tests in 670.7 s,
   OK (skipped=24), rc 0, zero FAIL:/ERROR: lines - the merge run's one failure is cleared at HEAD.
5. "a CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc - CUDA/HIP must be
   unchanged)" - MISSING from the merge run (its configure.log has no CUDA), reviewer ran it: the plan's exact
   configure + build of strata/host_sampler_test/sampler_parity then all test targets, rc 0. CUDA/HIP unchanged:
   every engine-code change is under SAGUARO_GPU_METAL (verify.cpp run()/metal_sample/metal_sample_rows/
   batch_launch_rows' call, verify.hpp set_slot_history + members, window.cpp logits_row/head_rows_,
   generate.cpp set_slot_history loop); the only unconditional edits are verify.hpp's <utility> include (no-op) and
   comments; sampler_parity.cpp is a GPU test whose mirror moved verbatim (fixtures untouched: +12/-119, all
   additions are the include, comments and `using` declarations); the merge run's check_hip_compat + check_pre75
   logs PASS.
6. "tools/check_non_linux.py" - the reviewer ran it: rc 0 ("31 of 32 source(s) checked ... 1 skipped", the skip is
   mtp.cpp's missing ggml checkout; the pool.cpp/native_expert.cpp Mac-world skips are explained in the log).
7. "Add a CHANGELOG line ..." - MISSING (verdict item 1).
8. "No VERSION bump, no tag" - DONE (VERSION = 1.3.11; git tag --points-at HEAD empty).
9. "REPORT-int-1312d.md" - MISSING (verdict item 2).

No PLAN-UPDATE or RCA is named or present; no test was changed from "answered" to "refused/fails" and no assertion
weakened (sampler_parity's fixtures are untouched; host_sampler_test is new and strict - it fails outright if no
sampled pick ever differs from the argmax, host_sampler_test.cpp:217).

## Correctness - no findings (the code is sound; what is missing is the plan's tail)

Re-verified first-hand, on top of the mac-sampling review's line-by-line pass (the merge is byte-identical to the
branch it reviewed):

- Mirror vs kernels: host_philox_uniform/host_gumbel_exp/apply_penalties/sampled_k/mirror_select/mirror_pick match
  cuda/sampler.cu's philox4x32_round/philox_uniform (sampler.cu:42-64), gumbel_exp (:72-80), apply_penalties
  (:92-98), the top_k rounds' total order (value desc, id asc; -inf/NaN never taken; the empty-round sentinel id 0
  at -inf, :340-381), the top_p/min_p/temperature/Philox tail (:387-434) and env_flag's SAGUARO_SPEC_GUMBEL read
  (:1106-1112 vs host_sampler.hpp:159-165 - identical). The one deliberate mirror change - mirror_select's optional
  bias added before the penalties - is what the kernel does (p.logit_bias ? l[v] + p.logit_bias[v] : l[v],
  sampler.cu:357) and defaults to null (old callers unchanged).
- RowSampler: one pass, k-entry list in the kernels' order (better, host_sampler.hpp:236), -inf/NaN never taken
  (:238, :261), window ids bitmap-marked, skipped in the scan and scored once with their counts (:181-203,
  out-of-range ids ignored :186), short list padded id 0 at -inf (:204-209) - the kernels' empty rounds; the tail is
  mirror_pick. host_sampler_test pins list AND pick bitwise on 3000 random rows + seed replay + the counter+row rule
  + effect cases; run here: pass, plain and GUMBEL.
- Metal wiring: metal_sample (verify.cpp:4987) is run()'s CUDA tail on the same inputs (row t's logits in place via
  window.cpp:153-155, set_history's row at hist + t*hist_len_, logit_bias_host_, Philox(seed, pos0 + t)); the
  greedy/no-penalty/no-bias gate returns before any read (verify.cpp:4989). metal_sample_rows (verify.cpp:5012) is
  sample_rows plus the Metal penalty window (set_slot_history's slot tokens + this window's rows up to t, capped
  4096 as solo); a greedy slot without penalties keeps the window's pick (:5027); rows of a slot are consecutive
  (window.cpp run_rows), so `first` is the group start; slot_hist_ is cleared after the call (verify.cpp:5040) and
  re-set by generate.cpp before every launch (generate.cpp:20281-20288), so a stale pointer is never read;
  BSlot::ids is only pushed in the post-window verdict (generate.cpp:19452/19625), after the launch returns.
- Feature OFF: on CUDA/HIP the preprocessor output of verify.cpp/verify.hpp/generate.cpp is unchanged (all new code
  under SAGUARO_GPU_METAL; <utility> is inert). On Metal, a greedy request without penalties or bias runs exactly
  the old code (the early return reads nothing); the unconditional spec_q_/spec_nq_ clear in run()'s Metal branch
  (verify.cpp:3703-3704) feeds nothing a greedy path reads (the q rows are CUDA's sample_tokens_spec's, never
  called on Metal) - the drafts are judged by exact match against these picks either way.
- lm_ bounds: logits_row guards t < head_rows_ (window.cpp:153-155); head_rows_ is Tn (solo, Tn <= MAXT) or S
  (batch, S <= MAXT) (window.cpp:1776, :2078); lm_ is 4 * MAXT * n_vocab floats (window.cpp:795) - in bounds.
- Locks/threads/stdout: no new locks; RowSampler is thread_local, used only by the thread running the window
  (verify.cpp:4976-4980); the new engine code prints nothing (only err strings through the err parameter); the
  test binary's stdout is its own.
- Generated files: serve/qfn_engine.py 0-line (and it declares itself the source - the generator pair is absent
  from this tree, as the int-1312c review found); serve/env_switches.py (the other generated file) changed only via
  tools/gen_env_switch_table.py's output - --check rc 0 at HEAD; engines/qfn/serve/server.py, saguaro.py, tools/
  all 0-line base..HEAD.
- No paths outside the repo, no secrets in the diff (no absolute paths among the added lines; the only env read
  the new code adds is SAGUARO_SPEC_GUMBEL - the kernels' own switch).

## Findings by severity

### Should fix (the verdict's three items, above)

M1 CHANGELOG line + section missing. M2 REPORT-int-1312d.md missing. M3 nit 1 (host_sampler_test.cpp:208 text) not
folded. All three are the coder's/manager's to close; no code change is needed for them. The manager may also fold
nit 2 (verify.cpp:5033-5035) at its leisure - the plan's one-liner wording does not require it.

### Nits / observations (none blocking)

N1 The merge run's tools suite (scratch/merge/tools-tests.log: Ran 3067, failures=7 errors=1 skipped=44) is
inherited + flaky classes, none from this diff (0-line under tools/): test_rename_upstream x2 (the pre-existing
rename gate - fails identically on int-1312c and v1.3.11 per MERGE-STATUS and the int-1312b review),
test_repo_tidy (the tracked task files REPORT-int-1312c.md + REVIEW-RESULT.md - the merge run's assertion names
exactly those two; the rc-final untracking is the manager's policy call per the three-line precedent), and the
setup_tui/p40_sweep_disk/sha256
flakes (the manager's re-run note in MERGE-STATUS says setup_tui/p40 pass; the sha256-cache and ctrl-c/screen
classes are the ones the int-1312c report named as flakes). The KL "FAIL" line at :126 is a test's printed text.
N2 The Metal wiring (metal_sample/metal_sample_rows/set_slot_history/window logits_row) has no direct test on
Linux - it is Metal-only code this tree cannot build or run; it rests on the two-layer parity argument this review
re-verified (RowSampler == mirror bitwise on CPU, pinned; mirror == kernels on GPU, pinned by sampler_parity -
which needs the manager's GPU run) plus the author's Mac live-checks (ref/REPORT-mac-sampling.md). The plan's named
test (host_sampler_test) covers the sampler itself and passes.
N3 test_repo_tidy fails at HEAD on the tracked task files REPORT-int-1312c.md + REVIEW-RESULT.md (the merge run's
assertion names exactly those two, scratch/merge/tools-tests.log) and will also fail on whatever the FIX-FIRST
closure newly tracks (REPORT-int-1312d.md, the updated REVIEW-RESULT.md) - the rc-final untracking is the manager's
policy call per the three-line precedent. PLAN-int-1312d.md and REVIEW-BRIEF.md are untracked and covered by the
shared info/exclude (lines 1932/41), so they never trip the test.
N4 MERGE-STATUS.md and .merge-rc remain untracked, as found (the int-1312a/b precedent leaves them).

## Left for the manager (GPU / Metal - not run here, by the no-GPU rule)

- The 114 GPU ctest entries of engines/qfn (classification: the test binaries linking libcudart/libcuda; the full
  list is ref/mac-sampling-REVIEW-RESULT.md's "Left for the manager", unchanged by this merge). The ones bearing
  on this change: sampler_parity (+ sampler_parity_one_block, sampler_parity_old) - the mirror pinned to the
  kernels on a GPU; verify_parity, verify_batch_parity, spec_verify_parity, batch_rows_parity, decode_cluster_parity.
- The Metal engine build + the Mac live-checks (sampled/penalised/biased requests now differ from greedy; seed
  replays; the loop guard's escalation on a batch slot) - the plan's "CUDA/HIP must be unchanged" is verified on
  the build side here; the Metal side is the author's Mac runs plus this review's static parity.
- A serve-suite run WITHOUT the NVML stub, if the manager wants one: the merge run's is on record (2070 tests, the
  one failure since fixed and verified), the reviewer's re-run is stubbed (every reader child took the no-driver
  path) - CPU only, per the run's rule.

## This review's runs (CPU only, one at a time, logs under scratch/review1312d/)

Conditions on the record: the box was loaded (load average 41.5 at the start, ~20 at the end; other sessions'
suites and builds on it), 40 cores, python 3.13 (/opt/llm/saguaro/.venv).

- cmake -S engines/qfn -B scratch/review1312d/build-cuda -DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON
  (the plan's configure): rc 0; build of strata + host_sampler_test + sampler_parity then all test targets: rc 0,
  zero "error:" diagnostics (every case-insensitive "error" hit in the log is an identifier or a target name -
  device_error_test, cudaError_t).
- host_sampler_test: pass (tallies above), plain and SAGUARO_SPEC_GUMBEL=1; also pass inside ctest (#188).
- ctest CPU subset (149 of 263, classified by ldd): 141 passed, 5 skipped by design, 3 failed for the environment
  reasons above (scratch/review1312d/logs/ctest_cpu.log).
- tools/check_non_linux.py: rc 0.
- tools/gen_env_switch_table.py --check: rc 0 (HEAD's table is what the scan gives).
- serve.test_legacy_env_warn: 13 OK (the merge run's one failure, at HEAD).
- serve suite (full, NVML-stubbed via LD_LIBRARY_PATH=scratch/review1312d/nvml-stub - an ELF with zero NVML
  symbols, verified; the reader children take the no-driver path): Ran 2070 tests in 670.7 s, OK (skipped=24),
  rc 0, zero FAIL:/ERROR: lines (scratch/review1312d/logs/serve-tests.log); no leftovers of my run (the one
  --nvml-child alive at the end belongs to /opt/llm/saguaro, another checkout's - observed read-only, never
  signalled).

No GPU, no engine, no CUDA/HIP test binary run, no nvidia-smi; REVIEW-RESULT.md the only file written (and
committed by named path); no code edited; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no
sub-agents; no questions asked.