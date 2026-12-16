# REVIEW-RESULT.md - review of saguaro/q1-pr22-review (port of GitHub PR #22 onto v1.3.10-rc5)

MERGE-WITH-NITS

Review of `git diff 9807126d830da5a3073177b671f7d0fdab451b29..HEAD` against PLAN-pr22-review.md and
REPORT-pr22-review.md. One note on the range: `9807126d83` is the PR's own head commit (on 1.3.9),
an ancestor of HEAD, so `9807126d83..HEAD` is rc5's whole content plus the report - not the port's
change. The port's change set is `git diff v1.3.10-rc5..HEAD`: 8 files, the PR's 7 plus
REPORT-pr22-review.md. I verified that diff is content-identical to the PR commit's own diff
(`9807126d83^..9807126d83`) - same added/removed lines, only hunk-header/context lines differ
(scratch/port-vs-rc5.diff vs scratch/pr-original.diff) - and reviewed it in full, re-deriving the
report's claims against the code at HEAD. All six CPU checks the plan names were re-run by me,
one at a time, all PASS (scratch/review-*.log).

## Findings

No correctness bug found. What I re-verified independently (file:line at HEAD):

- Fork/join ordering of the three new side branches in batch windows holds: the indexer branch
  (`engines/qfn/src/core/verify.cpp:2143-2152`) forks after every cs write it reads (`mixed_` by
  the GR read at 1701, `step_`/`pos_`/`pos_i` copied at 1490/1496/1502, all before the first fork);
  cs reads the branch's outputs (`scores_`/`sel_` via attention) only after the `mjoin_` wait
  (2322). The query-projection branch (2153-2165) forks after `quant_attn()` (2151/2022) and the
  interleave (2154-2156) - both on cs - and cs reads `qcur_`/`qfull_` (2342, 2347) and rewrites
  `xq_` (`quant_in(attn32_...)`, 2358) only after the `pjoin_` wait (2326). The GDN gates
  (1831-1837) and gate projection (1840-1855) read only the window's rows (`xm` = `mixed_ + tb*N`,
  written on cs before the fork) and weights - no slot state; the conv (1872-1892) and recurrence
  (1928-1955) stay on cs and read `gate`/`beta`/`z_` only after the waits at 1914/1918. The two
  side streams touch disjoint buffers (`side_`: idx state/`idx_raw`/`qidx_`/`scores_`/`sel_`;
  `side2_`: `qfull_`/`qcur_`; GDN: `gate`/`beta` on `side_`, `z_` on `side2_`), so they cannot
  race each other. Cross-window hand-off of the slot's indexer state (`idx_tail`, read by `idx_snap`
  2057-2065 on `side_`) goes through the previous window's `mjoin_` wait on cs (2322) plus the
  ordered graph launches - the same mechanism the solo side path has used since 34a35db/b063c13;
  for a rowwise previous window the append ran on cs (2233). `tail_snap_b_` (written on `side_`
  now for lone batch windows, 2061) is consumed by the commit graph after the window graph ends,
  and the window graph's exit is gated on the `mjoin_` wait.
- The one interaction that could have raced - the gates' branch vs the `has_ab_l` LoRA epilogue,
  which also writes `gate`/`beta` (1896-1905) - cannot occur: `has_gdn_lora` includes
  `kGdnA`/`kGdnB` (`engines/qfn/include/strata/kernels/loop_adapter.hpp:93-96`), so `has_ab_l`
  implies `has_gdn_l`, which forces `gdn_sidem`/`gdn_side_proj` false (verify.cpp:1828-1829).
- Feature OFF (SAGUARO_SIDE_MIXER=0) is byte-identical: every new branch is gated on
  `side_mixer`/`side_proj`; `quant_attn()` runs at the pre-PR position (2022, `!sidem`); every
  inline call keeps its pre-PR position and stream (`idx_key(cs)` 2166, `idx_snap(cs)` 2185,
  `idx_append(cs)` 2233, `q_chain(cs)`+`idx_query(cs)` 2238-2239, `idx_select(cs)` 2321); the
  branch streams/events are not even created (1282-1288, gated `g_side_mixer() > 0`); the
  `SAGUARO_QSA_BESIDE` setter is never called, and the thread-local defaults to 0
  (`engines/qfn/src/kernels/cuda/q8_sm60.cuh:88`), so `blocks_per_sm()` returns `v` - the
  pre-PR grid (q8_sm60.cuh:98-99).
- FP32 sum order: the branch code IS the solo path's code (same lambdas, kernels, arguments -
  for solo windows `!batch_rec_` makes 2014-2015 evaluate as before), and every kernel's
  arithmetic is per row and stream-independent; the `q8sm60` row loop is grid-stride
  (q8_sm60.cuh:54) with per-row reductions, so the BESIDE grid limit reorders no sum. The
  fused-conv replacement is bitwise: `gdn_conv_ab_multi` calls the very same bodies
  (`engines/qfn/src/kernels/cuda/verify_kernels.cu:222`/`:224` vs `:73`/`:150`), and on CUDA
  `fuse_convab_on()` is always false (verify.cpp:428-435) anyway.
- Locks/threads/stdout: no new locks (the only new state is a thread-local int, q8_sm60.cuh:88,
  and a function-local `static const` env read, verify.cpp:2159 - C++11 thread-safe init), no new
  threads, no new stdout/stderr output.
- Generated files: `serve/qfn_engine.py` is untouched by the diff. `serve/env_switches.py` is
  generated and the PR's entry (1675) is what the generator writes - `gen_env_switch_table.py
  --check` passes (re-run, exit 0).
- No paths outside the repo, no secrets in the diff. The PR's only test change is a pure addition
  (the NEUTRAL entry, `tools/test_repeatable_switches.py:564`); no assertion was weakened and no
  test flipped from answered to refused.

Findings by severity (none blocking):

- N1 (nit, report accuracy): REPORT-pr22-review.md:70 - the behavior matrix's rowwise/=2 cell says
  "gates + gate projection on `side2_` (NEW)". The GDN gates run on `side_`
  (verify.cpp:1831-1837, `mfork_`/`mjoin_`); only the gate projection runs on `side2_`
  (1840-1855, `pfork_`/`pjoin_`). The report's step-3 body is correct; only the table cell is
  loose. Worth a one-word fix before the report is read as the record.
- N2 (nit, code, not in the report): verify.cpp:2159-2163 - the `native_q8_sm60_beside(0)` reset
  (2162) is not exception-safe: if `q_chain` throws, the layer catch (2364-2366) returns false and
  the thread-local keeps `beside` for the thread's life; later non-branch q8sm60 launches (Pascal,
  SAGUARO_Q8_PACKED) would then take the smaller grid. Effect is grid-only - same rows, same
  output - and the throwing path aborts the window; extremely narrow. A scope-guard or reset in
  the catch would close it; no action required for merge.
- N3 (nit, code): verify.cpp:2160 - the `if (sidem)` guard inside `if (side_proj)` is redundant
  (`side_proj` => `mode >= 2` => `side_mixer` => `sidem`). The coder already flagged it (report,
  open question 5); harmless.
- N4 (info, plan record): the plan's step-2 premise ("only one-conversation batch windows change")
  is wrong for the GDN gates: `gdn_sidem`/`gdn_side_proj` (verify.cpp:1828-1829) now branch in
  EVERY batch window with the switch on, multi-slot included - bitwise-same results (the step-3
  proof), different scheduling. The PR description says exactly this; the coder established it
  with evidence (report step 2 + open question 1) rather than forcing the premise to hold. Per the
  brief this is NOT a missing/deferred item - the item asked for the proof and the proof was
  produced - but the plan's wording should be corrected for the record before the merge.
- N5 (info, manager): cards where SIDE_MIXER=2 is on BY DEFAULT other than T4 - sm_86
  (`engines/qfn/src/core/nv_defaults.cpp:29`), sm_60/P100 (`nv_defaults.cpp:62`), sm_120/RTX 50
  (`g_side_mixer`, verify.cpp:234-251 + `sm120_series.hpp:41`) - get their batch path changed by
  this PR by default and were tested by none of them (the author measured 2x P40 only, where the
  switch is off by default and must be set by hand). The plan's card list covers T4 (sm_75) and
  Paul's P40 only; the report's step-7 item 3 flags the rest. The manager should decide whether
  the T4 check plus one more default-on card is enough.
- N6 (info, manager): no build was run (the plan names none; the report's open question 6 says so).
  The named static checks pass and the merge touched no PR hunk, but a full-backend build is owed
  before the card runs.
- N7 (info, covered by the report): with `SAGUARO_GDNAB_SPLITK=1` (default off) a lone batch
  window's gates change kernel on HIP-with-`SAGUARO_FUSE_CONVAB=1` (fused unsplit -> split-K via
  the `gdn_ab` lambda, verify.cpp:1792-1802); the split-K switch's own near-tie caveat then
  applies. On CUDA the fused kernel never ran (`fuse_convab_on()` false, verify.cpp:428-435), so
  there the lambda's split-K path is what ran pre-PR too - no change. No default impact.
- N8 (observation, tests): no CPU test can exercise the new stream ordering (CUDA graph capture);
  the PR's test footprint is the NEUTRAL classification entry, and the six named checks verify the
  switch/doc/env-name surface around it. The real gate on "the same output" is the card A/B
  (plan item 7), deferred to the manager by design - listed in the report's step 7 with the greedy
  bitwise comparison and the 4K/60K decode arms.

## Plan conformance (binding list)

The plan names no PLAN-UPDATE or RCA as binding. Item by item:

1. Merge v1.3.10-rc5, list anything resolved - DONE, commit `7a6cf080c5` (parents `9807126d83` +
   `e92ac95a97` = the rc5 tag). Merged with no conflicts, nothing resolved by hand (report step
   1). Verified here: `git diff v1.3.10-rc5..HEAD` is exactly the PR's 7-file diff plus the
   report, and that diff is content-identical to the PR commit's own.
2. Prove multi-slot windows run exactly as before / only one-conversation batch windows change -
   DONE, report step 2 (+ the matrix at 61-78). The QSA part is proven (gated
   `(!batch_rec_ || !rowwise)`, verify.cpp:2014-2015); the premise is corrected for the GDN gates
   (they branch in every batch window - N4 above), bitwise-same results, scheduling changed. The
   item asked for the proof; the proof exists with file:line. Not missing, not deferred.
3. Ordering proof for the new side branches + same FP32 sums - DONE, report step 3 (80-160). I
   re-derived every load-bearing claim against HEAD (see the verification list above); all hold.
4. SAGUARO_QSA_BESIDE: what it limits, Q8_SM60-only, 0 keeps today's launch - DONE, report step 4
   (162-187). Verified: limits only the q8sm60 grid (q8_sm60.cuh:92-100/113), reached only via
   `q8_sm60_on()` which is false on HIP and default-on only on Pascal
   (`native_mmvq.cu:1993-2027`, call site 2143-2160); `0` -> `v` (q8_sm60.cuh:98-99); HIP no-op
   (`native_mmvq.cu:2399-2405`); documented (docs/SETTINGS.md:2501), generated
   (serve/env_switches.py:1675), classified (tools/test_repeatable_switches.py:564).
5. HIP compile/run + ordering proof - DONE, report step 5 (189-207). Verified: no new CUDA-only
   names; `check_hip_compat` passes (re-run); default 0 on HIP/Metal (verify.cpp:237-238) and no
   HIP arch table sets it (`engines/qfn/src/core/arch_defaults.cpp` - no match); the same
   verify.cpp code runs if a user sets it, so the step-3 proof applies identically.
6. The PR's CPU tests + check_hip_compat, check_pre75, gen_env_switch_table.py --check - DONE,
   report step 6 (209-223). I re-ran all six one at a time with the venv python, all PASS:
   test_repeatable_switches (5 OK), test_settings_doc (5 OK), test_engine_env_names (8 OK),
   check_hip_compat (exit 0; the log's SyntaxWarning is the checker's own `__has_include`
   evaluation, as the report explains), check_pre75 (exit 0, 185 sources), gen_env_switch_table
   --check (exit 0). Logs: scratch/review-*.log (the coder's originals are in scratch/ too).
7. Card checks for the manager - DONE (listed), report step 7 (225-243): mangonel T4 2-/4-card,
   one + two conversations, greedy bitwise vs the PR off, decode 4K/60K; Paul's P40 GPU 1
   SIDE_MIXER=2 off vs on; plus the untested default-on cards (N5) and the PR's own untested list.
   No GPU run here (forbidden for this review).

Report requirements: maps 1-7 (sections per step) - yes; "Rules checked" section - yes; no GPU
runs - yes (only the six CPU checks, re-verified here).

## Brief checklist

- Correctness bugs: none found (verification list above; N2 is the only code observation).
- Feature OFF unchanged: yes, byte-identical (above).
- Locks / threads / stdout: nothing new; no nested acquire (no locks at all), no new threads, no
  stdout/stderr writes in the diff.
- Generated file: serve/qfn_engine.py untouched; serve/env_switches.py is generator-owned and
  `--check` passes.
- Tests that really exercise the change: only the classification entry; the ordering itself is
  card-only by nature (N8) - the card A/B in step 7 is the real exercise and is where the merge
  decision's evidence comes from.
- No paths outside the repo, no secrets: clean.

Rules checked: none touched

(plans/arch-next/SPEC-saguaro.md is not present in this worktree - as the previous review noted,
the SPEC document is not in this branch; and the PR changes CUDA/HIP stream scheduling inside the
verifier's graph only - it touches no SPEC rule, so there is no id to cite. The process rules were
checked: no GPU (no CUDA/HIP test binaries, no engine, no nvidia-smi - the six CPU checks only,
re-run one at a time), worktree-only relative paths (the one allowed absolute path: the venv
python), temp files and logs under scratch/ (gitignored), no sub-agents, no cd / git stash /
pkill -f / pgrep -f, serve/qfn_engine.py never edited, no code edited by this review.)

## Process notes for this review

- Reviewed read-only; the only file written is this REVIEW-RESULT.md (committed by name with
  `git add -f` - the file is named in the repo's shared .git/info/exclude, line 42, which I left
  untouched; the house way, as with the previous review and the coder's report).
- The six plan-named CPU checks were re-run once each (scratch/review-*.log); no other test module
  was run. No build, no GPU.
- Verdict rationale: the port is correct and complete against the plan, all named checks pass, no
  required item is missing or deferred, no test was weakened; the nits are record-keeping (N1,
  N4), two trivial code observations (N2, N3), and manager-side gates (N5, N6, and the card A/B
  itself). MERGE-WITH-NITS.