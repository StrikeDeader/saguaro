# REPORT - pr23-review: review + port of PR #23 (gdn_step_p40) onto v1.3.10-rc5

Branch `saguaro/q1-pr23-review` = PR #23's head (b6b8340228, on 1.3.9 main) + the merge of v1.3.10-rc5.
Net change vs v1.3.10-rc5: +128 lines in 5 files, exactly the PR (no conflict, no drift). No GPU was run; none can be
(run in this worktree: no CUDA toolkit, no nvcc - the kernel's compile is left to the manager's build).

## 1. Merge

`git merge v1.3.10-rc5` - clean, no conflicts (merge commit fb9e4df454). All five PR files intact afterwards;
`git diff v1.3.10-rc5...HEAD --stat` = the PR's +128 only.

## 2. "Same bits": gdn_step_p40 vs gdn_step_norm_multi_kernel

Both sides: `engines/qfn/src/kernels/cuda/gdn_p40.cuh:13-101` (new kernel) vs
`engines/qfn/src/kernels/cuda/verify_kernels.cu:343-439` (the original, Q=false instantiation - the P40 path
requires `!xq`, verify_kernels.cu:1278). Reviewed line by line; the arithmetic is bit-identical:

- **State update**: same kv fmaf chain over r=0..31 in the same order (`gdn_p40.cuh:61` vs `verify_kernels.cu:398`,
  kr[] is a float4 copy of the same shared values); same `kv_col = red[0]+red[1]+red[2]+red[3]` left-to-right order
  (`gdn_p40.cuh:66` vs `:401`); same `delta = (v - g*kv_col) * beta` and `s[r] = fmaf(g, s[r], sk[r]*delta)`
  (`gdn_p40.cuh:67,71` vs `:402,411`). Both compiled in the same TU with the same flags, so FP contraction
  behaviour of the identical expression shapes matches. Inputs are the same addresses: k = hbuf[t*C+qk+qh*S+col],
  q = hbuf[t*C+qh*S+col], v = hbuf[t*C+2qk+head*S+col], z = z[t*value_dim+head*S+col]
  (`gdn_p40.cuh:33-37` vs `verify_kernels.cu:375-376,392-393,402,429`). The gate/beta trick
  (`gdn_p40.cuh:40-43`: thread col<n of row group 0 loads gate[col*h_v+head], i.e. token col's value, into s_g[col])
  reads exactly the elements the original reads at `verify_kernels.cu:395,402`, and s_g[t]/s_b[t] are read only for
  t < n, so every value read was written.
- **Output norm's sum order across row groups**: original - rg==0 computes `oc = (red_o[0..3]) * rsqrtf(S)` per token
  (`verify_kernels.cu:418`), squares it, the same o2=16..1 `__shfl_xor_sync` butterfly, wsum[0..3] per warp,
  `ss = wsum[0]+wsum[1]+wsum[2]+wsum[3]` (`:423-427`). P40 - token t's oc is computed by row group t%4 from the same
  four red values in the same order (`gdn_p40.cuh:49-50,78-79`); the butterfly is the same, but done after the loop
  with `__fmul_rn`/`__fadd_rn` (`:85-89`) - the same instructions the plain `oc*oc` / `+=` compile to (no FMA
  contraction opportunity across a shuffle); non-owning row groups contribute 0.0f (oc zero-initialised, `:44-46`)
  and their wsum rows are never read. `ss` per token sums the same four warp partials in the same order
  (`:96` vs `:427`); `scale = rsqrtf(ss/S + eps)` and the output chain
  `oc*scale*gam*(1/(1+__expf(-zz)))` are the same expressions with the same associativity (`:97-99` vs `:428-431`);
  gamma[col] is the same value for every row group. Writes are skipped for t < t_out_begin exactly where the
  original's `need_out` skips them (`:95` vs `:387`).
- **Barriers / races**: per token the P40 kernel has four `__syncthreads` (gdn_p40.cuh:48,63,65,74) - the header
  comment's "two barriers" is inaccurate (the original also has four: verify_kernels.cu:388,400,415,425); the gain is
  the hoisted global loads, not fewer barriers. No race found: barrier :48 orders the prologue's shared writes
  (in[], s_g, s_b) and the previous iteration's `red = o` (:75) before the reads; the oc read of red (:50) completes
  before barrier :63, so the `red = kv` write (:64) cannot clobber it; barrier :65 orders all kv writes before the
  kv_col reads (:66); those reads complete before barrier :74, so `red = o` (:75) is safe; the post-loop barrier :77
  orders the last `red = o` before the final oc read (:78-79); barrier :91 orders the wsum writes before their reads.
  The early input loads (prologue, :37-43) touch only global inputs and shared `in[]`/`s_g`/`s_b` - disjoint from the
  state, which is read into registers (:32) and written back only at :80-83 under the same condition as the original
  (`!ALL_OUT && n_keep != nullptr`; the original's extra `n > 0` term is covered by the early return at :27). Shared
  use ~18.2 KB < 48 KB; the float4 loads at :56 are 16-byte aligned (in[] is `__align__(16)`, rg*RPG multiple of 32).
- **Dispatch guards**: `!xq && n_tok <= GP_MAXT && gdn_p40_on()` (verify_kernels.cu:1278). The grouped path
  (`gdn_step_norm_groups`, :1207) calls the original kernel directly and never reaches P40, so the grp re-indexing
  cannot be bypassed; `n = *n_keep <= n_tok <= GP_MAXT` keeps every in[]/wsum[] index in bounds (the original kernel
  has the same exposure if a caller ever passed *n_keep > n_tok). The split path (SAGUARO_GDN_SPLIT=1, :1247) and the
  commit path (SAGUARO_GDN_COMMIT_SPLIT, on by default, :1266) return before the P40 dispatch, so P40 only ever sees
  window calls with outputs - where decode time goes.

Verdict: the "bitwise the same" claim holds by inspection. The manager's card check (section 5) confirms it on metal.

## 3. Gating

- **Pascal only**: `gdn_p40_on()` (gdn_p40.cuh:103-111) returns true only for compute capability major 6
  (sm_60/sm_61), cached per device. Note: this includes the P100 (sm_60), which the PR itself lists as untested.
- **Never HIP**: the include (verify_kernels.cu:441-443) and the dispatch (:1277-1286) are both inside
  `#if !defined(__HIPCC__)`; grep confirms gdn_p40 is referenced nowhere else. The CUDA names inside gdn_p40.cuh
  (cudaGetDevice, cudaDeviceGetAttribute, cudaDevAttrComputeCapabilityMajor, cudaSuccess) all have mappings in
  include/maya/hip_compat/cuda_runtime.h, and check_hip_compat passes.
- **Nothing changes on sm_75+**: gdn_p40_on() false -> the original kernel launches exactly as before; the only
  addition on those cards is one cached device query per process.
- **SAGUARO_GDN_P40=0**: `asked` false -> gdn_p40_on() false -> the old kernel (gdn_p40.cuh:104,107). The switch is
  registered in serve/env_switches.py:543, pinned in tools/test_repeatable_switches.py:235 and documented in
  docs/SETTINGS.md:2491.

## 4. Tests run (CPU only, one at a time, /opt/llm/saguaro/.venv/bin/python)

| check | result |
|---|---|
| tools/test_repeatable_switches.py | 5 tests, OK |
| tools/test_settings_doc.py | 5 tests, OK |
| tools/test_engine_env_names.py | 8 tests, OK |
| tools/check_hip_compat.py | exit 0 (all CUDA names mapped, no inline PTX, no void* arithmetic) |
| tools/check_pre75.py | exit 0 (186 Pascal-tier sources; gdn_p40.cuh's intrinsics - __shfl_xor_sync, __ldg, __expf, rsqrtf, fmaf, __fmul_rn, __fadd_rn - are all pre-sm_70 safe) |
| tools/gen_env_switch_table.py --check | exit 0 |

No CUDA toolkit (nvcc) exists in this environment, so the kernel could not be compiled here; check_pre75 and
check_hip_compat are the source-level substitutes and both pass. The real build (CUDA 12.8, sm_61) is the manager's.

## 5. Card check for the manager (GPU 1, Paul's P40) - NOT run here

Purpose: confirm the claimed +0.3-0.6 % decode gain is above the run-to-run spread, and that the answers are bitwise
identical. The PR's own numbers are near the noise, so the ship bar is a gain above the spread.

1. Build with CUDA 12.8 for sm_61 (this branch = rc5 + the PR).
2. Config: Qwen4-35B-A3B UD-Q6_K, MTP drafting, `--mtp-q4 head`, int8 K/V, layer split 22/18, all experts in VRAM,
   `SAGUARO_SIDE_MIXER=2`, greedy, GPU 1 only.
3. Arms: `SAGUARO_GDN_P40=0` (old kernel) vs unset/on (gdn_step_p40), at 4K and 60K context, three questions of up
   to 500 tokens each.
4. 5 reps per arm per context, interleaved (A B A B ...), record tok/s and the outputs.
5. Pass = (a) all outputs bitwise identical between arms and across reps; (b) the on-minus-off mean decode gain is
   positive at both contexts and above the run-to-run spread of the off arm (the PR saw +0.3 % at 4K, +0.6 % at 60K;
   4K may well be inside the noise - if so, per the PR author, closing is acceptable).

Other GPU checks left to the manager: the `gdn_parity` harness (engines/qfn/src/kernels/gdn_parity.cpp) if it covers
the window/commit paths on a Pascal card, and one end-to-end smoke run on the built engine.

## Rules checked

- Stayed inside the worktree; only relative paths (plus the allowed /opt/llm/saguaro/.venv/bin/python); temp/output
  under scratch/ (nothing needed it).
- No GPU use: no CUDA/HIP binaries run, no engine, no nvidia-smi; only CPU-side source checks and Python tests.
- Ran only the test modules the plan names, one at a time.
- Did not edit serve/qfn_engine.py (the PR does not touch it; no extraction needed).
- Committed per step; `git add` of named files only; no Co-Authored-By / Claude-Session / Assisted-by lines.
- No sub-agents; unattended - no questions asked.

## Open questions

1. The header comment (gdn_p40.cuh:6) and docs/SETTINGS.md:2491 say "two barriers a token"; the kernel has four
   `__syncthreads` per token, like the original. Cosmetic - worth a one-line doc fix if the PR is taken, but it does
   not affect correctness or the gain.
2. sm_60 (P100) also takes the new kernel; untested by the author and untested here. If a P100 ever shows a
   discrepancy, the gate in gdn_p40_on() is the place to restrict it (e.g. major==6 && minor==1).
3. Register pressure: s[32] + kr[32] + pre[8] + oc[2] floats per thread at 512 threads/block may spill on sm_61
   (128 regs/thread budget); the card check's tok/s will show whether the hoisting wins net on real hardware.
4. `SAGUARO_GDN_P40` treats any value not starting with '0' as on (e.g. "false" would enable it) - consistent with
   the neighbouring switches' style, noted only for completeness.