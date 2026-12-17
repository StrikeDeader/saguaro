# REPORT-pr24-review - review + port of GitHub PR #24 onto release/1.3.x, and the SKIP knob

Branch `saguaro/q1-pr24-review`, off `saguaro/q1-pr24-base` (= the PR's head commit `75175a2fd3` as sent, on
v1.3.10).  No GPU was run here: no CUDA/HIP test binary, no engine, no `nvidia-smi`.  Everything below was done
inside the worktree, relative paths only, temp files under `scratch/` (gitignored).

Commits on top of the PR base:

| commit | what |
|---|---|
| `5bef960aed` | step 3 - the `SAGUARO_SM61_DENSE_MMQ_SKIP` / `SAGUARO_PREFILL_MMQ_SKIP` class exclusion + its test + registration |
| `2d181da86d` | step 4a - merge `saguaro/q1-bf16-kl-harness` (the BF16-reference KL harness: `tools/qfn/bf16_ref.py`, the `tools/qfn/kl.py` it drives) |
| `322b2aab71` | step 5 + the report |
| `acbc64ef37` | fix pass (REVIEW-RESULT F1) - `kl.py`'s 99.9th-percentile KL: `summary()`'s `kl_p999`, the table's `KL p99.9` column, the BF16 ranking's `p99.9`, `--json`'s `kl_p999` |
| `18f794a8bd` | fix pass (REVIEW-RESULT F2) - the 8K/32K/128K KL depth set `tools/qfn/kl-set-qwen4-depths.json` + its generator `tools/qfn/make_kl_depths.py` |
| (this commit) | fix pass - this report: the N1 cite (CMakeLists.txt:2632), §4's KL arms on the depth set, the open questions' resolutions (F1/F2 done, the `hc_*` no-op noted) |

---

## 1. Merge onto release/1.3.x (v1.3.10) - conflicts and resolutions

**No conflicts; the merge is a clean fast-forward.**

- `release/1.3.x` head is `d252157ace` ("Saguaro 1.3.10", `VERSION` = 1.3.10).  The PR head `75175a2fd3`
  ("Pascal: the prompt's Q8_0 dense projections through the int8 MMQ (opt-in)") is a **direct child** of it
  (`git merge-base --is-ancestor saguaro/release/1.3.x HEAD` -> yes; `HEAD~1` == `d252157ace`).
- So merging the PR onto release/1.3.x is a fast-forward with **zero conflicts and nothing to resolve**.  My review
  branch is that PR head; all work below commits on top of it.
- The committed diff `release/1.3.x..75175a2fd3` is **content-identical** to `ref/pr-24.diff`: every `+`/`-` line
  matches byte for byte; only git's `@@ ... @@` hunk-header function annotations differ (a diff-context heuristic,
  not content).  5 files, +103/-1, exactly as the PR describes.
- The PR's own claim ("Merges without conflict into v1.3.10") is confirmed for v1.3.10.  (Its note about one
  `docs/SETTINGS.md` conflict with PR #19 is about #19, not this base.)

No commit was needed for this step: the merge was already reflected in the base (the review branch *is* the PR on
top of v1.3.10); there were no file changes to record.

## 2. The new MMQ path against the FP16 route (file:line both sides)

All paths in `engines/qfn/src/prefill/gemm.cu` unless noted.

### 2.1 The two routes

| | new int8 MMQ route (this PR) | the FP16 route it replaces (v1.3.10) |
|---|---|---|
| entry | `Gemm::native_mmq_sm61`, gemm.cu:1714 | `Gemm::native`'s tail, gemm.cu:1880-1893 |
| called from | `Gemm::native`, gemm.cu:1877-1879 (`#if SAGUARO_PREFILL_MMQ && !__HIPCC__ && SAGUARO_PRE75_BUILD`), `beta == 0.0f` only | `Gemm::native`, gemm.cu:1880 (`N*K > scratch_elems_` -> row slices gemm.cu:1882-1890) else whole gemm.cu:1892-1893 |
| the product | llama.cpp int8 MMQ (dp4a), activations rounded to q8_1 | `dequant_f16` (weight -> FP16 in `scratch_`) + `Gemm::f16` (gemm.cu:1519; cuBLAS, on Pascal FP16-operand or - with `SAGUARO_DENSE_F32` - `cublasSgemm` on FP32 copies) |
| the HIP twin | `Gemm::native_mmq`, gemm.cu:1618 (`SAGUARO_DENSE_MMQ`), called gemm.cu:1875 | same FP16 tail |

### 2.2 Which tensors / shapes take the new route

`native_mmq_sm61` returns false (nothing launched) unless **all** hold (gemm.cu:1719, 1732-1734):

- `SAGUARO_SM61_DENSE_MMQ` set and non-zero (`enabled`, gemm.cu:1718) - opt-in, off by default;
- `!mmq_failed_` (a past allocation failure latches it off, gemm.cu:1748);
- `type == 8` - **Q8_0 only**;
- `T >= kMinT` (256) - chunks of at least 256 rows;
- `K % 256 == 0` and `N % 128 == 0` - whole 256-value K tiles and 128-row tiles (nothing reads past a row, no
  fallback tiles);
- `current_cc() == 61` - the **current device** is compute capability 6.1 (gemm.cu:1017, per-device, cached);
- `mmq::built()` and `mmq::fits(type, N)` - this build has MMQ and llama.cpp has a tile for N that fits the card's
  shared memory.

On the Qwen4 prompt path these are the dense Q8_0 projections `native_proj` runs
(`engines/qfn/src/prefill/prefill.cpp:3137-3147`): `attn_qkv`, `attn_gate`, `ssm_out`, `attn_k`, `attn_v`,
`attn_q`, `attn_output`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` - the sensitive Q8_0 set the quant kept
at 8 bits (Ken 12-16).  (`ssm_alpha`/`ssm_beta` go through `bf16_proj` -> `Gemm::bf16`, prefill.cpp:4451/4453, **not**
this route - see open questions.)

### 2.3 Gating - sm_61 only, pre-sm_75 build, never HIP / sm_75+

- **Compile gate**: the whole function and its call site sit under
  `#if defined(SAGUARO_PREFILL_MMQ) && !defined(__HIPCC__) && defined(SAGUARO_PRE75_BUILD)` (gemm.cu:1694, 1877).
  - `SAGUARO_PREFILL_MMQ` is the compile-def set for CUDA builds (`engines/qfn/CMakeLists.txt:2632`, inside
    `SAGUARO_NATIVE_EXPERTS` + `SAGUARO_ENABLE_CUDA`); the CMake *option* of the same name (CMakeLists.txt:103,
    requires HIP, CMakeLists.txt:154-155) is a separate opt-in for the fused-MoE sources and does not gate this.
  - `SAGUARO_PRE75_BUILD` is directory-wide in a pre-sm_75 build (`CMakeLists.txt:398`, `add_compile_definitions`
    under `_strata_pre75`), so an sm_75-and-newer build never compiles this code.
  - `!defined(__HIPCC__)` - never a HIP build.
- **Runtime gate**: `current_cc() == 61` (gemm.cu:1732).  A pre-sm_75 build can still see several cards; only a
  6.1 device takes it.  A P100 (cc 6.0) keeps the FP16 route (the PR's "a P100 keeps the current path").
- So: sm_61 only, pre-sm_75 CUDA build only, never HIP, never sm_75+ - confirmed on both the compile and runtime side.

### 2.4 The switch-off build is bit-identical to v1.3.10

With `SAGUARO_SM61_DENSE_MMQ` unset/0, `native_mmq_sm61` returns false at the `enabled` check (gemm.cu:1719) **before
any allocation, scratch write or kernel launch**; `Gemm::native` then falls through to `dequant_f16` + `f16` exactly
as v1.3.10 (gemm.cu:1880-1893).  The only other additions are includes (`native_mmvq.hpp` always; `moe_mmq.hpp` in a
pre-sm_75 build) - declarations only, no side effects - and `strata_mmq` was already linked into `strata_prefill` on
CUDA.  The PR's own check agrees: with the switch off, the same three answers of up to 500 tokens as v1.3.10 on three
2-card setups (one-card v1.3.10 varies run to run, so it could not be checked there).  *Bit-identity on a card is the
manager's to confirm (item 4); on the code path it holds.*

### 2.5 Scratch / buffer use

- `scratch_` (the dequantization scratch, `scratch_elems_` BF16): in the one-copy (`Q8Planes`) case the GGUF Q8_0
  blocks are rebuilt here in place of the dequantized matrix - `q8_planes_to_blocks_kernel` writes them at offset 0
  (gemm.cu:1765-1770); the q8_1 activations go at `xq_off = up(w_bytes + overread_bytes)` (gemm.cu:1737, 1762).
  `scratch_bytes <= xq_off` -> decline (gemm.cu:1739).  The row chunk `R` is halved until the q8_1 activations fit
  (gemm.cu:1740-1742).
- `tc_x_` (the FP32 route's activation slice): the FP32 activations `xf` (gemm.cu:1756-1757, 1761); grown with
  `grow_tc`, a failure declining (gemm.cu:1757).
- `mmq_buf_` (the path's **own** allocation, the only new VRAM): the identity `ids` table + the `bounds` pair,
  `up((4096 + ids_pad())*4) + 256` = 18432 + 256 = **18688 B ~ 18 KiB a card** (gemm.cu:1744-1745) - the PR's "18 KiB
  a card".  `mmq_buf_ == nullptr` -> `cudaMalloc`, on failure `mmq_failed_ = true` and decline (gemm.cu:1745-1750).
- Per chunk: `f16_to_f32` (activations -> FP32 in `tc_x_`), `mmq::quantize` (-> q8_1 in `scratch_`), a bounds write,
  `mmq::Context::run` (gemm.cu:1772-1792).

### 2.6 Failure fallback

| failure | behaviour | line |
|---|---|---|
| `cudaMalloc(mmq_buf_)` fails | `mmq_failed_ = true`, return false -> FP16 route | gemm.cu:1745-1750 |
| scratch too small for the blocks + q8_1 | return false -> FP16 | gemm.cu:1739 |
| `R` halves below `kMinT` | return false -> FP16 | gemm.cu:1742 |
| `grow_tc(tc_x_)` fails | return false -> FP16 | gemm.cu:1757 |
| one-copy planes' shape != (N, K) | return false -> FP16 | gemm.cu:1766 |
| a launch / execution error (`cudaGetLastError`) | **print + `std::exit(1)`** | gemm.cu:1793-1794 |

Every allocation / sizing / shape failure falls back to the FP16 route.  The last one does **not**: a CUDA error after
the launches ends the engine rather than falling back.  (The HIP `native_mmq` has no such final check - it returns
true unconditionally after its loop.  Flagged under open questions.)

### 2.7 Difference from the HIP twin (`native_mmq`, gemm.cu:1618)

The HIP path is broader: it gates on `K <= 8192 && K % 256 == 0 && mmq::fits` only - no `type == 8`, no `N % 128`, no
`T >= 256`, no `cc == 61` - and keeps its FP32 activations in `scratch_` (`xf = scratch_`) with q8_1 in `mmq_buf_`.
The sm_61 path is narrower (Q8_0, whole tiles, T >= 256, cc 6.1), rebuilds one-copy blocks in `scratch_`, and adds the
exit-on-error check.  This is the "only HIP already routes them through MMQ" the manager's finding refers to.

## 3. The exclusion knob (added) - `SAGUARO_SM61_DENSE_MMQ_SKIP` / `SAGUARO_PREFILL_MMQ_SKIP`

**What**: a comma-separated list of tensor classes that stay on the FP16 route instead of the prompt's int8 MMQ - the
review's KL arms.  `SAGUARO_SM61_DENSE_MMQ_SKIP` is read by `native_mmq_sm61` (gemm.cu:1720-1730);
`SAGUARO_PREFILL_MMQ_SKIP` by the HIP `native_mmq` (gemm.cu:1627-1637), so mortar tests the existing HIP behaviour the
same way.  **Default (empty): nothing skipped** - `mmq_dense_skipped` returns false and every eligible Q8_0 dense
projection takes the MMQ exactly as before, so behaviour is unchanged.

**Logging**: the engine names the list once, when the MMQ first runs
("prefill gemm: SAGUARO_SM61_DENSE_MMQ_SKIP: the <list> classes stay on the FP16 route; ...", gemm.cu:1726-1727 /
1633-1634), beside the PR's existing "the Q8_0 dense projections read the prompt through the int8 MMQ" line
(gemm.cu:1753-1754).

**The rule** is header-only - `engines/qfn/include/strata/prefill/mmq_dense_skip.hpp` (`mmq_dense_role`,
`mmq_dense_skipped`) - so a plain C++ compiler tests it with no GPU or engine.  A class is:
- a tensor **role** - the name's component before `.weight` (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv`,
  `attn_gate`, `ssm_out`, `ssm_beta`, `ssm_alpha`, `ffn_*_shexp`, `hc_*`);
- a **merged GGUF tensor** the engine splits into views (`weights.cpp:519-522`): `attn_qkv_gate` -> `attn_qkv` +
  `attn_gate`, `ssm_beta_alpha` -> `ssm_beta` + `ssm_alpha`, `hc_attn_down_inject` -> `hc_attn_down` + `hc_attn_inject`,
  `hc_ffn_down_inject` -> `hc_ffn_down` + `hc_ffn_inject`;
- a **group word**: a role prefix (`attn` / `ssm` / `hc` / `ffn` match every role under them) and `shexp` (the three
  `ffn_*_shexp`).

Matching is on the **whole role**, so `attn_q` never catches `attn_qkv` (the naive-substring trap).  The four classes
the plan names are all covered: `attn_q`, `attn_k` (exact), `attn_qkv_gate` (-> `attn_qkv` + `attn_gate`),
`ssm_beta_alpha` (-> `ssm_beta` + `ssm_alpha`).

**Threading**: `Gemm::native` gained a trailing `const char* tensor_name = nullptr` (gemm.hpp:69-70); `native_proj`
passes `name.c_str()` (prefill.cpp:3145); `native()` forwards it to both MMQ routes (gemm.cu:1875, 1878) and through
the `unpad_x` recursion (gemm.cu:1867).  The MTP drafter (prefill.cpp:2274) and the PLE key (prefill.cpp:4305) keep the
default `nullptr` - never skipped, their behaviour unchanged.

**Registered**: `serve/env_switches.py` (regenerated - both names), `docs/SETTINGS.md` (a row after
`SAGUARO_SM61_DENSE_MMQ`), `tools/test_repeatable_switches.py` (both in `NEUTRAL`, like the PR's
`SAGUARO_SM61_DENSE_MMQ`), `engines/qfn/CMakeLists.txt` (`mmq_dense_skip_test`, header-only no-GPU, beside
`gemm_autotune_test`).

**Test**: `engines/qfn/tests/prefill/mmq_dense_skip_test.cpp` - the role extraction, the empty default, exact/merged/
group matching, the `attn_q`-vs-`attn_qkv` trap, the manager's exact arm list with and without spaces, trailing
commas, non-tensor names.  Compiles and passes with `g++ -std=c++17 -Wall -Wextra` (no warnings).

## 4. The card check for the manager (exact commands; no GPU was run here)

Placeholders the manager fills in: `<BF16_QWEN4_DIR>` (Qwen/Qwen4-35B-A3B BF16 safetensors, ~70 GB, on the CPU box
that holds them - mangonel), `<REF_DIR>` (the reference output), `<P40_CFG_Q4>` / `<P40_CFG_Q6>` (Paul's P40 **GPU 1**
server configs for UD-Q4_K_XL / UD-Q6_K, `"gpu": [1]`), `<HIP_CFG_Q4>` / `<HIP_CFG_Q6>` (mortar's configs,
`"backend": "hip"`), and `<RUN_*>` / `<SPD_*>` output directories.

**Prerequisites.**  P40: a pre-sm_75 CUDA build of the Qwen4 engine with native experts + MMQ (the standard P40 build -
`SAGUARO_PRE75_BUILD` and the `SAGUARO_PREFILL_MMQ` compile-def via `SAGUARO_NATIVE_EXPERTS`).  mortar: a HIP build
with `-DSAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON`.  `tools/qfn/kl.py` + `tools/qfn/bf16_ref.py` are in this
branch (the `saguaro/q1-bf16-kl-harness` merge, step 4a).

### A. The BF16 reference - once, CPU, no GPU (on the box holding the ~70 GB checkpoint)

```
python3 tools/qfn/bf16_ref.py --model <BF16_QWEN4_DIR> --out <REF_DIR> --set tools/qfn/kl-set-qwen4-depths.json --dry-run   # the plan + the model check, touches nothing
python3 tools/qfn/bf16_ref.py --model <BF16_QWEN4_DIR> --out <REF_DIR> --set tools/qfn/kl-set-qwen4-depths.json
```

3 prompts - `yaml-8k` / `code-cpp-32k` / `prose-ops-128k` at exactly 8192 / 32768 / 131072 tokens, 172032 tokens,
3090 scored positions (`tools/qfn/kl-set-qwen4-depths.json`, derived from the frozen `kl-set-qwen4.json` by
`tools/qfn/make_kl_depths.py` - the 8K/32K/128K the plan places the KL arms at; the frozen set's 6 prompts of
~9.5K-29K stay for the per-document detail the plan does not ask for).  Probe the runtime first with
`--only yaml-8k --cap 64` (the 128K prompt's CPU forward is the long pole); `--dtype fp32` gives a
higher-precision reference.  Writes a `kl.py` reference directory
(`logpos.tsv`, `first.<k>`, `meta.json` with `bf16_reference: true`).

### B. P40 (GPU 1) KL arms - per quant Q in {UD-Q4_K_XL: `<P40_CFG_Q4>`, UD-Q6_K: `<P40_CFG_Q6>`}

```
python3 tools/qfn/kl.py run --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <RUN_Q>_off  --env SAGUARO_SM61_DENSE_MMQ=0
python3 tools/qfn/kl.py run --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <RUN_Q>_on   --env SAGUARO_SM61_DENSE_MMQ=1
python3 tools/qfn/kl.py run --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <RUN_Q>_skip --env SAGUARO_SM61_DENSE_MMQ=1 --env SAGUARO_SM61_DENSE_MMQ_SKIP=ssm_beta_alpha,attn_k,attn_q,attn_qkv_gate
python3 tools/qfn/kl.py compare <REF_DIR> <RUN_Q>_off <RUN_Q>_on <RUN_Q>_skip --prompts
```

The 128K prompt needs the engine's context >= 131072 (the read-speed arm's 131072 depth asks the same of the
config).  `compare` prints, per arm and per prompt + `ALL`, ranked by closeness to BF16: **mean KL** (`KL mean`),
**KL p99**, **KL p99.9**, **KL max**, **top-1** and **flips** (the top-1 change rate = `flips`/`pos` = 1 - top1),
confident top-1, PPL/dPPL and the first-token KL; the BF16 ranking line carries `p99.9` beside `p99`, and
`compare --json` writes `kl_p999` in every summary.  Confirm the arm from `<RUN_Q>_on/engine.log`: the skip line
("SAGUARO_SM61_DENSE_MMQ_SKIP: ... stay on the FP16 route") and the MMQ-on line ("the Q8_0 dense projections read the
prompt through the int8 MMQ").  Note the skip arm's effective exclusions on Qwen4 are `attn_k`, `attn_q`,
`attn_qkv_gate` - `ssm_beta_alpha` and the `hc_*` classes never reach either MMQ route (open question 3).

### C. P40 read speed - 8K/32K/128K, per arm (`speed.py` inherits the shell env; set the arm per invocation)

```
SAGUARO_SM61_DENSE_MMQ=0 python3 tools/qfn/speed.py --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4.json --out <SPD_Q>_off.json  --depths 8192,32768,131072 --repeat 2
SAGUARO_SM61_DENSE_MMQ=1 python3 tools/qfn/speed.py --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4.json --out <SPD_Q>_on.json   --depths 8192,32768,131072 --repeat 2
SAGUARO_SM61_DENSE_MMQ=1 SAGUARO_SM61_DENSE_MMQ_SKIP=ssm_beta_alpha,attn_k,attn_q,attn_qkv_gate python3 tools/qfn/speed.py --config <P40_CFG_Q> --set tools/qfn/kl-set-qwen4.json --out <SPD_Q>_skip.json --depths 8192,32768,131072 --repeat 2
```

`speed.py` reports prompt-read tok/s and time-to-first-token per depth (8192 / 32768 / 131072 = 8K / 32K / 128K) - the
PR's "+13-15 %" is this reading.  (It samples VRAM with `nvidia-smi`; that is the manager's box, not run here.)

### D. mortar's HIP path - the same three arms (runtime enable `SAGUARO_DENSE_MMQ`, skip `SAGUARO_PREFILL_MMQ_SKIP`)

```
python3 tools/qfn/kl.py run --config <HIP_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <HRUN_Q>_off  --env SAGUARO_DENSE_MMQ=0
python3 tools/qfn/kl.py run --config <HIP_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <HRUN_Q>_on   --env SAGUARO_DENSE_MMQ=1
python3 tools/qfn/kl.py run --config <HIP_CFG_Q> --set tools/qfn/kl-set-qwen4-depths.json --out <HRUN_Q>_skip --env SAGUARO_DENSE_MMQ=1 --env SAGUARO_PREFILL_MMQ_SKIP=ssm_beta_alpha,attn_k,attn_q,attn_qkv_gate
python3 tools/qfn/kl.py compare <REF_DIR> <HRUN_Q>_off <HRUN_Q>_on <HRUN_Q>_skip --prompts
```

(and the speed arms analogously: `SAGUARO_DENSE_MMQ=0` / `=1` / `=1` + `SAGUARO_PREFILL_MMQ_SKIP=...` before each
`speed.py` call.)  Note the plan's "SAGUARO_PREFILL_MMQ on/off" is the compile-time build option; the HIP **dense**
MMQ's runtime enable is `SAGUARO_DENSE_MMQ` (gemm.cu:1623) - `SAGUARO_PREFILL_MMQ` at runtime (prefill.cpp:1435)
gates the *routed-expert* MMQ, a different path.  The commands use the dense one, which is what PR #24 mirrors.

**Metric mapping**: mean KL -> `KL mean`; 99.9th-percentile KL -> `KL p99.9` (the table's column, the BF16
ranking's `p99.9`, and `kl_p999` in `compare --json`); top-1 change rate -> `flips`/`pos` (= 1 - `top1`); read
speed -> `speed.py` prompt-read tok/s.

## 5. CPU tests run and their results

Run one at a time, CPU only (system `python3` 3.13; the venv python hung on startup, so it was not used).  All six
tests the PR names pass, plus the SKIP test added here:

| test | result |
|---|---|
| `python3 tools/gen_env_switch_table.py --check` | **pass** (exit 0; `serve/env_switches.py` is what the scan gives, with the two new names) |
| `python3 -m unittest tools.test_repeatable_switches -v` | **pass** (5/5; the two new names classified `NEUTRAL`) |
| `python3 -m unittest tools.test_engine_env_names -v` | **pass** (8/8) |
| `python3 -m unittest tools.test_settings_doc -v` | **pass** (5/5; the new `docs/SETTINGS.md` row is consistent) |
| `python3 tools/check_hip_compat.py` | **pass** (exit 0; every CUDA name the HIP build compiles is mapped) |
| `python3 tools/check_pre75.py` | **pass** (exit 0; 185 Pascal-tier sources - every sm_70+ intrinsic guarded, no raw `__dp4a` in the sm_60 pass) |
| `g++ -std=c++17 -Wall -Wextra -I engines/qfn/include engines/qfn/tests/prefill/mmq_dense_skip_test.cpp` + run | **pass** (all cases; no warnings) - the SKIP rule, off-card |

`tools/qfn/kl.py` and `tools/qfn/bf16_ref.py` (the merged harness) were syntax-checked (`py_compile` clean;
`bf16_ref.py --help` parses).  The `gen_env_switch_table` scan takes ~46 s here (the box is busy); each test was given
a generous timeout.

`serve/test_legacy_env_warn.py` was **not** run (the plan names the six above; it checks the same `env_switches.py`
currency that `--check` already confirmed).

The fix pass (REVIEW-RESULT's F1/F2, commits `acbc64ef37` / `18f794a8bd`) added CPU-only verifications of its own -
`py_compile`, `summary()`'s percentiles, a synthetic reference + runs through `kl.py compare`, an independent
re-derivation of the depth set with `kl.cuts`, and both harness tools' `--dry-run` over the new set; FIX-REPORT.md
maps each finding to its fix.

## What changed - files

Step 3 (commit `5bef960aed`):
- `engines/qfn/include/strata/prefill/mmq_dense_skip.hpp` (new) - the header-only class-exclusion rule.
- `engines/qfn/include/strata/prefill/gemm.hpp` - `native()` + `native_mmq`/`native_mmq_sm61` gain `tensor_name`.
- `engines/qfn/src/prefill/gemm.cu` - the include; the skip check + one-time log in both MMQ routes; `native()`
  forwards the name (and through the `unpad_x` recursion).
- `engines/qfn/src/prefill/prefill.cpp` - `native_proj` passes `name.c_str()`.
- `engines/qfn/tests/prefill/mmq_dense_skip_test.cpp` (new) + `engines/qfn/CMakeLists.txt` (its target).
- `serve/env_switches.py` (regenerated), `docs/SETTINGS.md` (a row), `tools/test_repeatable_switches.py` (NEUTRAL x2).

Step 4a (commit `2d181da86d`, the merge): `tools/qfn/bf16_ref.py` (new), `tools/qfn/kl.py`, `FIX-REPORT.md`,
`REPORT-bf16-kl-harness.md` (from `saguaro/q1-bf16-kl-harness`).

## Rules checked

- **No GPU run**: no CUDA/HIP test binary, no engine, no `nvidia-smi`.  Only CPU tools (the six named scans/tests,
  `py_compile`) and a `g++`-compiled host test.  (`nvidia-smi` is on PATH; it was never invoked.  `speed.py`/`kl.py
  run`/the engine are the manager's - listed below.)
- **Stayed inside the worktree**: relative paths only; nothing read, listed or written outside it (no `/tmp`, no
  `/opt/llm` except the venv python path allowed for Python, no other `/data/llm` folder).  Temp files
  (`scratch/skip_smoke.cpp`, `scratch/skip_dbg.cpp`, the compiled binaries, `scratch/pr24-committed.diff`) are under
  `scratch/`, which is gitignored.
- **`serve/qfn_engine.py` not touched by hand**: the SKIP knob is C++ (`gemm.cu`) plus the *generated*
  `serve/env_switches.py` (via `tools/gen_env_switch_table.py`); no Python engine change was needed.  (The rule's
  `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` do not exist in this worktree, and
  `serve/qfn_engine.py` here states "This file is the source: edit it directly" - it was not edited.)
- **Commits**: one per step that changes files (`5bef960aed` step 3, `2d181da86d` the step-4a merge, this one the
  report); `git add` named only the files changed (never `-A`); no `Co-Authored-By` / `Claude-Session` /
  `Assisted-by` lines in any commit I wrote.  Steps 1-2 changed no files (verification/analysis), so they carry no
  commit of their own.
- **No sub-agents** (every step done directly); **no `cd`**, **no `git stash`**, **no `pkill -f` / `pgrep -f`**.
- **Only the plan's test modules, one at a time**: the six the PR names + the SKIP test added here (step 5).
- **Unattended**: no question was asked; every step was decided and carried through to the committed report.

## GPU work left to the manager (not run here)

1. **The item-4 card check**: the BF16 reference (A), the P40 KL arms + compare (B), the P40 read-speed arms (C),
   mortar's HIP arms (D) - for UD-Q4_K_XL and UD-Q6_K.  The KL arms run the depth set
   (`tools/qfn/kl-set-qwen4-depths.json`): the engine's context must be >= 131072 for the 128K prompt, and the
   reference's 128K CPU forward is the long pole (probe with `--only yaml-8k --cap 64` first).  The plan's
   99.9th-percentile metric is in place (`KL p99.9` / `kl_p999`, fix pass F1) - the KL arms can run as-is.
2. **A CUDA / HIP build** of the engine to compile-verify `gemm.cu` (no `nvcc`/`hipcc` in this worktree, so the C++
   changes are verified by reading, the host header's `g++` compile, and the `check_pre75` / `check_hip_compat` source
   scans - not by a full build).
3. The PR's own "not tested" list: other models (Qwen3.8-Flash-Next shares the engine), a mixed pair of cards, images,
   and a P100 (which keeps the FP16 route).

## Open questions

1. **99.9th-percentile KL - done (fix pass, `acbc64ef37`)**: `summary()` now carries `kl_p999` beside `kl_p99`
   (`s[int(0.999 * (len(s) - 1))]`, the same index rule as p99); `compare`'s table has the `KL p99.9` column, the BF16
   ranking prints `p99.9` beside `p99`, and `--json` carries `kl_p999` in every summary - the plan's per-arm metric is
   in place before the KL arms run.
2. **"8K/32K/128K" vs the frozen KL set - done (fix pass, `18f794a8bd`)**: `tools/qfn/kl-set-qwen4-depths.json`
   (generator `tools/qfn/make_kl_depths.py`, derived from the frozen set alone - no tokenizer, no engine):
   `yaml-8k` / `code-cpp-32k` / `prose-ops-128k` at exactly 8192 / 32768 / 131072 tokens, the tails and scored windows
   the frozen prompts' (1030 each, <= short_read 1038, the engine's split unchanged); §4's KL arms now run it.  The
   128K prompt needs the engine's context >= 131072 - the read-speed arm's 131072 depth asks the same.  "8K/32K/128K"
   still maps to `speed.py --depths 8192,32768,131072` for the read-speed arms (§4C, the frozen set is its token
   source).  The frozen set stays for the per-document detail the plan does not ask for.
3. **`ssm_beta_alpha` and the `hc_*` classes are no-ops on the Qwen4 prompt path**: `ssm_beta`/`ssm_alpha` run through
   `bf16_proj` -> `Gemm::bf16` (prefill.cpp:4451/4453), not the MMQ route, and the `hc_*` projections run through
   `bf16_proj` -> `Gemm::bf16` too (prefill.cpp:3170-3175, the `hc_q8_to_bf16` expansion), never through
   `Gemm::native`, so they never reach either MMQ route (REVIEW-RESULT D2).  The arm's effective exclusions on Qwen4
   are `attn_k`, `attn_q`, `attn_qkv_gate` (-> `attn_qkv` + `attn_gate`).  The knob still recognises
   `ssm_beta_alpha` and `hc_*` (harmless where nothing reaches MMQ; the mapping is tested).  Confirm this is what the
   manager intends, or whether the GDN-gate Q8_0 rows (read by `gdn_ab_multi_q8`, a different path) are also meant to
   be excluded.
4. **`native_mmq_sm61` ends the engine on a launch error** (gemm.cu:1793-1794, `std::exit(1)`) rather than falling
   back to FP16, unlike its allocation/sizing/shape failures - and unlike the HIP `native_mmq`, which has no final
   check.  Intended (a wrong int8 product should not pass silently) or should it fall back?
5. **Class-name vocabulary**: the merged-vs-split naming (`attn_qkv_gate` vs `attn_qkv`+`attn_gate`) and the group
   words (`attn`/`ssm`/`hc`/`ffn`/`shexp`) are this review's choice; confirm they match what the manager types.