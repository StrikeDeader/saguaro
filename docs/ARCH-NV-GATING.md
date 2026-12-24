# ARCH-NV-GATING - the NVIDIA per-architecture kernel gating audit

The audit PLAN-arch-nv-gating.md asked for, per the design doc's section 3 items 3-5 (DESIGN-per-arch-kernels.md -
see open question 1 at the bottom: that file is not in the tree and not in any branch's history, so the plan's
four numbered items are the specification this audit works from).  Scope: the QFN engine (engines/qfn, the engine
offered on compute capability 6.0) and src/ds4 (saguaro-ds4, refused below 6.1).  Method: a source audit (every
`__CUDA_ARCH__` guard and every compute-capability read of both engines, read as each card's pass sees it),
`tools/check_pre75.py` (the static build gate: no nvcc on this box), and the pure CPU tests
(src/core/nv_defaults_test.cpp, src/core/sm75_series_test.cpp, and the new src/kernels/arch_kernel_map_test.cpp
of step 4).  No card was touched; every GPU check owed is listed at the bottom and in REPORT-arch-nv-gating.md.

The compute capability of a card is written cc = major * 10 + minor (60, 61, 70, 75, 80, 86, 89, 120, ...), the
engine's own idiom (native_mmvq.cu's `il_cc`, gemm.cu's `current_cc`).  `SAGUARO_EMULATE_CC` (core/emulate.hpp)
makes a host-side query answer as another card; the gates below that read it say so where they do.

## 1. sm_60 (Tesla P100, Pascal GP100) - plan item 1

### 1.1 What GP100 has and lacks

No `__dp4a` (6.1+), no tensor cores, no `__nanosleep` (7.0+), 48 KB of shared memory per block with no opt-in
above it.  Two things the engine's kernels rely on are therefore compiled per architecture:

* the byte-wise int8 dot: `STRATA_DP4A` (include/saguaro_qfn/kernels/dp4a.hpp:27-43) - on `__CUDA_ARCH__ < 610` the
  bit-exact four-`vmad` form `strata_dp4a` (dp4a.hpp:28-39, ~2.2x faster in isolation on a P100; pinned
  bit-for-bit against the byte-wise form by tests/dp4a_sm60_test.cu - dp4a.hpp:12's cite of
  tools/sm60_dp4a_check.cu is a path this tree does not carry), on every newer pass `__dp4a` itself;
* the doorbell pause: `strata_spin_pause` (dp4a.hpp:48-55) spins below 7.0.

`tools/check_pre75.py` reads engines/qfn a second time with `__CUDA_ARCH__ = 600`, where a raw `__dp4a` is an
offender: the tree is clean (184 sources, rc 0 - every dp4a a Pascal pass compiles goes through `STRATA_DP4A`).

### 1.2 Every dp4a call reachable at cc 6.0, and where it is routed

All of them run `strata_dp4a` (the vmad form) on a P100 - none is refused, none is a raw `__dp4a`:

| site | kernel family (path) | routing on cc 6.0 |
|---|---|---|
| iq_kernels.cu:88 (`ggml_cuda_dp4a`), 105 call sites in the `vec_dot_*_q8_1` chains (:91-:760), plus :573, :1427 | the i-quant decode dots: `mmvq_multi_kernel` (the STAGE_GRID staged kernels, :3593 ff) and the grouped expert kernels (`native_expert_grouped`) | `STRATA_DP4A` -> vmad; the staged tables and the rows-a-warp table are the sm_60's own (kIlRows_60 below; SAGUARO_IQ_STAGE_GRID on by default, iq_kernels.cu:3516-3520) |
| native_mmvq.cu (39 sites: :207-:3134) | the Q8_0 / K-quant packed and interleaved (IL) decode kernels | `STRATA_DP4A` -> vmad; the IL kernels run on cc 6.0 with their own measured table (kIlRows_60, native_mmvq.cu:3445-3450, SAGUARO_SM60_TABLE on by default, :3698) - its comment records the vmad cost ("Pascal has no dp4a ... compute-bound and more rows a warp win 15-35%") |
| q8_sm60.cuh:68-71 | the Q8_0 decode GEMV written for GP100 | `STRATA_DP4A` -> vmad, in the layout measured for the die (220-270 GB/s against the packed kernel's 137-160, q8_sm60.cuh:6-10); SAGUARO_Q8_SM60 on by default on a Pascal card since PA9 (native_mmvq.cu:1982 `q8_sm60_on`, mtp.cpp:100 `mtp_q8_sm60`) |
| s2_expert_grouped.cu:105-106, :301, :321, :427, :851-852 | the Q2_0 blob grouped expert (the MTP drafter's decode) | `STRATA_DP4A` -> vmad |
| dflash2.cu:327-330, :391-394, :397-400 | the dflash2 speculative decode's expert GEMV | `STRATA_DP4A` -> vmad |
| s2_gemv_q8.cu (the one `__dp4a` mention is a comment, :11; the kernel dequantizes per element) | the S2 GEMV on Q8_0 activations | no dp4a on any pass (the correctness version, s2_gemv_q8.cuh's header :12-16) |
| dp4a_mmq.hpp:70-75 + dp4a_mmq.cu:241-252 | the prompt path's routed experts (SAGUARO_MMQ_DP4A) | `STRATA_DP4A` -> vmad on 6.0, native on 6.1+; OPT-IN and KL-bounded (dp4a_mmq.hpp:14: it changes greedy tokens), so it is not in any defaults table |

src/ds4 refuses cc 6.0 outright (saguaro.py:613 `DS4_MIN_CC = 61`, :677 `DS4_GGUF_MIN_CC = 61`; the root
CMakeLists.txt:1051-1058 comment: "6.0 has no DP4A and stays refused"), so its raw `__dp4a` sites
(ds4_gguf.cu:468-478, :607-614; ds4_iq.cu:512-526; ds4_q6k_mmv.hpp:71-81) are unreachable at 6.0 by design and
run native dp4a from 6.1 up.

### 1.3 The sm_60 routes that are NOT dp4a (on by default on a P100)

* `SAGUARO_HGEMM_SM60` (gemm.cu:1102-1121): the dense FP16 GEMMs as cuBLAS FP16-compute (HFMA2 at twice the
  FP32 rate) over K chunks; on by default on compute capability 6.0.
* `SAGUARO_SELECT_SM60` (qsa_select.cu:977 ff, :2342-2380): the QSA block scorer on HFMA2; on by default on
  compute capability 6.0.
* `SAGUARO_PATTN_SM60` (the prompt attention's sm_6x kernels, bit for bit the decode path's): a row of the
  sm_60 defaults table (nv_defaults.cpp:67).
* `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60`: the Q8_0 decode GEMV above (q8_sm60.cuh).
* `SAGUARO_SM60_TABLE`: the IL decode kernels with kIlRows_60 (native_mmvq.cu:3445-3450, :3698).

The nv_defaults sm_60 table (nv_defaults.cpp:56-68, off with SAGUARO_SM60_PERF=0) holds the eight switches that
are exact (bitwise) and were measured faster on a P100 (148-nv: the stack +17.8%, 8/8, identity gate identical).
The routes above are NOT table rows by the table's own rule (nv_defaults.cpp:3-7: a switch is in a table only
when its token ids equal the default's): the two HFMA2 routes and the Q8_0 Pascal kernel change bits (float
rounding only - q8_sm60.cuh:18-19, gemm.cu:1102 ff) and carry their own per-architecture defaults instead
("on by default on compute capability 6.0", read from the device, not from the env table), and the IL kernels are
bitwise native_mmvq's but gate themselves the same way (il_arch_ok, native_mmvq.cu:3702-3715).  No row was added
to either sm_60 table by this audit: a table row is a measured-on-a-card fact, and this run had no card.

### 1.4 The plan's "FP16 half2 dot" question (open question 2)

Item 1 of the plan reads: every staged/grouped decode kernel must use the FP16 half2 dot (q8_sm60.cuh), never
emulated dp4a.  As the tree stands, q8_sm60.cuh - the kernel the plan names - itself dots through `STRATA_DP4A`
(q8_sm60.cuh:68-71: "the dot of 4 ints is STRATA_DP4A (vmad on sm_60)"), and every int8 decode dot above is the
bit-exact vmad form.  A half2 (HFMA2) dot of the int8 codes would round (an int8 x int8 product reaches 16129,
past FP16's 11-bit mantissa; the accumulation rounds too), so it is a numerics change to kernels whose contract
is "the int8 dots are exact" (q8_sm60.cuh:18-19), on the engine's decode path - the design doc that would carry
the KL/greedy gate for it is not in the tree (open question 1), and no card or nvcc is on this box to write and
check a replacement kernel.  What the tree does carry is the routing this audit verified: the Q8_0 decode on a
dedicated GP100 kernel (q8_sm60.cuh), the GEMM / scorer / prompt-attention on HFMA2, and the IL decode on its
measured vmad-tuned table.  Changing any of those dots to half2 is a design decision for the manager with the
doc and a P100 in hand; nothing was changed here.

## 2. sm_61 (Tesla P40 / P4, Pascal GP102) - context for item 1

cc 6.1 has native `__dp4a`, so every site above runs the instruction itself; the engine's second-class Pascal
tier (root CMakeLists.txt:1051-1058).  Its defaults table (nv_defaults.cpp:69-87, SAGUARO_SM61_DEFAULTS=0 turns
it off) holds the two measured rows (SAGUARO_PATTN_SM60, SAGUARO_DENSE_F32); the IL kernels run with kIlRows_61
(native_mmvq.cu:3455-3467), and Q8_0 IL ships default OFF on sm_61 for 1.3.6 (the p40-nonfinite-136 blocker,
native_mmvq.cu:3563-3581 - SAGUARO_SM61_Q8IL=1 opts it in).  check_pre75.py reads src/ds4, saguaro-ling and
saguaro-ik2 at 610: clean.

## 3. sm_70 (Tesla V100, Volta) - plan item 2

Volta has FP16 tensor cores (the m8n8k4 / wmma 16x16x16 shapes) and no INT8 tensor cores (those arrive with
Turing, 7.5), no m16n8k8/m16n8k16, no cp.async, no TF32/BF16.  The audit below lists every INT8 mma and every
FP16 mma path of the two engines and its gate; no gate was wrong, so none was changed.

### 3.1 Every INT8 mma / int8 tensor-core path, and its gate (all >= 7.5)

| path | instruction | compile gate | host gate | verdict |
|---|---|---|---|---|
| moe_fused.cu `expert_kernel` (the Q2_0 pack's fused prompt experts, SAGUARO_PF_FUSED) | m16n8k32 s8 (:194-197) on 80+; the same tile as four m8n8k16 s8 (:208-224) on 75-79 | `__CUDA_ARCH__ >= 750` (:181, :198, :230) | moe_fused.cu:645-660: `d.cc < 75` -> off; 75-79 also needs SAGUARO_PF_FUSED_SM75=1; the loaded image's ptxVersion must be >= 75 (80 on an 80+ card) | OK (>= 7.5) |
| moe_fused_iq.cu `native_kernel` (the i-quant pack's fused prompt experts) | the same pair of shapes (:196-208, :225-240) | `__CUDA_ARCH__ >= 750` (:186, :217) | moe_fused_iq.cu:1542: `major < 8 && !(major == 7 && minor == 5 && SAGUARO_PF_FUSED_SM75=1)` -> off; :1427 ptxVersion >= 75 | OK (>= 7.5) |
| qsa_prompt_attn.cu `prompt_attn_i8v3_kernel` (opt-in SAGUARO_PROMPT_ATTN_IMMA=1) | m16n8k32 s8 / u8 s8 (:1343, :1354) | `STRATA_PA_SM80`: `__CUDA_ARCH__ >= 800`, `__trap()` below (:53-59, :1340-1341, :1351-1352) | qsa_prompt_attn.cu:2740: `g_pa_imma == 1 && !turing` (80+ only) + the image check :2745-2763 | OK (>= 8.0; m16n8k32 s8/u8 is an 8.0 instruction, so the gate is exact, not merely safe) |
| ds4_kernels.cu `index_score_tc_kernel` (the indexer's scores, opt-in SAGUARO_DS4_INDEX_TC / _SM75) | m16n8k32 s8 (:1555-1558) on 80+; four m8n8k16 s8 (:1560 ff) on 75-79 | `__CUDA_ARCH__ >= 750` (:1338) | ds4_kernels.cu:4783: `(major >= 8 && tc_ok) \|\| (is75 && tc75 > 0)`, is75 = 7.5+ | OK (>= 7.5) |

The AMD side's int8 tensor-core paths (ds4's DS4_INDEX_WMMA v_wmma_i32_16x16x16_iu8, ds4_kernels.cu:1322-1329;
the gfx11/gfx12 WMMA scorers) are HIP-only and outside this audit's NVIDIA scope.  No other int8 mma exists in
either engine (a sweep of `mma.sync ... s8` over both trees returns exactly the four rows above).

### 3.2 Every FP16 mma path, and its gate (Volta-class: available from 7.0)

| path | instruction | compile gate | host gate | verdict |
|---|---|---|---|---|
| qsa_prompt_attn.cu `prompt_attn_v70_kernel` (the plan's qsa_prompt_attn_batch on Volta) | m8n8k4 f16 (:1751) - the one FP16 mma shape sm_70 has | `__CUDA_ARCH__ >= 700 && < 750` (:1740) | qsa_prompt_attn.cu:2671-2672, :2711, :2720, :2769: cc < 70 -> the FP32 kernel; 70-74 -> launch70 | OK (on at 7.0) |
| qsa_prompt_attn.cu `mma16816` (the v1/v2 kernels' product) | m16n8k16 f16 on 80+; two m16n8k8 f16 on 75-79 (:66-82) | `__trap()` below 750 (:67-68) | the v1/v2 launches never run below 75 (70-74 take launch70 above) | OK (m16n8k8 is a 7.5 instruction) |
| iq_kernels.cu `gemm_iq_f16_grouped_kernel` / `gemm_iq_f16_w2_kernel` (nvcuda::wmma f16 grouped prompt experts) | wmma 16x16x16 f16 | `__CUDA_ARCH__ >= 700` (:6278, :6493) | iq_kernels.cu:6613-6617: `major < 7` -> false | OK (on at 7.0) |
| gdn_chunk.cu `gdn_chunk_wmma_kernel` (the chunked GDN recurrence) | wmma 16x16x16 f16 | `__CUDA_ARCH__ >= 700` (:252) | gdn_chunk.hpp:98-103 `gdn_chunk_path_of`: `cc != 70` -> 0 ("the measured tier, and the wmma instruction gate"); gdn_chunk.cu:629 `wmma_ok = cc == 70` | OK - V100-only by measurement, not a wrong gate: sm_75 has its own path (gdn_chunk_sm75.cuh, SAGUARO_GDN_CHUNKED_SM75=1) and 80+ keeps the recurrence |
| ds4_iq.cu `set_tc_kernel` / ds4_gguf.cu `mx_set_tc_kernel` (the prompt expert sets, wmma f16) | wmma 16x16x16 f16 | `__trap()` below 700 (ds4_iq.cu:1240-1241, ds4_gguf.cu:1012-1013) | tc_ok: ds4_iq.cu:1684-1710 / ds4_gguf.cu:1384-1407, CUDA `major >= 7` | OK (on at 7.0) |
| ds4_kernels.cu `sparse_attn_v7_kernel` / `sparse_attn_v7t4_kernel` (the prompt attention's FP16 tensor cores) | wmma f16 | `__CUDA_ARCH__ >= 700` (:4963, :5197) | attn_v7_now :5426-5447 / attn_v7t4_now :5450-5471: `p.major == 7` (v7t4 also SAGUARO_DS4_ATTN_V7_T4=1) | OK (7.x; 80+ takes sparse_attn_mma_kernel, section 5) |
| qsa_select.cu `block_scores_sm75_kernel` (the FP16 hi/lo block scorer) | m16n8k8 f16 (:389 ff) | `__CUDA_ARCH__ >= 750` (:419, :428) | qsa_select.cu:2383-2404: opt-in SAGUARO_SELECT_SM75=1, below sm_75 -> "not used" | OK (m16n8k8 f16 is a 7.5 instruction; not an sm_70 path by instruction, correctly not offered there) |

`SAGUARO_EMULATE_CC` counts in the host gates that read it through strata::cc_major_of / cc_minor_of
(moe_fused.cu:649, moe_fused_iq.cu:1537-1539, qsa_prompt_attn.cu:2668); the compile-time gates are per build
pass and emulation cannot move them (the image checks above are the backstop).

### 3.3 The sm_70 table

The plan's "add an sm_70 table if none exists (with the shared decode family)": one exists and is wired.
`kIlRows_70` (native_mmvq.cu:3436-3441) - the interleaved decode kernels' rows-a-warp table, read off
mmvq_il_parity --bench on a V100-SXM2-32GB (PR 1401, the same 3% rule) - carries the shared decode family's four
types (IQ4_XS 23, Q4_K 12, Q5_K 13, Q6_K 14, exactly kIlRowsShared's set, :3421-3426), is registered in kIlArch
(:3587), and sm_70 cards take it by default: il_arch_ok allows `(major == 7 && minor == 0 && sm70_opt_in())`
(:3711), SAGUARO_SM70_TABLE unset or != 0 (:3693, on by default since K1; =0 keeps native_mmvq's kernels).  No
row was added: the table's rows are card-measured facts and there is no V100 on this box; the plan's own clause
("if none exists") does not fire.  The card confirmation rides the manager's V100 list (native_mmvq.cu:3690-3692).

The nv_defaults per-architecture env table has no sm_70 entry (nv_default_env answers empty for 7.0, pinned by
nv_defaults_test.cpp:35) and none was added: a row is a switch measured faster on that card with bitwise-equal
tokens (nv_defaults.cpp:3-7), and nothing was measured on a V100 in this run.

## 4. sm_75 (Tesla T4 / RTX 20, Turing) - the baseline the plan keeps

Item 3 of the plan says "Keep sm_75 exactly as it is", and this run changed nothing on a 7.5 card.  The tree's
sm_75 state, as audited (the live 4x T4 box - mangonel - runs the sm_75 table through its config's env since
0.1.45, nv_defaults.cpp:36-55):

* dense BF16 GEMM: `bf16_path()` answers 0 (cuBLAS's BF16 call, which on Turing is the SIMT FFMA fallback,
  gemm.cu:969-979) unless SAGUARO_BF16_TC=1 opts the BF16 -> FP16 conversion + FP16 tensor-core route in - a
  numerics-changing option kept out of the sm_75 series exactly for that (sm75_series.hpp:15-17, tc_sm75.hpp).
  Unchanged here.
* prompt attention: the v1 kernel (m16n8k8 FP16 mma, register staging - no cp.async before sm_80), with the K1
  default prefetch on a 7.5 card (SAGUARO_PA_V1_PREFETCH, qsa_prompt_attn.cu:2723-2729); the int8 v3 kernel is
  80+ only (:2740).  Unchanged.
* block scorer: the FP32 warp kernel by default; SAGUARO_SELECT_SM75=1 (numerics-changing, opt-in) the FP16
  hi/lo m16n8k8 scorer (qsa_select.cu:389 ff, :2383-2404).  Unchanged.
* fused prompt experts / indexer: opt-in SAGUARO_PF_FUSED_SM75=1 / SAGUARO_DS4_INDEX_TC_SM75 (the m8n8k16 s8
  forms, section 3).  Unchanged.
* decode: kIlRows_75 (native_mmvq.cu:3492-3498; the T4's Qwen4 head table :3499-3508), the sm_75 IL switch
  follows SAGUARO_SM75_PERF (sm75_il_on, :3697); Q8_0 on the packed kernels (the q8_sm60 kernel is Pascal's).
  Unchanged.

## 5. sm_80 and newer (A100 / RTX 30 / RTX 40 / RTX 50, cc 8.0 / 8.6 / 8.9 / 12.0) - plan item 3

Item 3: where BF16 weights go through the hi/lo FP16 split (BF16_TC and friends), use native BF16 mma instead
at cc >= 8.0.  The audit found no such place: on cc >= 8.0 every BF16 path in both engines is already the
native one, and the FP16 routes cap themselves below 80.  Nothing was changed.

### 5.1 The dense BF16 GEMM (QFN Gemm::bf16) - native at 80+ by the gate's own order

`bf16_path()` (gemm.cu:1032-1044), read in order:

1. `SAGUARO_BF16_TC=2` - the documented test mode (gemm.cu:979, used by gemm_grow_beside_spin_test.cu:116 and
   gemm_bf16_parity on sm_80+): the FP16 route on any card.
2. `cc <= 0 || cc >= 80` -> 0: cuBLAS's BF16 GEMM - `cublasGemmEx` on CUDA_R_16BF with CUBLAS_COMPUTE_32F
   (gemm.cu:1509-1513), which on Ampere and newer runs cuBLAS's native BF16 tensor-core kernels.  This check
   comes BEFORE the forced-switch check, so even SAGUARO_BF16_TC=1 cannot move an 80+ card onto the FP16 route.
3. `cc < 70` -> 2: both operands widened to FP32 by an exact shift, cublasSgemm (Pascal, pre-sm_75 builds).
4. 70-74 -> 1 (default): the BF16 -> FP16 conversion route - one exact BF16 -> FP16 value per weight (the 7-bit
   mantissa fits FP16's 10; out-of-range finite values clamp, gemm.cu:983-1002), then the FP16 GEMM with FP32
   sums on the tensor cores.  This is the only route that converts BF16 weights for the tensor cores, it is a
   single exact conversion - not a hi/lo split - and it never runs at 80+.
5. 75 -> 0 by default, SAGUARO_BF16_TC=1 opts the FP16 route in (section 4).

The autotune winner cannot move a shape either: its fp16tc/cublas arms are gated to `cc >= 70 && cc < 75`
(gemm.cu:1428-1435).  SAGUARO_BF16_TC_SKIP (prefill.cpp:395-408) only holds individual projections on cuBLAS's
BF16 call where the FP16 route would run - a 7.x concern.

### 5.2 The BF16 tensor-core kernels - native BF16 mma, compiled and launched at 80+

| kernel | engine | instruction | compile gate | host gate | default |
|---|---|---|---|---|---|
| `gr_upmix_cuda_kernel` (the hyper-connection read's up projection + mix, S23) | QFN, prefill/kernels.cu:2364 | mma m16n8k16 f32.bf16 (uc_mma, :2357-2363), cp.async + ldmatrix | `__CUDA_ARCH__ >= 800` (:2346, :2371; empty below) | gr_upmix (kernels.cu:2549-2589): card `major >= 8` + the loaded image's sm_80 code (:2570-2583) | opt-in SAGUARO_HC_UPMIX=1 (prefill.cpp:507-511, :4391) |
| `sparse_attn_mma_kernel` (the prompt attention's RDNA twin) | ds4, ds4_kernels.cu:2654 | mma m16n8k16 f32.bf16 (mma_bf16, :2635-2648), ldmatrix x4 (:2611-2634) | `__CUDA_ARCH__ >= 800` (:2613, :2625, :2636, :2662) | attn_mma_now (ds4_kernels.cu:5496-5513): `major >= 8`, SAGUARO_DS4_ATTN_MMA=0 off; launch :5588 | on at 80+ |

Its q and p operands are split into a BF16 high and a low part (split_bf16x2, ds4_kernels.cu:2649-2653) - a
BF16 hi/lo split for mantissa precision, on native BF16 mma, which is what item 3 asks for; the FP16 hi/lo
splits elsewhere in the tree are of FP32 activations and scores, never of BF16 weights, and each keeps its own
gate (qsa_prompt_attn.cu:205, :742 - the v2 kernel's q/p on 75+; gdn_chunk_sm75.cuh:12-27 - the sm_75 GDN
recurrence; qsa_select.cu:389 ff - the sm_75 scorer).  The 80+ TF32 paths (qsa_select's 3xTF32 scorer,
STRATA_SEL_SM80 at :272-278 + the image check :2544-2556; native_qsa_score's score_kernel, compiled >= 800 at
:39 with the FP32 fallback below :67) are TF32, not BF16, and are 80+ exact.

### 5.3 BF16 weights on the decode paths - no tensor-core route exists to gate

The decode GEMVs over BF16 weights compute in FP32 on every architecture: native_bf16.cu's MMVF kernels
(:48-238, "Match the two ordered multiply-adds in ggml_cuda_mad", :63), bf16_gemv.cu's warp/naive kernels
(:19-40, f32_from_bf16 per element), ds4's bf16_mv_kernel / mx_mv_kernel (ds4_gguf.cu:182, :645, fmaf over
dequantized values).  No FP16 or BF16 mma touches them on any card, so there is no hi/lo split to replace at
80+ and nothing for sm_75 to keep.

### 5.4 sm_89 and sm_120 notes

cc 8.9 (Ada) has no IL table of its own and takes kIlRowsShared (native_mmvq.cu:3427-3429 - "nobody measured
it"); a 12.0 card takes the shared table, and a 12.0 card with 80+ SMs answers il_cc's 1201 and takes
kIlRows_120 (:3589-3591, :3664-3681).  Both are 80+ for every gate above (native BF16, TF32, int8 mma).

## 6. The gate inventory, per architecture

The sections above are the inventory; this is the one-line-per-card summary of the paths the plan names (the
test of step 4 prints the decode-IL half of it from the engine's own tables).  "IL rows" = the interleaved
decode kernel's rows-a-warp from the card's table, 0 = native_mmvq's own kernels.

| cc | dense BF16 GEMM (QFN) | prompt attention (QFN) | block scorer (QFN) | fused experts, int8 mma (QFN) | indexer int8 mma (ds4) | attn TC (ds4) | IL table | Q8_0 decode (QFN) |
|---|---|---|---|---|---|---|---|---|
| 6.0 | FP32 widen (path 2) | FP32 warp (cc < 70) | HFMA2 (SELECT_SM60, on) | - (needs 7.5) | - (ds4 refuses 6.0) | - | kIlRows_60 (on) | q8_sm60.cuh (on) |
| 6.1 | FP32 widen (+DENSE_F32 row) | FP32 warp | warp (SIMT opt-in) | - | - (F32/DP4A kernels) | - | kIlRows_61 (on; Q8_0 rows off, 1.3.6) | q8_sm60.cuh (on) |
| 7.0 | BF16 -> FP16 TC (path 1, on) | v70 m8n8k4 (on) | warp | - | - | v7 FP16 wmma (on, 7.x) | kIlRows_70 (on) | native_mmvq's Q8_0 kernel (PACKED opt-in) |
| 7.5 | cuBLAS BF16 (SIMT); BF16_TC=1 opt-in | v1 m16n8k8 (on, K1 prefetch) | warp; SELECT_SM75=1 opt-in | PF_FUSED_SM75=1 opt-in | INDEX_TC_SM75 opt-in | v7/v7t4 FP16 (v7t4 opt-in) | kIlRows_75 (series) | native_mmvq's Q8_0 kernel (PACKED opt-in) |
| 8.0/8.6/8.9 | cuBLAS native BF16 (on) | i8 cp.async m16n8k16 (on); IMMA=1 -> int8 v3 | 3xTF32 (on, image-checked) | PF_FUSED -> m16n8k32 (on) | INDEX_TC=1 -> m16n8k32 | mma BF16 (on) | shared; 86: kIlRows_86 | native_mmvq's Q8_0 kernel (PACKED opt-in) |
| 12.0 | cuBLAS native BF16 (on) | i8 (on) | 3xTF32 (on) | PF_FUSED (on) | INDEX_TC=1 | mma BF16 (on) | shared; 1201: kIlRows_120 | native_mmvq's Q8_0 kernel (PACKED opt-in) |

ds4 refuses cc 6.0 (section 1.2) and its rows assume the GGUF engine; QFN's rows assume the QFN engine.  The
"on" marks are the defaults as read in sections 1-5; every opt-in names its switch.

## 7. Tests, and the GPU checks owed to the manager

(to be filled by step 4 and the REPORT)

## Open questions

1. DESIGN-per-arch-kernels.md - the doc the plan is written against ("copy it in; read it first", and its
   section 3 items 3-5) - is not in the tree, not in ref/, and not in any of the 1261 branches' histories
   (`git log --all` over every path).  This audit works from the plan's four items as the specification; the
   doc's exact wording of items 3-5 (in particular item 1's "FP16 half2 dot") could not be checked against it.
2. Item 1's half2-dot rewrite (section 1.4): a numerics-changing kernel rewrite the missing doc would gate.
   Left to the manager with the doc and a P100.