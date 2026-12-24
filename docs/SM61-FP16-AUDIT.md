# FP16 arithmetic audit - the kernels reachable on sm_61 (Tesla P40)

PLAN-arch-sm61-decode.md item 3: audit every kernel reachable on sm_61 (decode, prompt, attention, MTP, PLE, GDN) for
FP16 arithmetic (half/half2 math, `__hfma2`, FP16 cuBLAS, half softmax/epilogues), list each with file:line, and move
it to FP32 or dp4a on sm_61 behind the table. This is the list, and the finding that **no move is needed**: every FP16
arithmetic path is already excluded from sm_61 by an existing gate, and the one FP16 GEMM the dense projections would
otherwise run is already FP32 via `SAGUARO_DENSE_F32`, a member of the sm_61 defaults table. Off-card audit; every
claim below is a code gate read in this tree, not a measurement.

## Why FP16 is the wrong default on a P40

The two Pascal parts run packed `half2` FMA at opposite ends of the range:

* **GP100 (Tesla P100, cc 6.0)** runs FP16 at **twice** its FP32 rate - the one Pascal where FP16 arithmetic is a
  speedup (`docs/P100-TESTING.md:10`). It has no tensor cores and no `dp4a`.
* **GP102 (Tesla P40, cc 6.1)** runs FP16 at **1/64** its FP32 rate (`docs/P100-TESTING.md:5`, the line the engine's
  own comment quotes at `engines/qfn/src/kernels/cuda/qsa_select.cu:2343`). It has `dp4a` (int8 byte dot, native from
  compute 6.1) but no tensor cores.

So on a P40 every FP16 product is ~64x more expensive than the same FP32 FMA, while `dp4a` and FP32 are full rate. An
sm_61 build targets compute 6.1 (`CMakeLists.txt:319`, "a native build on a Tesla P40, as saguaro.py's arch_setting()
asks for below sm_75"; `CMakeLists.txt:1057`, "6.0 has no DP4A and stays refused"), so the quantized kernels take the
native `__dp4a` path (`engines/qfn/include/saguaro_qfn/kernels/dp4a.hpp:27-43`: the VMAD fallback is `__CUDA_ARCH__ < 610`,
sm_60 only). The design rule the tree already follows: **FP16 arithmetic is for the P100; the P40 runs FP32 / dp4a.**
This audit confirms the rule holds everywhere.

## Method

An exhaustive sweep of `engines/qfn/src` (test / bench / parity files excluded) for the FP16 arithmetic forms the plan
names, plus the tensor-core form of half arithmetic:

1. FP16 arithmetic intrinsics - `__hfma2 __hmul2 __hadd2 __hsub2 __h2div __hdiv __hexp __hlog __hmax2 __hmin2 __habs2
   __hneg2 __hrcp __hsqrt` and their `_rn` forms.
2. half2 / half operator arithmetic - `a * b`, `a + b`, `a - b` on `__half` / `__half2` operands.
3. FP16 cuBLAS - `CUDA_R_16F`, `CUDA_R_16BF`, `CUBLAS_COMPUTE_16F`.
4. half softmax / epilogues - `exp` / `softmax` over half types.
5. FP16 tensor-core paths - `wmma::fragment<..., __half, ...>` and raw `mma` (e.g. `m8n8k4`): the tensor-core form of
   half arithmetic, which the intrinsic sweep does not catch. On NVIDIA these need sm_70+ (Pascal has no tensor cores).

Result. Families 2 (operator math) and 4 (half softmax) have **zero** hits - the only `__half2`-shaped lines in the
tree are `__half22float2` conversions. Family 1 (`__h*` intrinsics) lands in four kernels: `qsa_select.cu:1069`,
`moe_f16_kq.cu:68-69`, `moe_fused_iq.cu:1366-1367` and the IQ dequant helper `iq_kernels.cu:6498-6501`. Family 3
(cuBLAS) lands in one route: `gemm.cu`'s `CUBLAS_COMPUTE_16F` GEMM (`:1200`). Family 5 (tensor cores) is the IQ MoE
prefill GEMM (`iq_kernels.cu:6312`), the GDN chunk (`gdn_chunk.cu:315-439`) and prompt attention v70
(`qsa_prompt_attn.cu`). Every site is classified below; none is reachable on sm_61 by default. The MTP, PLE,
flash-attention and QSA decode/prompt-attention files carry **no** arithmetic intrinsic and **no** half softmax at all:
their `half` use is storage and conversion only (`mtp_head2.cu`, `native_ple_postops.cu`, `native_flash_attn.cu`,
`qsa_decode_attn.cu`, `qsa_pattn.cu`, `qsa.cu` each score 0 arithmetic / 0 softmax on the sweep).

## The list

### FP16 arithmetic sites - all gated off sm_61

| # | Site (file:line) | Arithmetic | sm_61 (P40) status |
|---|---|---|---|
| 1 | Dense-projection FP16-compute GEMM - `Gemm::hgemm_sm60`, `engines/qfn/src/prefill/gemm.cu:1179`, cuBLAS `CUBLAS_COMPUTE_16F` at `:1200` | FP16 sums over K chunks | **Never runs on sm_61.** `hgemm_sm60_for()` returns true only at `cc == 60` (`gemm.cu:1123-1126`), so the P40 (cc 6.1) falls through to the FP32 route (`gemm.cu:1544`). The switch `SAGUARO_HGEMM_SM60` targets the P100 (on by default there, `=0` disables - `docs/P100-TESTING.md:15`); the cc gate keeps it off on the P40 whatever the switch says. |
| 2 | QSA sparse-attention block scores - `block_scores_sm60_kernel`, `engines/qfn/src/kernels/cuda/qsa_select.cu:985`, `__hfma2` at `:1069` | FP16 FMA scores | **Never runs on sm_61.** Gated to `cc == 60` (`qsa_select.cu:2368`). On the P40 the dispatch (`:2498-2514`) falls through the sm_75 and sm_60 scorers to the caller's **warp kernel, which is FP32** (`:2508`; the FP32 tiled scorer at `:778` is a separate opt-in, `SAGUARO_SELECT_SIMT=1`, and is "FP32 like the warp kernel", `:781`). The switch `SAGUARO_SELECT_SM60` targets the P100 (on by default there, `=0` disables - `docs/P100-TESTING.md:16`). The file's own comment names the P40's 1/64 rate at `:2343`. |
| 3 | IQ routed-expert prompt GEMM (grouped) - `gemm_iq_f16_grouped_kernel`, `engines/qfn/src/kernels/cuda/iq_kernels.cu:6292`, WMMA `__half` fragments at `:6312` | FP16 tensor cores | **Off on sm_61.** The host gate returns false below `major >= 7` (`iq_kernels.cu:6631-6636`): "the tiles are tensor-core kernels: a pre-Volta card has no body for them (the sm_60 pass compiles them empty)." The P40's routed-expert prompt product takes the MMQ route (`docs/P100-TESTING.md:17`). |
| 4 | IQ routed-expert prompt GEMM (w2) + dequant - `gemm_iq_f16_w2_kernel`, `engines/qfn/src/kernels/cuda/iq_kernels.cu:6508`; `w2_dq_iq4_nl` `__hmul2` at `:6498-6501`, `w2_dq_iq2_s` at `:6467` | FP16 dequant + WMMA | **Off on sm_61, twice over.** Opt-in only (`SAGUARO_PF_WMMA2=1`, `iq_kernels.cu:6637-6638`) *and* inside the same `major >= 7` gate (site 3). |
| 5 | MoE F16 K-quant dequant - `codes_to_halves`, `engines/qfn/src/prefill/moe_f16_kq.cu:63`, `__hfma2` / `__hadd2` at `:68-69` | FP16 FMA | **Not compiled on NVIDIA.** `#if STRATA_F16_DEVICE` (`:65`) with `__builtin_amdgcn_perm` (`:66`) - an AMD/HIP (RDNA) path; the CUDA build takes the empty `#else` (`:70-72`). |
| 6 | MoE fused-IQ dequant - `engines/qfn/src/prefill/moe_fused_iq.cu:1366-1367`, `__hfma2` / `__hadd2` with `__builtin_amdgcn_perm` | FP16 FMA | **Not compiled on NVIDIA.** Same AMD/HIP path as site 5 (`moe_fused_iq.cu` gates on gfx11/gfx12 WMMA, `:1513-1518`). |

### FP16-adjacent sites that are already FP32, exact, or conversion-only on sm_61

| Site (file:line) | Nature | sm_61 status |
|---|---|---|
| Dense-projection default GEMM - `gemm.cu:1588-1590` (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`), BF16 at `:1510-1514` (`CUBLAS_COMPUTE_32F`) | FP16/BF16 operands, **FP32 accumulate** | FP32 arithmetic on the P40 (no FP16/BF16 tensor cores -> cuBLAS SIMT FP32; `gemm.cu:970`). `SAGUARO_DENSE_F32=1` - **a member of the sm_61 table** (`nv_defaults.cpp:85`) - replaces it with `cublasSgemm` on FP32 copies, bitwise the FP16 call at the taken sizes (`gemm.cu:1546-1576`). |
| Prompt attention, the P40's path - `qsa_pattn_batch`, `engines/qfn/src/kernels/cuda/qsa_pattn.cu` (`SAGUARO_PATTN_SM60`) | int8 K/V, **0 FP16 arithmetic** | The sm_6x prompt-attention kernel the sm_61 table turns on (`nv_defaults.cpp:78`): "the prompt path's QSA attention on the sm_6x score / value kernels", output "the decode kernels' output bit for bit" (`qsa_pattn.cu:38`, `prefill.cpp:4808`). The sweep scores this file 0 arithmetic intrinsics / 0 half softmax - FP32 / dp4a like decode. |
| Prompt attention matrix-core path - `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu` | int8->half conversion (exact) in the v1/i8 kernels; FP16/int8 tensor cores in v70/i8v3 | `prefill.cpp:4811-4815` tries `qsa_prompt_attn_batch` first and falls back to `qsa_pattn_batch` above on a card without matrix cores. Its MMA kernels need sm_75+ (and cp.async sm_80) (`:50-52`), so they do not run on the P40. The int8->half helper `i8x2_to_h2` `__hsub2` at `:85-91` - used by the FP32-dominant v1/i8 kernels (33 `fmaf` vs 4 half2 ops, `float tg[]` at `:849`) - builds `1024 + (c+128)` in the mantissa and subtracts 1152, an **exact** integer result, not a rounded FP16 product. |
| Prompt attention m8n8k4 - `prompt_attn_v70_kernel`, `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu:1782` | FP16 Volta tensor cores | **sm_70 only.** Compiled only into a `SAGUARO_PRE75_BUILD` (`:1728`) and `__trap()`s off sm_70 (`:1756`). |
| Prompt attention int8 tensor cores - `prompt_attn_i8v3_kernel`, `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu:1399` | INT8 `mma` (no FP16) | Opt-in (`SAGUARO_PROMPT_ATTN_IMMA=1`, `:1331`) and sm_75+ (int8 tensor cores); K and V enter as int8 codes, "no int8 -> fp16" conversion (`:1332`). |
| GDN chunked - `gdn_chunk_wmma_kernel`, `engines/qfn/src/prefill/gdn_chunk.cu:248`, WMMA `__half` at `:315-439` | FP16 tensor cores | **sm_70+ only** (`#if __CUDA_ARCH__ >= 700`, `:252`). The P40 runs the hand-written plain-CUDA GDN, "FP32 throughout, no FP16 staging and no tensor cores" (`gdn_chunk.cu:3-4`). |
| QSA decode attention - `engines/qfn/src/kernels/cuda/qsa_decode_attn.cu:55` (`__half22float2`) | half2 -> float2 conversion | Conversion only; 0 arithmetic, 0 softmax. FP32 compute. |
| MTP head / PLE post-ops / flash attention - `mtp_head2.cu`, `native_ple_postops.cu`, `native_flash_attn.cu` | storage / conversion only | 0 arithmetic intrinsics, 0 half softmax (sweep). FP32 compute. (`mtp_head2.cu:68`'s `const int half` is an integer index, not FP16.) |

## Conclusion

No FP16 arithmetic is reachable on sm_61 by default. Each of the six sites is excluded by a gate the tree already
carries - cc 6.0-only (`gemm.cu:1125`, `qsa_select.cu:2368`), `major >= 7` / `__CUDA_ARCH__ >= 700` / sm_70-only
(`iq_kernels.cu:6634`, `gdn_chunk.cu:252`, `qsa_prompt_attn.cu:1756`), AMD/HIP-only (`moe_f16_kq.cu:65`,
`moe_fused_iq.cu`), or opt-in (`SAGUARO_PF_WMMA2`, `SAGUARO_PROMPT_ATTN_IMMA`) - and the dense projections' only
would-be FP16 GEMM is FP32 through `SAGUARO_DENSE_F32`, already in the sm_61 table. The quantized decode and prompt
paths run native `dp4a` / FP32 on the P40.

PLAN item 3's "move it to FP32 or dp4a on sm_61 behind the table" is therefore **already satisfied** - by
`SAGUARO_DENSE_F32` in the sm_61 table for the dense GEMMs and by the existing per-arch gates for everything else. No
code change is made for this item; this document is the list the plan asks for, and the REPORT carries it forward.