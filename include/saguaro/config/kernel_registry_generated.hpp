// include/saguaro/config/kernel_registry_generated.hpp - the kernel registry (1.4 P6 item 3;
// ARCH 4.1; SPEC CFG-5; D-005).
//
// GENERATED - do not edit by hand:  python3 tools/gen_kernel_registry.py   (writes this file;
// --check verifies it).  The source data is tools/gen_kernel_registry.py: the CFG-5 class
// tree (the --family tuning file, read through tools/tuning_schema.py - the seven family
// trees are pinned identical to each other, so the answers are the same under any of them;
// the GLM merge's ops read tuning/glm.toml's, DESIGN-p7-glm-kernels 5 unit 1) and the
// kernel-variant table.  The engines do not read this header yet (wiring the launch paths
// is card work); the pick table is pinned by
// tools/test_kernel_registry.py and engines/qfn's kernel_registry_test, CPU only.
//
// Each kernel variant declares the capabilities it needs (the 12 of CFG-5, below); pick
// takes the best registered variant whose needs the device's OWN class declares - never an
// exact-cc match, never inherited (CFG-5) - and whose backend and exact class fit.  A card
// no class names (or a class declaring none of the needs) gets the op's portable variant
// with one log line, never an abort (PLAN item 3; today's behaviour for every part the
// class tree does not name: no row, no WMMA kernel).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace saguaro::config {

// ---- the 12 CFG-5 capabilities as one bit set (tools/tuning_schema.py's CAPS order) ----

constexpr std::uint32_t kCapDp4a = 1u << 0;   // dp4a
constexpr std::uint32_t kCapMmaF16 = 1u << 1;   // mma_f16
constexpr std::uint32_t kCapMmaI8 = 1u << 2;   // mma_i8
constexpr std::uint32_t kCapBf16 = 1u << 3;   // bf16
constexpr std::uint32_t kCapCpAsync = 1u << 4;   // cp_async
constexpr std::uint32_t kCapFp8 = 1u << 5;   // fp8
constexpr std::uint32_t kCapWgmmaSm90a = 1u << 6;   // wgmma_sm90a
constexpr std::uint32_t kCapTcgen05Sm100a = 1u << 7;   // tcgen05_sm100a
constexpr std::uint32_t kCapWmmaGfx11 = 1u << 8;   // wmma_gfx11
constexpr std::uint32_t kCapWmmaGfx12 = 1u << 9;   // wmma_gfx12
constexpr std::uint32_t kCapMfma = 1u << 10;   // mfma
constexpr std::uint32_t kCapSimdgroupMm = 1u << 11;   // simdgroup_mm

// ---- the capability classes (the class tree; capabilities DECLARED, never inherited) ----

struct KernelClass {
  const char* id;          // the CFG-5 class id ("nv.c61")
  const char* backend;     // the kernels' backend: cuda | hip | metal | cpu
  const char* match;       // the class tree's match string, verbatim ("sm_61/62", "gfx103x", "M1")
  std::uint32_t caps;      // the class's OWN declaration (CFG-5): every bit it declares true
  bool arch_specific;      // the CFG-5 `a` class: its arch-specific kernels run only here
  const char* const* cc;   // the compute capabilities the match names ("sm_61", "sm_90a")
  std::size_t ncc;
  const char* const* gfx;  // the gcnArchName targets / one-digit families ("gfx1201", "gfx103x")
  std::size_t ngfx;
  const char* const* metal;  // the chip generations ("M1", "M4")
  std::size_t nmetal;
};

// The class's cc targets, per class (the match expanded; classify's exact-match list).
constexpr const char* kCls_nv_c60_cc[] = {"sm_60"};
constexpr const char* kCls_nv_c60_gfx[] = {nullptr};
constexpr const char* kCls_nv_c60_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c60 = {
  "nv.c60", "cuda", "sm_60", 0u, false,
  kCls_nv_c60_cc, 1,
  kCls_nv_c60_gfx, 0,
  kCls_nv_c60_metal, 0,
};
constexpr const char* kCls_nv_c61_cc[] = {"sm_61", "sm_62"};
constexpr const char* kCls_nv_c61_gfx[] = {nullptr};
constexpr const char* kCls_nv_c61_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c61 = {
  "nv.c61", "cuda", "sm_61/62", 1u, false,
  kCls_nv_c61_cc, 2,
  kCls_nv_c61_gfx, 0,
  kCls_nv_c61_metal, 0,
};
constexpr const char* kCls_nv_c70_cc[] = {"sm_70", "sm_72"};
constexpr const char* kCls_nv_c70_gfx[] = {nullptr};
constexpr const char* kCls_nv_c70_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c70 = {
  "nv.c70", "cuda", "sm_70/72", 3u, false,
  kCls_nv_c70_cc, 2,
  kCls_nv_c70_gfx, 0,
  kCls_nv_c70_metal, 0,
};
constexpr const char* kCls_nv_c75_cc[] = {"sm_75"};
constexpr const char* kCls_nv_c75_gfx[] = {nullptr};
constexpr const char* kCls_nv_c75_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c75 = {
  "nv.c75", "cuda", "sm_75", 7u, false,
  kCls_nv_c75_cc, 1,
  kCls_nv_c75_gfx, 0,
  kCls_nv_c75_metal, 0,
};
constexpr const char* kCls_nv_c80_cc[] = {"sm_80", "sm_86", "sm_87"};
constexpr const char* kCls_nv_c80_gfx[] = {nullptr};
constexpr const char* kCls_nv_c80_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c80 = {
  "nv.c80", "cuda", "sm_80/86/87", 31u, false,
  kCls_nv_c80_cc, 3,
  kCls_nv_c80_gfx, 0,
  kCls_nv_c80_metal, 0,
};
constexpr const char* kCls_nv_c89_cc[] = {"sm_89"};
constexpr const char* kCls_nv_c89_gfx[] = {nullptr};
constexpr const char* kCls_nv_c89_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c89 = {
  "nv.c89", "cuda", "sm_89", 63u, false,
  kCls_nv_c89_cc, 1,
  kCls_nv_c89_gfx, 0,
  kCls_nv_c89_metal, 0,
};
constexpr const char* kCls_nv_c90a_cc[] = {"sm_90a"};
constexpr const char* kCls_nv_c90a_gfx[] = {nullptr};
constexpr const char* kCls_nv_c90a_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c90a = {
  "nv.c90a", "cuda", "sm_90a", 127u, true,
  kCls_nv_c90a_cc, 1,
  kCls_nv_c90a_gfx, 0,
  kCls_nv_c90a_metal, 0,
};
constexpr const char* kCls_nv_c100a_cc[] = {"sm_100a", "sm_103a"};
constexpr const char* kCls_nv_c100a_gfx[] = {nullptr};
constexpr const char* kCls_nv_c100a_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c100a = {
  "nv.c100a", "cuda", "sm_100a/103a", 191u, true,
  kCls_nv_c100a_cc, 2,
  kCls_nv_c100a_gfx, 0,
  kCls_nv_c100a_metal, 0,
};
constexpr const char* kCls_nv_c120_cc[] = {"sm_120", "sm_121"};
constexpr const char* kCls_nv_c120_gfx[] = {nullptr};
constexpr const char* kCls_nv_c120_metal[] = {nullptr};

constexpr KernelClass kCls_nv_c120 = {
  "nv.c120", "cuda", "sm_120/121", 63u, false,
  kCls_nv_c120_cc, 2,
  kCls_nv_c120_gfx, 0,
  kCls_nv_c120_metal, 0,
};
constexpr const char* kCls_amd_gcn5_cc[] = {nullptr};
constexpr const char* kCls_amd_gcn5_gfx[] = {"gfx900", "gfx906"};
constexpr const char* kCls_amd_gcn5_metal[] = {nullptr};

constexpr KernelClass kCls_amd_gcn5 = {
  "amd.gcn5", "hip", "gfx900/906", 0u, false,
  kCls_amd_gcn5_cc, 0,
  kCls_amd_gcn5_gfx, 2,
  kCls_amd_gcn5_metal, 0,
};
constexpr const char* kCls_amd_cdna_cc[] = {nullptr};
constexpr const char* kCls_amd_cdna_gfx[] = {"gfx908", "gfx90a", "gfx94x"};
constexpr const char* kCls_amd_cdna_metal[] = {nullptr};

constexpr KernelClass kCls_amd_cdna = {
  "amd.cdna", "hip", "gfx908/90a/94x", 1024u, false,
  kCls_amd_cdna_cc, 0,
  kCls_amd_cdna_gfx, 3,
  kCls_amd_cdna_metal, 0,
};
constexpr const char* kCls_amd_rdna2_cc[] = {nullptr};
constexpr const char* kCls_amd_rdna2_gfx[] = {"gfx103x"};
constexpr const char* kCls_amd_rdna2_metal[] = {nullptr};

constexpr KernelClass kCls_amd_rdna2 = {
  "amd.rdna2", "hip", "gfx103x", 0u, false,
  kCls_amd_rdna2_cc, 0,
  kCls_amd_rdna2_gfx, 1,
  kCls_amd_rdna2_metal, 0,
};
constexpr const char* kCls_amd_rdna3_cc[] = {nullptr};
constexpr const char* kCls_amd_rdna3_gfx[] = {"gfx110x"};
constexpr const char* kCls_amd_rdna3_metal[] = {nullptr};

constexpr KernelClass kCls_amd_rdna3 = {
  "amd.rdna3", "hip", "gfx110x", 256u, false,
  kCls_amd_rdna3_cc, 0,
  kCls_amd_rdna3_gfx, 1,
  kCls_amd_rdna3_metal, 0,
};
constexpr const char* kCls_amd_rdna35_cc[] = {nullptr};
constexpr const char* kCls_amd_rdna35_gfx[] = {"gfx115x"};
constexpr const char* kCls_amd_rdna35_metal[] = {nullptr};

constexpr KernelClass kCls_amd_rdna35 = {
  "amd.rdna35", "hip", "gfx115x", 256u, false,
  kCls_amd_rdna35_cc, 0,
  kCls_amd_rdna35_gfx, 1,
  kCls_amd_rdna35_metal, 0,
};
constexpr const char* kCls_amd_rdna4_cc[] = {nullptr};
constexpr const char* kCls_amd_rdna4_gfx[] = {"gfx120x"};
constexpr const char* kCls_amd_rdna4_metal[] = {nullptr};

constexpr KernelClass kCls_amd_rdna4 = {
  "amd.rdna4", "hip", "gfx120x", 512u, false,
  kCls_amd_rdna4_cc, 0,
  kCls_amd_rdna4_gfx, 1,
  kCls_amd_rdna4_metal, 0,
};
constexpr const char* kCls_apple7_cc[] = {nullptr};
constexpr const char* kCls_apple7_gfx[] = {nullptr};
constexpr const char* kCls_apple7_metal[] = {"M1"};

constexpr KernelClass kCls_apple7 = {
  "apple7", "metal", "M1", 2048u, false,
  kCls_apple7_cc, 0,
  kCls_apple7_gfx, 0,
  kCls_apple7_metal, 1,
};
constexpr const char* kCls_apple8_cc[] = {nullptr};
constexpr const char* kCls_apple8_gfx[] = {nullptr};
constexpr const char* kCls_apple8_metal[] = {"M2"};

constexpr KernelClass kCls_apple8 = {
  "apple8", "metal", "M2", 2048u, false,
  kCls_apple8_cc, 0,
  kCls_apple8_gfx, 0,
  kCls_apple8_metal, 1,
};
constexpr const char* kCls_apple9_cc[] = {nullptr};
constexpr const char* kCls_apple9_gfx[] = {nullptr};
constexpr const char* kCls_apple9_metal[] = {"M3", "M4"};

constexpr KernelClass kCls_apple9 = {
  "apple9", "metal", "M3/M4", 2048u, false,
  kCls_apple9_cc, 0,
  kCls_apple9_gfx, 0,
  kCls_apple9_metal, 2,
};
constexpr const char* kCls_x86_avx1_cc[] = {nullptr};
constexpr const char* kCls_x86_avx1_gfx[] = {nullptr};
constexpr const char* kCls_x86_avx1_metal[] = {nullptr};

constexpr KernelClass kCls_x86_avx1 = {
  "x86.avx1", "cpu", "", 0u, false,
  kCls_x86_avx1_cc, 0,
  kCls_x86_avx1_gfx, 0,
  kCls_x86_avx1_metal, 0,
};
constexpr const char* kCls_x86_avx2_cc[] = {nullptr};
constexpr const char* kCls_x86_avx2_gfx[] = {nullptr};
constexpr const char* kCls_x86_avx2_metal[] = {nullptr};

constexpr KernelClass kCls_x86_avx2 = {
  "x86.avx2", "cpu", "", 0u, false,
  kCls_x86_avx2_cc, 0,
  kCls_x86_avx2_gfx, 0,
  kCls_x86_avx2_metal, 0,
};
constexpr const char* kCls_x86_avx512_cc[] = {nullptr};
constexpr const char* kCls_x86_avx512_gfx[] = {nullptr};
constexpr const char* kCls_x86_avx512_metal[] = {nullptr};

constexpr KernelClass kCls_x86_avx512 = {
  "x86.avx512", "cpu", "", 0u, false,
  kCls_x86_avx512_cc, 0,
  kCls_x86_avx512_gfx, 0,
  kCls_x86_avx512_metal, 0,
};
constexpr const char* kCls_x86_avx512vnni_cc[] = {nullptr};
constexpr const char* kCls_x86_avx512vnni_gfx[] = {nullptr};
constexpr const char* kCls_x86_avx512vnni_metal[] = {nullptr};

constexpr KernelClass kCls_x86_avx512vnni = {
  "x86.avx512vnni", "cpu", "", 1u, false,
  kCls_x86_avx512vnni_cc, 0,
  kCls_x86_avx512vnni_gfx, 0,
  kCls_x86_avx512vnni_metal, 0,
};
constexpr const char* kCls_arm_neon_cc[] = {nullptr};
constexpr const char* kCls_arm_neon_gfx[] = {nullptr};
constexpr const char* kCls_arm_neon_metal[] = {nullptr};

constexpr KernelClass kCls_arm_neon = {
  "arm.neon", "cpu", "", 0u, false,
  kCls_arm_neon_cc, 0,
  kCls_arm_neon_gfx, 0,
  kCls_arm_neon_metal, 0,
};
constexpr const char* kCls_arm_dotprod_cc[] = {nullptr};
constexpr const char* kCls_arm_dotprod_gfx[] = {nullptr};
constexpr const char* kCls_arm_dotprod_metal[] = {nullptr};

constexpr KernelClass kCls_arm_dotprod = {
  "arm.dotprod", "cpu", "", 1u, false,
  kCls_arm_dotprod_cc, 0,
  kCls_arm_dotprod_gfx, 0,
  kCls_arm_dotprod_metal, 0,
};
constexpr const char* kCls_arm_i8mm_cc[] = {nullptr};
constexpr const char* kCls_arm_i8mm_gfx[] = {nullptr};
constexpr const char* kCls_arm_i8mm_metal[] = {nullptr};

constexpr KernelClass kCls_arm_i8mm = {
  "arm.i8mm", "cpu", "", 4u, false,
  kCls_arm_i8mm_cc, 0,
  kCls_arm_i8mm_gfx, 0,
  kCls_arm_i8mm_metal, 0,
};

constexpr KernelClass kKernelClasses[] = {
    kCls_nv_c60,   // sm_60
    kCls_nv_c61,   // sm_61/62
    kCls_nv_c70,   // sm_70/72
    kCls_nv_c75,   // sm_75
    kCls_nv_c80,   // sm_80/86/87
    kCls_nv_c89,   // sm_89
    kCls_nv_c90a,   // sm_90a
    kCls_nv_c100a,   // sm_100a/103a
    kCls_nv_c120,   // sm_120/121
    kCls_amd_gcn5,   // gfx900/906
    kCls_amd_cdna,   // gfx908/90a/94x
    kCls_amd_rdna2,   // gfx103x
    kCls_amd_rdna3,   // gfx110x
    kCls_amd_rdna35,   // gfx115x
    kCls_amd_rdna4,   // gfx120x
    kCls_apple7,   // M1
    kCls_apple8,   // M2
    kCls_apple9,   // M3/M4
    kCls_x86_avx1,
    kCls_x86_avx2,
    kCls_x86_avx512,
    kCls_x86_avx512vnni,
    kCls_arm_neon,
    kCls_arm_dotprod,
    kCls_arm_i8mm,
};

// ---- the kernel variants: each declares the capabilities it needs (CFG-5's 12) ----

struct KernelVariant {
  const char* op;           // the kernel family's op the variant serves
  const char* quant;        // the quant type it serves ("" = any)
  std::uint32_t needs;      // the capabilities the variant needs (a subset of a class's OWN
                            //   declaration is what makes it pickable - ARCH 4.1)
  const char* exact_class;  // "" = any class declaring the needs; else the CFG-5 `a`-class
                            //   rule: the variant runs only on its exact class
  const char* backend;      // the backend it serves ("" = any)
  bool portable;            // the portable fallback: needs = 0, picked when nothing else fits
  const char* note;
};

constexpr KernelVariant kKernelVariants[] = {
    {"decode_mmvq_il", "", 0u, "", "cuda", false,
     "the interleaved decode kernels (native_mmvq.cu's IL family, mmvq_il_table.hpp's tables) - compiled for every CUDA class; the per-class table switches (SAGUARO_SM60_TABLE and friends) are tuning, not capability"},   // any class
    {"decode_mmvq_il", "", 0u, "", "", true,
     "native_mmvq's per-row kernels - the portable decode path"},   // portable
    {"prompt_wmma", "", 256u, "", "hip", false,
     "the gfx11 matrix-core prompt kernels (gfx_arch.hpp's gfx11 WMMA list: gfx1100-1103, gfx1150, gfx1151)"},   // needs wmma_gfx11
    {"prompt_wmma", "", 512u, "", "hip", false,
     "the gfx12 (RDNA4) matrix-core prompt kernels (gfx_arch.hpp's gfx12 WMMA list: gfx1200, gfx1201)"},   // needs wmma_gfx12
    {"prompt_wmma", "", 0u, "", "", true,
     "hipBLASLt / the portable kernels - the fallback gfx_arch.hpp's comment names for a part outside the WMMA lists"},   // portable
    {"prompt_mma_f16", "", 2u, "", "cuda", false,
     "the FP16 tensor-core prompt kernels (wmma on sm_70+, mma on sm_75+; DESIGN's per-arch map)"},   // needs mma_f16
    {"prompt_mma_f16", "", 0u, "", "", true,
     "the FP32 / cuBLAS prompt path - a class that declares no FP16 tensor cores (sm_61 runs FP16 at 1/64 rate: CFG-5's own example)"},   // portable
    {"prompt_mma_i8", "", 4u, "", "cuda", false,
     "the int8 tensor-core prompt kernels (sm_75+; DESIGN's per-arch map)"},   // needs mma_i8
    {"prompt_mma_i8", "", 0u, "", "", true,
     "the dp4a MMQ tiles (dp4a_mmq.cu - the sm_61 path today)"},   // portable
    {"attn_qk_norm", "", 0u, "", "", true,
     "the gated-attention families' QK RMS-norm (src/kernels/cuda/glimmer_attn.cu and its CPU twin; DESIGN-glimmer-shared.md's shared row) - one warp reduction per head_dim vector, memory-bound at every class: no tensor-core variant exists to declare"},   // portable
    {"attn_out_gate", "", 0u, "", "", true,
     "the sigmoid output gate before o_proj (the same source) - element-wise, the portable kernel is the only variant"},   // portable
    {"attn_decode_splitk", "", 2u, "", "cuda", false,
     "the FP16 tensor-core split-K decode (sm_70+: nvcuda::wmma, the GQA group as the M = 16 tile, two passes over the range - glimmer_decode_body.cuh)"},   // needs mma_f16
    {"attn_decode_splitk", "", 256u, "", "hip", false,
     "the gfx11 WMMA path of the same split-K decode (rdna_wmma.hpp's builtins, the hy4 operand conventions)"},   // needs wmma_gfx11
    {"attn_decode_splitk", "", 512u, "", "hip", false,
     "the gfx12 (RDNA4) WMMA path of the same split-K decode"},   // needs wmma_gfx12
    {"attn_decode_splitk", "", 0u, "", "", true,
     "the FP32 warp-shuffle path - sm_60/61 (FP16 is 1/64 rate there), RDNA2 and every class declaring no matrix cores (D-005: the portable kernel, one log line, never an abort)"},   // portable
    {"attn_prefill", "", 2u, "", "cuda", false,
     "the FP16 tensor-core prefill tile (sm_70+: nvcuda::wmma, the GQA group as the M = 16 tile, two passes over the causal + window key range - glimmer_prefill_body.cuh)"},   // needs mma_f16
    {"attn_prefill", "", 256u, "", "hip", false,
     "the gfx11 WMMA path of the same prefill tile (rdna_wmma.hpp's builtins, the hy4 operand conventions)"},   // needs wmma_gfx11
    {"attn_prefill", "", 512u, "", "hip", false,
     "the gfx12 (RDNA4) WMMA path of the same prefill tile (the #35129 chunk / ubatch > 64 hazard class: the per-tile loop is the on-card gfx1201 batch's to confirm)"},   // needs wmma_gfx12
    {"attn_prefill", "", 0u, "", "", true,
     "the FP32 warp-shuffle prefill path - sm_60/61 (FP16 is 1/64 rate there), RDNA2 and every class declaring no matrix cores (D-005: the portable kernel, one log line, never an abort)"},   // portable
    {"decode_simdgroup", "", 2048u, "", "metal", false,
     "the Metal simdgroup matrix kernels (engines/qfn/metal/kernels/mma.metal)"},   // needs simdgroup_mm
    {"decode_simdgroup", "", 0u, "", "", true,
     "the scalar decode path - a Metal part that declares no simdgroup matrix"},   // portable
    {"embd_norm", "", 0u, "", "", true,
     "GL0.4's embedding rows + weightless RMS-norm (maya::kernels::embd_norm) - the row is dequantized on the host by design on every backend and no kernel runs, so there is no capability-specific variant: the portable path is the only form"},   // portable
    {"qkv_gate", "", 0u, "", "", true,
     "GL0.4's fused [q, gate, k, v] GEMV/GEMM (maya::kernels::qkv_gate over gemv_q - one quantise, four projections) - the portable row-wise path on every backend; the prompt reads' MMQ is QFN's registry kernels as they are where the shape fits (prompt_mma_i8's variants; the per-shape assessment is REPORT-gl0-4-shared.md)"},   // portable
    {"sandwich", "", 0u, "", "", true,
     "GL0.4's fused norm + residual + quantise (maya::kernels::sandwich - the post-norm, the residual, the next pre-norm and the q8_1 quantise in one pass, the weights nullable) - the portable path on every backend; no capability a card must declare"},   // portable
    {"swiglu", "", 0u, "", "", true,
     "GL0.4's SwiGLU FFN (maya::kernels::swiglu / silu_mul - silu(gate) * up with the optional q8_1 of the act) - the portable path on every backend; the MMQ SWIGLU_Q8 epilogue is the engine's prompt path's, not this kernel's"},   // portable
    {"quantize_q8_1", "", 0u, "", "", true,
     "GL0.4's q8_1 activation quantise (maya::kernels::quantize_q8_1 - llama.cpp's quantize_q8_1: one 36-byte block per 32 values, the warp butterfly's add order reproduced) - the portable path on every backend; the trained per-token INT8 activation path is GL0.10's"},   // portable
    {"act_mmq_i8", "", 1u, "", "cuda", false,
     "the per-token INT8 activation MMQ's int8 dp4a path (src/kernels/cuda/glimmer_linear.cu's mmv_q_i8_kernel, __dp4a on sm_61+); the kernel is in the shared lane since gl0-4-shared, and this entry is the selection table the GL0.10 plan names for the 27B (the second family the design promotes a path for); the sm_75 IMMA and the iu8 WMMA accelerated variants land with their kernels after a card check"},   // needs dp4a
    {"act_mmq_i8", "", 0u, "", "", true,
     "the q8_1 activation path (gl0-4's linear kernels) - the fallback a class declaring no int8 dot gets (sm_60, Metal, and the HIP classes until the iu8 WMMA / dot4 variants land), per the plan's sm_60 and Metal keep q8_1"},   // portable
    {"glm_prompt_attn", "", 256u, "", "hip", false,
     "rocWMMA attention on FP16 q_abs (mla_attn_f16q, glm_batch.cu) - today's default on the gfx11 parts other than gfx1151 (glm_prefill.cu's mla_attn_path); SAGUARO_GLM_PREFILL_ATTN=f16q forces it, and it stays reachable there until the port wires pick()"},   // needs wmma_gfx11
    {"glm_prompt_attn", "", 512u, "", "hip", false,
     "wave32 WMMA F32 attention (mla_attn_wmma2, glm_batch.cu) - today's default on gfx12 (RDNA4) and on gfx1151; a class-level pick cannot split gfx1150 (f16q today) from gfx1151 (wmma2 today) inside amd.rdna35, which declares wmma_gfx11 only - the env switch keeps that A/B until the port wires pick()"},   // needs wmma_gfx12
    {"glm_prompt_attn", "", 1024u, "", "hip", false,
     "the MFMA twin of mla_attn_wmma2 on CDNA3/4 (gfx942 / gfx950) - today an opt-in (SAGUARO_GLM_PREFILL_ATTN=mfma; the default there is the F32 kernel)"},   // needs mfma
    {"glm_prompt_attn", "", 2u, "", "cuda", false,
     "FP16 tensor-core prompt attention (mla_attn_tc_kernel, glm_batch.cu's tc_ok probe) - today's default on sm_70+ (the T4 runs it); the tcreg / wmma / v70 A/Bs stay until the port wires pick()"},   // needs mma_f16
    {"glm_prompt_attn", "", 0u, "", "", true,
     "the F32 kernel - the portable path: sm_60 / sm_61 (Pascal, no tensor cores) and every part with neither WMMA nor tensor cores (RDNA2 takes the F32 kernel whatever is asked, glm_prefill.cu)"},   // portable
    {"glm_prompt_experts", "", 512u, "", "hip", false,
     "the RDNA4 int8-WMMA fused MoE (moe_fused_rdna4.cu) - today's choice on gfx12 at GLM's geometry (E=4096, FF=2048; rdna4::available()); other compiled architectures retain MMQ until validated separately (moe_fused_rdna4.cu:705)"},   // needs wmma_gfx12
    {"glm_prompt_experts", "", 2u, "nv.c70", "cuda", false,
     "the Volta grouped-WMMA FP16-tensor-core prompt experts (iq_kernels.cu's PF_WMMA section) - today's probe is Volta-only (major==7 and minor==0, glm_prefill.cu's moe_wmma_on: Turing and newer run MMQ on the int8 tensor cores, where the FP16 tiles are not measured) and opt-in via SAGUARO_PF_WMMA (the default is MMQ), so the variant runs only on its exact class"},   // exact nv.c70
    {"glm_prompt_experts", "", 1u, "", "cuda", false,
     "the dp4a product path (iq_kernels.cu's dp4a dequant/GEMV products + glm_fast.cu's dp4a path) - MMQ's products on sm_61+ are dp4a-based; PF_WMMA replaces them on Volta only"},   // needs dp4a
    {"glm_prompt_experts", "", 0u, "", "", true,
     "the llama.cpp MMQ wrapper (moe_mmq.cu, CUDA+HIP) - today's base/default everywhere: the fallback on sm_60 (no dp4a: the vmad path), the base on HIP, and the base whenever PF_WMMA is off"},   // portable
};

// ---- the fat-binary target list (PLAN item 2: "the build's CUDA/HIP target list comes
// from the registry's capability classes (sm_60..current, gfx11/12), so an untested card in
// a supported class gets the class's kernels"; D-005: "untested cards must work") ----
//
// Per class, the targets the fat binary compiles the class's kernels for: every NVIDIA
// class's compute capabilities (sm_60 .. the current one); AMD's gfx11/12 parts (the WMMA
// kernels' compile targets today, gfx_arch.hpp's lists).  Outside the list: gfx906's wave64
// compat build, CDNA, RDNA2 and the CPU/Metal backends.  Every target in the list
// classifies back to a class (the tests pin the round trip) - an untested card in a
// supported class is a target of its class, and pick never consults a list of tested cards.

struct KernelBuildTargets {
  const char* cls;          // the class the targets are its kernels'
  const char* backend;      // cuda | hip
  const char* const* targets;
  std::size_t n;
};

constexpr const char* kClsBuild_nv_c60[] = {"sm_60"};
constexpr KernelBuildTargets kBuild_nv_c60 = {"nv.c60", "cuda", kClsBuild_nv_c60, 1};
constexpr const char* kClsBuild_nv_c61[] = {"sm_61", "sm_62"};
constexpr KernelBuildTargets kBuild_nv_c61 = {"nv.c61", "cuda", kClsBuild_nv_c61, 2};
constexpr const char* kClsBuild_nv_c70[] = {"sm_70", "sm_72"};
constexpr KernelBuildTargets kBuild_nv_c70 = {"nv.c70", "cuda", kClsBuild_nv_c70, 2};
constexpr const char* kClsBuild_nv_c75[] = {"sm_75"};
constexpr KernelBuildTargets kBuild_nv_c75 = {"nv.c75", "cuda", kClsBuild_nv_c75, 1};
constexpr const char* kClsBuild_nv_c80[] = {"sm_80", "sm_86", "sm_87"};
constexpr KernelBuildTargets kBuild_nv_c80 = {"nv.c80", "cuda", kClsBuild_nv_c80, 3};
constexpr const char* kClsBuild_nv_c89[] = {"sm_89"};
constexpr KernelBuildTargets kBuild_nv_c89 = {"nv.c89", "cuda", kClsBuild_nv_c89, 1};
constexpr const char* kClsBuild_nv_c90a[] = {"sm_90a"};
constexpr KernelBuildTargets kBuild_nv_c90a = {"nv.c90a", "cuda", kClsBuild_nv_c90a, 1};
constexpr const char* kClsBuild_nv_c100a[] = {"sm_100a", "sm_103a"};
constexpr KernelBuildTargets kBuild_nv_c100a = {"nv.c100a", "cuda", kClsBuild_nv_c100a, 2};
constexpr const char* kClsBuild_nv_c120[] = {"sm_120", "sm_121"};
constexpr KernelBuildTargets kBuild_nv_c120 = {"nv.c120", "cuda", kClsBuild_nv_c120, 2};
constexpr const char* kClsBuild_amd_rdna3[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103"};
constexpr KernelBuildTargets kBuild_amd_rdna3 = {"amd.rdna3", "hip", kClsBuild_amd_rdna3, 4};
constexpr const char* kClsBuild_amd_rdna35[] = {"gfx1150", "gfx1151"};
constexpr KernelBuildTargets kBuild_amd_rdna35 = {"amd.rdna35", "hip", kClsBuild_amd_rdna35, 2};
constexpr const char* kClsBuild_amd_rdna4[] = {"gfx1200", "gfx1201"};
constexpr KernelBuildTargets kBuild_amd_rdna4 = {"amd.rdna4", "hip", kClsBuild_amd_rdna4, 2};

constexpr KernelBuildTargets kKernelBuildTargets[] = {
    kBuild_nv_c60,
    kBuild_nv_c61,
    kBuild_nv_c70,
    kBuild_nv_c75,
    kBuild_nv_c80,
    kBuild_nv_c89,
    kBuild_nv_c90a,
    kBuild_nv_c100a,
    kBuild_nv_c120,
    kBuild_amd_rdna3,
    kBuild_amd_rdna35,
    kBuild_amd_rdna4,
};

constexpr const char* kKernelBuildTargetsCuda[] = {"sm_60", "sm_61", "sm_62", "sm_70", "sm_72", "sm_75", "sm_80", "sm_86", "sm_87", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120", "sm_121"};
constexpr const char* kKernelBuildTargetsHip[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"};

// Whether a target is in the build's fat-binary list (the class's kernels are compiled for
// it; an untested card of a supported class finds them here).
inline bool in_build_target(const char* const* targets, std::size_t n, const char* target) {
  for (std::size_t i = 0; i < n; ++i)
    if (std::strcmp(targets[i], target) == 0) return true;
  return false;
}

// ---- classify: the card's capability class, "" when unknown ----

inline const KernelClass* class_of(const char* id) {
  if (id == nullptr) return nullptr;
  for (const auto& c : kKernelClasses)
    if (std::strcmp(c.id, id) == 0) return &c;
  return nullptr;
}

// A gcnArchName with the feature suffix out ("gfx1201:sramecc-:xnack-" -> "gfx1201"),
// gfx_arch.hpp's gfx_arch_is semantics.
inline std::string gcn_base(const char* gcn) {
  if (gcn == nullptr) return std::string();
  const char* colon = std::strchr(gcn, ':');
  return colon == nullptr ? std::string(gcn) : std::string(gcn, static_cast<std::size_t>(colon - gcn));
}

// An exact cc target string ("sm_61", "sm_100a") -> the class that names it, "" when
// none does (the build-target lists classify back through this).
inline const char* classify_cc_target(const char* target) {
  if (target == nullptr) return "";
  for (const auto& c : kKernelClasses)
    for (std::size_t i = 0; i < c.ncc; ++i)
      if (std::strcmp(c.cc[i], target) == 0) return c.id;
  return "";
}

// An exact cc ("sm_61"; the `a` variants are separate compile targets, so sm_90 does not
// match sm_90a - an `a` class's card is named by its build, not by its cc).
inline const char* classify_cc(int major, int minor) {
  char target[16];
  std::snprintf(target, sizeof(target), "sm_%d%d", major, minor);
  return classify_cc_target(target);
}

// A gcnArchName: exact targets, then the one-digit families ("gfx103x" names the gfx103N
// parts; a name the families do not cover is unknown - the portable path + one line).
inline const char* classify_gfx(const char* gcn) {
  const std::string base = gcn_base(gcn);
  if (base.empty()) return "";
  for (const auto& c : kKernelClasses)
    for (std::size_t i = 0; i < c.ngfx; ++i) {
      const std::string t(c.gfx[i]);
      if (t == base) return c.id;
      if (t.size() > 0 && t[t.size() - 1] == 'x' && base.size() == t.size()
          && base[t.size() - 1] >= '0' && base[t.size() - 1] <= '9'
          && base.compare(0, t.size() - 1, t, 0, t.size() - 1) == 0) return c.id;
    }
  return "";
}

// A Metal chip: the chip generation in its name ("Apple M4 Pro" -> M4 -> apple9).  The
// generation token matches whole - a letter or digit on either side is no match - so a
// hypothetical future "M10"-generation part does not hit "M1" (the review's N2;
// outside CFG-5's M1..M4 today).
inline bool metal_token_whole(const std::string& name, const char* token) {
  const auto alnum = [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  const std::size_t tlen = std::strlen(token);
  std::size_t pos = 0;
  while ((pos = name.find(token, pos)) != std::string::npos) {
    const bool left_ok = (pos == 0 || !alnum(name[pos - 1]));
    const bool right_ok = (pos + tlen >= name.size() || !alnum(name[pos + tlen]));
    if (left_ok && right_ok) return true;
    pos += tlen;
  }
  return false;
}

inline const char* classify_metal(const char* chip) {
  if (chip == nullptr) return "";
  const std::string name(chip);
  for (const auto& c : kKernelClasses)
    for (std::size_t i = 0; i < c.nmetal; ++i)
      if (c.metal[i][0] != '\0' && metal_token_whole(name, c.metal[i])) return c.id;
  return "";
}

// ---- pick: the best registered variant for (op, quant) on the device's OWN class ----

// ARCH 4.1: "pick(op, quant, device) takes the best registered variant whose `needs` the
// device's OWN class declares and whose `targets` include the device's fat-binary target. It
// never picks from a list of tested cards."  Here: the class's caps carry every bit the
// variant needs, the variant's backend serves the class, and its exact class (when it names
// one) is the class itself.  Registration order is the tie-break.  No variant fits (an
// unknown class, or a class declaring none of the needs): the op's portable variant - one
// log line via fallback_line, never an abort (PLAN item 3).
inline const KernelVariant* pick(const char* op, const char* quant, const char* class_id) {
  const KernelClass* cls = class_of(class_id);
  const std::uint32_t caps = cls == nullptr ? 0u : cls->caps;
  for (const auto& v : kKernelVariants) {
    if (v.portable || std::strcmp(v.op, op) != 0) continue;
    if (v.quant[0] != '\0' && (quant == nullptr || std::strcmp(v.quant, quant) != 0)) continue;
    if (v.needs & ~caps) continue;   // the class's OWN declaration, never inherited (CFG-5)
    if (v.backend[0] != '\0' && (cls == nullptr || std::strcmp(v.backend, cls->backend) != 0)) continue;
    if (v.exact_class[0] != '\0' && (cls == nullptr || std::strcmp(v.exact_class, cls->id) != 0)) continue;
    return &v;
  }
  for (const auto& v : kKernelVariants)
    if (!std::strcmp(v.op, op) && v.portable
        && (v.backend[0] == '\0' || (cls != nullptr && std::strcmp(v.backend, cls->backend) == 0)))
      return &v;
  return nullptr;   // never for the ops the registry carries: every op has a portable variant
}

// The one log line a fallback names (PLAN item 3): single line, no abort.  log_fallback_once
// below prints it, once per (op, class) pair; the engine's wiring is card work.  A null or
// empty op or class reads "unknown": the line never concatenates a null.
inline std::string fallback_line(const char* op, const char* class_id) {
  const char* cls = (class_id == nullptr || class_id[0] == '\0') ? "unknown" : class_id;
  const char* o = (op == nullptr || op[0] == '\0') ? "unknown" : op;
  return std::string("saguaro: ") + o + ": class '" + cls
       + "' declares none of the capabilities the registered variants need - the portable "
       + "kernel runs (one line; nothing is aborted)";
}

// PLAN item 3: "Unknown capability = the portable kernel + one log line, never an abort."
// The line, on stderr, once per (op, class) pair - a card that falls back on every step of
// every request says so once, not per request (CFG-5's "says so once").  Returns whether
// this call printed it.  Never aborts: the portable kernel runs either way.
inline bool log_fallback_once(const char* op, const char* class_id) {
  static std::mutex m;
  static std::set<std::string> said;
  const std::string key = std::string(op == nullptr ? "" : op) + "\n"
                        + (class_id == nullptr ? "" : class_id);
  std::lock_guard<std::mutex> g(m);
  if (!said.insert(key).second) return false;
  std::fprintf(stderr, "%s\n", fallback_line(op, class_id).c_str());
  return true;
}

}  // namespace saguaro::config
