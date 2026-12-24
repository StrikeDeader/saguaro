// include/saguaro_qfn/kernels/df2_head_q4.hpp - SAGUARO_DF2_HEAD_Q4: the DFlash2 drafter's gathered head re-quantized to
// Q4_0 on the device (core/dflash2.cpp's bind; the kernel in src/kernels/cuda/dflash2.cu).
//
// The P100-kernels survey's idea 6, re-implemented (its repo carries no license): the draft head is the target's
// head gathered to the draft vocabulary, usually Q8_0 or Q6_K and the drafter's largest piece (34 bytes per 32
// values for Q8_0).  Q4_0 costs 18 per 32 and native_mmvq has the Q4_0 path, so the gathered rows are re-quantized
// here and the head is read as Q4_0 - about half the VRAM, the survey's 84.1 -> 44.5 MiB on a 16 GB card being
// about 16-20 more expert slots.  The drafter only proposes, so the output stays exact; acceptance is the card
// measurement.  Only the gathered head (a draft vocabulary file given) is re-quantized - the target's own head is
// not the drafter's to touch.
//
// The arithmetic is ggml's at the pinned llama.cpp (third_party/ggml/VERSION.txt), transcribed the way
// dequant_bf16.cu transcribes it: dequantize_row_q8_0 / dequantize_row_q6_K for the source rows and
// quantize_row_q4_0_ref for the Q4_0 block (d = the value of the largest |x| over -8, stored as fp16; the code =
// the truncated x/d + 8.5 clamped to 0..15, the first half of the block in the low nibbles).  df2_head_q4_test
// checks the transcription against ggml's own functions, byte for byte, on random rows.
//
// Host and device from one source, as f16_bits.hpp: on the device df2_mul_rn / df2_add_rn keep the quantizer's
// x*id + 8.5 as two roundings - an FMA contraction would move a code at a tie - and the host copy is compiled
// -ffp-contract=off by its test for the same reason.  f16_from_f32 is ggml's GGML_FP32_TO_FP16 to the bit over
// every finite f32 pattern (checked exhaustively; the test re-checks the values that reach it here).
#pragma once

#include "saguaro_qfn/kernels/f16_bits.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

/// One Q4_0 block: the fp16 scale's bits, then 16 bytes of nibbles - ggml's block_q4_0, native_mmvq's Q40Block.
struct df2_q4_block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(df2_q4_block) == 18 && offsetof(df2_q4_block, qs) == 2, "the Q4_0 block is 18 bytes");

/// A rounded multiply that no compiler contracts into an FMA.  The CUDA device takes __fmul_rn, which NVIDIA never
/// contracts; every other shape takes the plain multiply (the test translation unit is compiled -ffp-contract=off).
/// A HIP build takes the plain multiply under `#pragma clang fp contract(off)`, NOT the __fmul_rn form: HIP's
/// __fmul_rn is itself a plain product clang may fuse into the caller's add, so the spelling buys nothing - the
/// pragma is what keeps an inlined a*b + c pair two roundings and a code from moving at a tie (the tree's
/// card-verified pattern for exactly this: iq_kernels.cu's swiglu_q8_1_entries_kernel, the gfx906 shim's
/// strata_fmul_rn).  The pragma governs both HIP passes and clang honours it in the host pass too, so no pass
/// depends on ROCm carrying the intrinsic's name.
STRATA_HD inline float df2_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#elif defined(__HIPCC__)
#pragma clang fp contract(off)
    return a * b;
#else
    return a * b;
#endif
}

/// The rounded add above's partner (same three shapes; under HIP the add takes the same pragma).
STRATA_HD inline float df2_add_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#elif defined(__HIPCC__)
#pragma clang fp contract(off)
    return a + b;
#else
    return a + b;
#endif
}

/// ggml's quantize_row_q4_0_ref for one 32-value block.  x is finite; the scan keeps the FIRST value of the
/// largest magnitude (ggml's `amax < fabsf(v)`), so a tie resolves as ggml resolves it.
STRATA_HD inline void df2_quant_q4_0_block(const float* x, df2_q4_block* y) {
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        const float a = fabsf(v);
        if (amax < a) {
            amax = a;
            max = v;
        }
    }
    const float d = max / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    y->d = f16_from_f32(d);
    for (int j = 0; j < 16; ++j) {
        // |x*id| <= 8(1 + eps) here, so x*id + 8.5 is in [0.5, 16.5] and the truncation lands in [0, 16]: the
        // clamp only ever pulls the 16 back to 15, as ggml's MIN(15, ...) does
        const int q0 = (int) df2_add_rn(df2_mul_rn(x[j], id), 8.5f);
        const int q1 = (int) df2_add_rn(df2_mul_rn(x[j + 16], id), 8.5f);
        y->qs[j] = (uint8_t) ((q0 < 0 ? 0 : (q0 > 15 ? 15 : q0)) | ((q1 < 0 ? 0 : (q1 > 15 ? 15 : q1)) << 4));
    }
}

/// ggml's dequantize_row_q8_0 for one 34-byte block (32 values): the code times the block's scale.
STRATA_HD inline void df2_dq_q8_0_block(const uint8_t* blk, float* out) {
    const float d = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
    for (int j = 0; j < 32; ++j) out[j] = (float) (int8_t) blk[2 + j] * d;
}

/// ggml's dequantize_row_q6_K for one 32-value group of a row: `super` the 210-byte superblock's start (8 groups
/// per 256 values), `gi` the group's index within the row (0..7).  The value is d * the group's int8 scale times
/// the 6-bit code less 32, in that order, as ggml multiplies them.
STRATA_HD inline void df2_dq_q6_k_group(const uint8_t* super, int gi, float* out) {
    const int n = gi / 4, qu = gi % 4;
    const uint8_t* ql = super + 64 * n;
    const uint8_t* qh = super + 128 + 32 * n;
    const int8_t* sc = reinterpret_cast<const int8_t*>(super + 192) + 8 * n;
    const float d = f32_from_f16((uint16_t) (super[208] | (super[209] << 8)));
    for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        int q;
        if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        out[l] = d * (float) sc[is + 2 * qu] * (float) (q - 32);
    }
}

}  // namespace strata::kernels