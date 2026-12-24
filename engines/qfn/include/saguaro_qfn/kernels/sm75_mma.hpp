// include/saguaro_qfn/kernels/sm75_mma.hpp - the INT8 tensor-core expert decode arithmetic for sm_75+ (SAGUARO_SM75_EXPERT_MMA),
// host and device, shared verbatim by the kernel (src/kernels/cuda/iq_kernels.cu) and the CPU test
// (src/kernels/sm75_mma_test.cpp).
//
// WHY.  A decode/verify window routes 8-16 rows per expert group (MTP --spec 3 x 2-4 chats); there the staged dp4a
// kernels (KQ_SPLIT / EXPERT_V2K / KQL) start to bind, and a Turing card's INT8 tensor core (mma.sync
// m8n8k16 s8.s8.s32, ~130 TOPS vs dp4a's ~32) has the headroom and the joules (T4, 70 W cap) to spend it.  The path
// keeps the weights in their GGUF blocks and the activations q8_1 (the decode quantizer's own blocks), feeds the
// tensor core the 4-code fragments its lane layout wants, and accumulates every 32-value chunk in exact int32 -
// the float scale step then folds the block's fp16 scales the way the dp4a tiles (include/saguaro_qfn/kernels/
// dp4a_mmq.hpp) do, one type at a time.  Groups below SAGUARO_SM75_EXPERT_MMA_MIN entries stay on the staged dp4a
// kernels (memory-bound there; an m8n8k16 tile wastes 7 of its 8 rows), and the switch is opt-in because the float
// step is NOT bitwise the old one's (below).
//
// THE TILING (one kernel per half, gate/up and down; the geometry is the compiled one, kGeoN x kGeoFF).  A block of
// 256 threads owns 128 output rows of one expert group; a warp owns 16 of them (two n8 tiles); a wave stages 16
// entries' q8_1 activations in shared memory and walks the row's 32-value chunks, each chunk two m8n8k16 steps
// (k 0-15, 16-31) per (entry tile, row tile).  The mma's lane layout (the PTX ISA's, the same decomposition
// src/prefill/moe_fused.cu's sm_75 branch documents for m16n8k32): A = 8 entries x 16 k, a lane holds entry
// lane/4's codes 4*(lane%4)..+3; B = 16 k x 8 rows, a lane holds row lane/4's codes 4*(lane%4)..+3; D: a lane
// holds entry lane/4's rows 2*(lane%4) and 2*(lane%4)+1.  An entry's activation sum sa (the min term's multiplier)
// is the lane's 4 codes plus its quad's, __shfl_xor_sync 1 then 2.
//
// EXACTNESS.  The integer side is exact everywhere and order-free: int8 x int8 products and their 32-value (Q4_K /
// Q5_K / Q8_0) or 16-value (Q6_K) sums fit int32 with room (worst |i32 * sc|: Q5_K 32*127*31*63 = 7.9M, Q6_K
// 16*127*32*128 = 8.3M after the -32 fold, both < 2^24, so every (float) conversion below is exact too), and the
// tensor core's int32 accumulation of the two k halves is the same integer any order gives.  The FLOAT side is not
// the old path's, and that is the switch's whole cost - say exactly where it differs, per type, against the
// canonical row dot (the lane-strided call loop over Fmt<TY>::dot plus warp_sum that every staged kernel reproduces
// bit for bit):
//   * Q4_K / Q5_K - canonical: per 16-value call, per 8-value half: sumf_d += d8 * (dot8 * sc), sumf_m += d8 *
//     (dot8' * mn) (the integer dot times the 6-bit scale is an exact int; the d8 product and the += each round),
//     the call returns dm.x * sumf_d - dm.y * sumf_m; lanes sum their calls, then the warp butterfly.  Here: per
//     32-value chunk acc_d = fmaf(d8, (float)(i32 * sc), acc_d) and acc_m = fmaf(d8, (float)(sa * mn), acc_m) -
//     ONE rounding per chunk term instead of two per 8-value half - and the block's d / dmin fold once per 256-value
//     super-block: row_sum += fmaf(d, acc_d, -(dmin * acc_m)).  The summation tree differs (per-lane chunk order +
//     super-block folds vs lane-strided calls + butterfly), the scale folding granularity differs.
//   * Q6_K - canonical: per 8-value call sumf += d8 * (dot4 * sc) over the -32-shifted codes, the call returns
//     d * sumf.  Here: per 16-value group t = (i16 - 32 * sa) * sc (exact int - the -32 fold rides the integer
//     exactly, as sub_q6 in dp4a_mmq.hpp does), acc = fmaf(d8, (float) t, acc), and the block's d folds per
//     super-block: row_sum = fmaf(d, acc, row_sum).
//   * Q8_0 - canonical: per 8-value call (d_w * d_a) * (float) sumi, two rounded muls plus the +=.  Here: per
//     32-value block P = d_w * d_a (the same rounded product), row_sum = fmaf(P, (float) i32, row_sum).
// So: same exact integers, regrouped float scale/accumulation - the class SAGUARO_MMQ_DP4A (docs/SETTINGS.md) and
// issue #16's kernel set: OPT-IN, judged with tools/qfn/kl.py, never a bitwise claim.  What IS pinned: the
// expressions and their order, shared verbatim by the kernel and the CPU test here - the value-to-byte orders are
// include/saguaro_qfn/artifact/dequant.hpp's (the dequantizer that loads the model; the CPU test reproduces its floats
// EXACTLY), the fragment words are this header's frag_* builders (the kernel feeds the mma exactly these), and the
// float steps are the step_* / super_* functions below (explicit fmaf everywhere; the test builds with
// -ffp-contract=off, the device's fmaf is __fmaf_rn - no mul+add contracts into a different chain on either side).
//
// The block layouts are ggml-common.h's, as dp4a_mmq.hpp documents them (Q4_K {dm, scales[12], qs[128]} 144 B,
// Q5_K {dm, scales[12], qh[32], qs[128]} 176 B, Q6_K {ql[128], qh[64], scales[16], d} 210 B with d LAST, Q8_0
// {d, qs[32]} 34 B); the 210 and 34 strides are not 4-byte aligned, so every weight word here is a byte-built ld4
// (dp4a_mmq.hpp's) - host and device read the same bytes without an alignment assumption.  No CUDA names escape the
// device branches, so the CPU test includes this header directly.
#pragma once

#include "saguaro_qfn/kernels/dp4a_mmq.hpp"

#include <cstdint>

namespace strata::kernels::sm75mma {

using dp4a::ld4;
using dp4a::ld_h;
using dp4a::qh_per_byte;
using dp4a::qk_scale_min;

/// The four types this path tiles, by their ggml.h ids (the pinned fork: Q4_K 12, Q5_K 13, Q6_K 14, Q8_0 8).
constexpr int TY_Q4_K = 12, TY_Q5_K = 13, TY_Q6_K = 14, TY_Q8_0 = 8;

/// Bytes in one weight block: the field sums of ggml-common.h's structs (dp4a_mmq.hpp's table; the .cu static_asserts
/// each entry against `sizeof(block_q*_K)`).
STRATA_HD constexpr int block_bytes(int ty) { return ty == TY_Q4_K ? 144 : ty == TY_Q5_K ? 176 : ty == TY_Q6_K ? 210 : 34; }

/// Whether `ty`'s weight row is whole 256-value super-blocks (the K-quants; Q8_0's blocks are 32 values).
STRATA_HD constexpr bool superblocked(int ty) { return ty == TY_Q4_K || ty == TY_Q5_K || ty == TY_Q6_K; }

// ---- the weight codes, per value: the reference the fragment builders below must equal (the CPU test pins both,
// against dequant.hpp's floats and against the builders' words).  Value v (0..255) of the block; the orders are
// dequant.hpp's, as dp4a_tile_parity.cpp's decode() (itself pinned against dequant.hpp).
STRATA_HD inline int code_at(int ty, const uint8_t* b, int v) {
    if (ty == TY_Q4_K) {
        const int g = v / 32;
        const uint8_t q = b[16 + 32 * (g / 2) + (v % 32)];
        return (g & 1) ? (q >> 4) : (q & 0xF);
    }
    if (ty == TY_Q5_K) {
        const int g = v / 32;
        const uint8_t q = b[48 + 32 * (g / 2) + (v % 32)];
        const int nib = (g & 1) ? (q >> 4) : (q & 0xF);
        return nib | (((b[16 + (v % 32)] >> g) & 1u) << 4);
    }
    if (ty == TY_Q6_K) {
        const int h = v / 128, u = v % 128, l = u % 32, c = u / 32;
        const uint8_t ql = b[64 * h + 32 * (c & 1) + l];
        const int nib = (c >= 2) ? (ql >> 4) : (ql & 0xF);
        const uint8_t qh = b[128 + 32 * h + l];
        return nib | (((qh >> (2 * c)) & 3u) << 4);
    }
    return (int) (int8_t) b[2 + v];
}

// ---- the fragment words: the 4 codes (values u0..u0+3, u0 a multiple of 4) one mma lane feeds, as one .b32 ----
// Q4_K / Q5_K: group g (0..7, 32 values a group; the nibble position fixed by g's parity - two groups per 32 bytes)
// and the 5th-bit plane (value v takes bit g of byte v%32; nullptr plane for Q4_K).  The byte-built words: the
// kernel's Q4_K / Q5_K rows are 4-byte aligned and an int load would do, but ONE expression both sides run is
// worth more than the load width (dp4a_mmq.hpp's sub_qk45 reads the same blocks the same way).
STRATA_HD inline uint32_t frag_qk45(const uint8_t* blk, bool q5, int g, int u0) {
    const uint8_t* qs = blk + (q5 ? 48 : 16);
    uint32_t w = (ld4(qs + 32 * (g / 2) + u0) >> ((g & 1) * 4)) & 0x0F0F0F0Fu;
    if (q5) w |= qh_per_byte(ld4(blk + 16 + u0), g);
    return w;
}
/// Q6_K: one 16-value group gg (0..15; the -32 offset is the float step's, exact in integers) - the strided halves,
/// the 2-bit highs at bits 2c..2c+1 (sub_q6's words).
STRATA_HD inline uint32_t frag_q6(const uint8_t* blk, int gg, int u0) {
    const int h = gg / 8, c = (gg % 8) / 2;
    const uint32_t ql = ld4(blk + 64 * h + 32 * (c & 1) + 16 * (gg & 1) + u0);
    const uint32_t qh = ld4(blk + 128 + 32 * h + 16 * (gg & 1) + u0);
    return ((ql >> ((c >= 2) * 4)) & 0x0F0F0F0Fu) | (((qh >> (2 * c)) & 0x03030303u) << 4);
}
/// Q8_0: the four signed codes as stored (no extraction).
STRATA_HD inline uint32_t frag_q8(const uint8_t* blk, int u0) { return ld4(blk + 2 + u0); }

/// The four signed codes of one fragment word summed (a lane's share of its entry's activation sum; the quad's
/// __shfl_xor_sync 1 then 2 completes it).
STRATA_HD inline int sum4(int w) {
    return (int) (int8_t) (w & 0xFFu) + (int) (int8_t) ((w >> 8) & 0xFFu) +
           (int) (int8_t) ((w >> 16) & 0xFFu) + (int) (int8_t) ((w >> 24) & 0xFFu);
}

// ---- the float scale steps: the kernel's and the test's shared expressions (the header comment's EXACTNESS) ----

/// Q4_K / Q5_K one 32-value chunk: i32 the chunk's exact int dot of the codes, sa the activation codes' sum, sc /
/// mn the group's 6-bit scale and min (qk_scale_min), d8 the activation block's fp16 d.  Two accumulators: the
/// q term and the min term ride the block's d / dmin separately to the super-block fold.
STRATA_HD inline void step_qk45(float& acc_d, float& acc_m, float d8, int i32, int sa, int sc, int mn) {
    acc_d = fmaf(d8, (float) (i32 * sc), acc_d);
    acc_m = fmaf(d8, (float) (sa * mn), acc_m);
}
/// Q4_K / Q5_K one 256-value super-block: d / dmin the block's fp16 pair - the q term before the min term, the
/// same order fma_combine (dp4a_mmq.hpp) and vec_dot_q4_K_q8_1_impl_vmmq's `dm.x * sumf_d - dm.y * sumf_m` keep.
STRATA_HD inline void super_qk45(float& row_sum, float d, float dmin, float acc_d, float acc_m) {
    row_sum += fmaf(d, acc_d, -(dmin * acc_m));
}
/// Q6_K one 16-value group: i16 the group's exact int dot of the 6-bit codes, sa their activation sum, sc the
/// signed per-group scale.  The -32 offset folds into the integer exactly (i16 - 32 * sa is the sum of the
/// biased products; |t| <= 16*127*32*128 < 2^24, so the conversion is exact).
STRATA_HD inline void step_q6(float& acc, float d8, int i16, int sa, int sc) {
    acc = fmaf(d8, (float) ((i16 - 32 * sa) * sc), acc);
}
/// Q6_K one super-block: the block's d (LAST in the 210-byte block) folds into the row sum.
STRATA_HD inline void super_q6(float& row_sum, float d, float acc) { row_sum = fmaf(d, acc, row_sum); }
/// Q8_0 one 32-value block: i32 the block's exact int dot, d the weight's fp16 scale, d8 the activation's - the
/// product rounds once (as the canonical (d_w * d_a) does), the fma carries it into the row sum.
STRATA_HD inline void step_q8(float& row_sum, float d, float d8, int i32) {
    const float P = d * d8;
    row_sum = fmaf(P, (float) i32, row_sum);
}

}  // namespace strata::kernels::sm75mma