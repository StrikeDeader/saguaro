// include/saguaro_qfn/kernels/splitk.hpp - the inner-dimension (split-K) policy for the wide batched steps.
//
// qe7 (the k5 QEngine survey's idea 10, SURVEY.md): for batched decode windows of several rows the router's
// projection and the DeltaNet a/b projections are small-matrix GEMVs - the router is n_expert rows over
// n_embd, a/b are 2 * ssm_v_heads rows (96 on Flash-Next, 64 on Qwen4) over n_embd - and one block per
// output tile leaves most of the machine waiting on the weight read.  QEngine splits these matrices' inner
// dimension over 2/4 blocks per output tile (flash.cu:6385-6401, ~3% at 8 sequences on a 3090, next-token KL
// flat 0.113 vs 0.114).  This header is the policy both sides share:
//
//   - `unit_range` cuts the reduction axis (weight PAIRS for the router's BF16 MMVF, 8-element chunks for
//     a/b's uint4 walk) into the splits' ranges: the leading splits take the remainder, the ranges tile
//     [0, total) exactly, in order, disjointly.  A split with an empty range contributes 0.
//   - `combine_strided` is the one place the split changes the bits: the partial sums are added SEQUENTIALLY
//     in split order (s = 0 .. splits-1, from 0.0f).  The reduce kernels and the CPU reference below both go
//     through it, so the order is one definition, not two.
//
// The per-split accumulation itself is unchanged from the unsplit kernels (the router's pair loop with its
// two ordered FMAs, the warp butterfly, the block's tree; a/b's 8-FMA-per-chunk walk and its warp butterfly)
// restricted to the split's range - so at splits = 1 the split kernels are the unsplit kernels' own bits, and
// at splits > 1 the only difference from them is the partial sums' combine order.  That is an answer-changing
// difference at near-ties (a reordered sum can flip a top-k tie), which is why the setting is off by default
// and the card A/B - with the KL harness - is the manager's (REPORT-qe7-router-split.md lists them).
//
// The `ref_*` functions below are the CPU reference for the two kernels: they mirror the per-split
// accumulation exactly (the lane striding, the ordered FMAs, the butterfly as a snapshot update - the same
// tree `__shfl_xor_sync` walks), so `splitk_test` checks the tiling and the combine order bitwise on a CPU,
// with no card.  `fmaf` is correctly rounded like the kernels' `__fmaf_rn`; the epilogues' `__expf` /
// `log1pf` are NOT mirrored bitwise (the reference uses the library's, and the test tolerates the difference).
#pragma once

#include "saguaro_qfn/kernels/bf16_bits.hpp"

#include <cmath>
#include <cstdint>

namespace strata::kernels::splitk {

/// The splits ceiling (QEngine splits 2 or 4; the setting takes those and refuses the rest to 1).
constexpr int kMaxSplits = 4;

/// The partial sums' slot count per output: a window holds at most kVerifyMaxT (8) rows, and the partial
/// buffer is laid out [split][row][slot] so one output's partials are `kPartK` floats apart per row.
constexpr int kPartK = 8;

/// The splits a launch takes: 2 and 4 are the split counts, everything else (0, 1, 3, 8, ...) is 1 - the
/// unsplit kernels.  The setting's value is parsed by the caller; this is the clamp the kernels also apply.
STRATA_BF16_HD inline int splits_for(int requested) { return requested == 2 || requested == 4 ? requested : 1; }

/// Split `s` of `splits` over `total` units: [begin, end), the bounds being floor(s * total / splits) - the
/// ranges tile [0, total) exactly, in order, disjointly, and the TAIL splits take the remainder (total = 10,
/// splits = 4 -> sizes 2, 3, 2, 3).  `splits` is at least 1 and `s` in [0, splits); `total` may be smaller
/// than `splits`, which leaves the tail splits empty (begin == end) - they contribute a 0 partial and the
/// combine is unchanged by it.
STRATA_BF16_HD inline void unit_range(int total, int splits, int s, int* begin, int* end) {
    *begin = (int)((int64_t) s * total / splits);
    *end = (int)((int64_t) (s + 1) * total / splits);
}

/// The combine: the partials at `p`, `stride` floats apart (the kernel's layout puts one output's partials
/// that far), added in split order from 0.0f.  Sequential, not a tree - the order is the contract.
STRATA_BF16_HD inline float combine_strided(const float* p, int64_t stride, int splits) {
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) acc += p[(int64_t) s * stride];
    return acc;
}

// ---- the CPU reference (host only; the kernels mirror it, splitk.cu) ----

/// One butterfly stage's worth of `__shfl_xor_sync` walked on an array: every lane's value becomes
/// value + value(lane ^ off), all lanes reading the stage's start.  After 16, 8, 4, 2, 1 every lane holds
/// the same sum - the warp's, in the tree order the kernel's shuffle walks.
inline float butterfly32(float v[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        float snap[32];
        for (int l = 0; l < 32; ++l) snap[l] = v[l];
        for (int l = 0; l < 32; ++l) v[l] = snap[l] + snap[l ^ off];
    }
    return v[0];
}

/// One split's partial for ONE router output row: what `bf16_f32_mmvf_splitk_kernel`'s block computes -
/// the lanes striding the split's pair range with the two ordered FMAs (low half first, then the high), the
/// warp butterfly per warp, then the block's tree over the warps' sums (zero past the warp count, the way
/// the kernel's zeroed `partials` makes it).  `block` is the launch's BLOCK_SIZE (32..256).
inline float ref_mmvf_partial(const float* x, const uint16_t* wrow, int n_in, int block, int splits, int s) {
    int begin = 0, end = 0;
    unit_range(n_in / 2, splits, s, &begin, &end);
    const int warps = block / 32;
    float lane[256];   // the launches' BLOCK_SIZE is at most 256
    for (int t = 0; t < block; ++t) {
        float acc = 0.0f;
        for (int pair = begin + t; pair < end; pair += block) {
            const uint32_t weight = (uint32_t) wrow[2 * pair] | ((uint32_t) wrow[2 * pair + 1] << 16);
            acc = std::fmaf(f32_from_bf16((uint16_t) weight), x[2 * pair], acc);
            acc = std::fmaf(f32_from_bf16((uint16_t) (weight >> 16)), x[2 * pair + 1], acc);
        }
        lane[t] = acc;
    }
    float wsum[32] = {0.0f};
    for (int w = 0; w < warps; ++w) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = lane[w * 32 + l];
        wsum[w] = butterfly32(v);
    }
    return butterfly32(wsum);
}

/// The whole router projection's reference output: every row is `ref_mmvf_partial`'s splits partials combined
/// in split order - `bf16_f32_mmvf_splitk_reduce_kernel`'s job.  One token row (the kernels' NT > 1 form
/// repeats this per token with the same weights; the order per output does not depend on NT).
inline void ref_mmvf(const float* x, const uint16_t* w, int n_in, int n_out, int block, int splits, float* y) {
    for (int o = 0; o < n_out; ++o) {
        const uint16_t* row = w + (int64_t) o * n_in;
        float part[kMaxSplits];
        for (int s = 0; s < splits; ++s) part[s] = ref_mmvf_partial(x, row, n_in, block, splits, s);
        y[o] = combine_strided(part, 1, splits);
    }
}

/// One split's partial for ONE a/b row, all T tokens (T at most kPartK): what `gdn_ab_splitk_kernel`'s warp
/// computes - the lanes striding the split's 8-element chunk range, the body's eight ordered FMAs per chunk
/// (w0..w7 against xa.x..xb.w), then the warp butterfly.  `acc` takes T partials.
inline void ref_gdn_ab_partial(const float* x, const uint16_t* wrow, int n, int splits, int s, int T, float* acc) {
    int begin = 0, end = 0;
    unit_range(n / 8, splits, s, &begin, &end);
    float lane[32][8];   // one accumulator chain per token, per lane
    for (int l = 0; l < 32; ++l) {
        for (int t = 0; t < 8; ++t) lane[l][t] = 0.0f;
        for (int j = begin + l; j < end; j += 32) {
            const uint16_t* e = wrow + (int64_t) j * 8;
            const float w[8] = {f32_from_bf16(e[0]), f32_from_bf16(e[1]), f32_from_bf16(e[2]), f32_from_bf16(e[3]),
                                f32_from_bf16(e[4]), f32_from_bf16(e[5]), f32_from_bf16(e[6]), f32_from_bf16(e[7])};
            for (int t = 0; t < T; ++t) {
                const float* xt = x + (int64_t) t * n + (int64_t) j * 8;
                float a = lane[l][t];
                a = std::fmaf(w[0], xt[0], a);
                a = std::fmaf(w[1], xt[1], a);
                a = std::fmaf(w[2], xt[2], a);
                a = std::fmaf(w[3], xt[3], a);
                a = std::fmaf(w[4], xt[4], a);
                a = std::fmaf(w[5], xt[5], a);
                a = std::fmaf(w[6], xt[6], a);
                a = std::fmaf(w[7], xt[7], a);
                lane[l][t] = a;
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = lane[l][t];
        acc[t] = butterfly32(v);
    }
}

/// The a/b epilogues on a combined accumulator, the library's transcendentals (the kernels' `__expf` /
/// `log1pf` differ in the last ulps or two; the test tolerates that, the accumulator itself is checked bitwise).
inline float ref_beta(float a) { return 1.0f / (1.0f + std::exp(-a)); }
inline float ref_gate(float a, float dt, float ssm_a) {
    const float v = a + dt;
    const float sp = v > 20.0f ? v : std::log1p(std::exp(v));
    return sp * ssm_a;
}

/// The partials buffer's floats for `rows` output rows (the router's are n_expert, a/b's are 2 * h_v); one
/// buffer of the larger serves both.
inline int64_t splitk_scratch_floats(int64_t rows) { return (int64_t) kMaxSplits * rows * kPartK; }

}  // namespace strata::kernels::splitk

namespace strata::kernels {

// ---- the kernels (src/kernels/cuda/splitk.cu), in strata::kernels beside the kernels they split ----
//
// Each takes the partials buffer the caller carves (splitk::splitk_scratch_floats: kMaxSplits * rows *
// kPartK floats, [split][row][slot]) and throws std::invalid_argument / std::runtime_error on bad arguments
// or a failed launch.  `splits` goes through splitk::splits_for: anything but 2 or 4 is refused (the caller
// checks the setting before calling - the split path exists to be A/B'd, not to silently fall back).

/// The router projection's split: `bf16_gemv_fp32_mmvf` / `_multi` restricted to split ranges, n_tok rows,
/// the partials combined in split order into y[k * ldy + o].  The bits at splits = 1 are the multi kernel's;
/// above it the combine reorders (see the header's note).
void bf16_gemv_fp32_mmvf_splitk(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                                int64_t n_out, int n_tok, int splits, float* partials, void* stream);

/// The a/b gates' split (the BF16 rows): `gdn_ab_multi` restricted to split ranges, the partials combined
/// and the body's epilogue applied in the reduce.  Rows are 2 * h_v (alpha's then beta's), n_tok tokens.
void gdn_ab_splitk(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt,
                   const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, int n_tok, int splits,
                   float* partials, void* stream);

/// The same from Q8_0 rows (Qwen4's ssm_beta_alpha): `gdn_ab_multi_q8` restricted to split ranges.
void gdn_ab_splitk_q8(const float* x, const void* w_alpha, const void* w_beta, const float* dt, const float* ssm_a,
                      float* gate, float* beta, int n_embd, int h_v, int n_tok, int splits, float* partials,
                      void* stream);

}  // namespace strata::kernels