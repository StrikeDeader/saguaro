// include/saguaro/kernels/glimmer_splitk.hpp - the split-K decode policy the Glimmer attention kernels share
// (GL0.3a; DESIGN-glimmer-shared.md's "K/V-store split-K/prefill geometry" row: the tiling, the partials'
// layout and the merge order are ONE definition, used by the shared decode kernel (src/kernels, FP16 /
// INT8-g32 / F32) and by the family's INT4-g32 global decode (models/glimmer/kernels), so a partial's
// meaning and the combine's order are the same on every backend and every format.
//
// The policy (the splitk.hpp pattern - "the order is the contract"):
//   * splits_for(len): the split count a launch takes for `len` keys - one split per ~kGlmSplitChunk keys,
//     clamped to [1, kGlmMaxSplits];
//   * chunk_range: split s of `splits` over [0, len) - begin = s*len/splits, end = (s+1)*len/splits, so the
//     ranges tile [0, len) exactly, in order, disjointly, and the TAIL splits take the remainder (the same
//     tiling strata::kernels::splitk::unit_range gives the GEMV splits);
//   * the partials: per (unit, split, q row) one (m, l, o[head_dim]) triple, m the range's score maximum,
//     l = sum(exp(s - m)), o = sum(exp(s - m) * v) - the online-softmax statistics, f32;
//   * merge_partial: per q row, m* = the splits' maximum, then l* and o* accumulate the splits IN ORDER
//     (sequential, from 0 - never a tree), out = o* / l*.  A split with an empty range contributes m =
//     -inf, l = 0 and is inert in the merge.
//
// Host and device: every function here is MAYA_HD (the family's and the shared kernels' backends both
// compile it); the reductions' internals stay per backend, as gdp.hpp's note says - the merge's ORDER is
// what is shared, and the golden-parity tests hold the CPU side to tools/glimmer/ref.py's f64 softmax.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"   // MAYA_HD

#include <cmath>
#include <cstdint>

namespace maya::kernels {

/// The target keys per split and the split ceiling (tuning constants: GL0.9's pass may re-pick them; the
/// partials' layout does not depend on the value, only on the count).
inline constexpr int64_t kGlmSplitChunk = 32;
inline constexpr int64_t kGlmMaxSplits = 64;

/// The split count for `len` keys: one per kGlmSplitChunk rounded up to a power of two, clamped to
/// [1, kGlmMaxSplits].  A split is one warp, so few splits leave a card idle on a short chat; powers of two
/// keep the captured graphs valid until the length doubles.
MAYA_HD inline int64_t glimmer_attn_splits_for(int64_t len) {
    int64_t s = 1;
    while (s < kGlmMaxSplits && s * kGlmSplitChunk < len) s *= 2;
    return s;
}

/// Split `s` of `splits` over [0, len): [begin, end), the ranges tiling exactly and in order.
MAYA_HD inline void glm_splitk_chunk_range(int64_t len, int64_t splits, int64_t s, int64_t* begin, int64_t* end) {
    *begin = s * len / splits;
    *end = (s + 1) * len / splits;
}

/// One (unit, split)'s partials: gqa rows of (2 + head_dim) floats - [row * (2 + head_dim)] = m,
/// [+1] = l, [+2 .. +2 + head_dim) = o.  `stride` is one split's float count.
MAYA_HD inline int64_t glm_splitk_partial_stride(int64_t gqa, int64_t head_dim) { return gqa * (2 + head_dim); }

/// The partials buffer's float count: units (= rows * n_kv) x splits x one split's stride.
MAYA_HD inline int64_t glm_splitk_partials_elems(int64_t units, int64_t splits, int64_t gqa, int64_t head_dim) {
    return units * splits * glm_splitk_partial_stride(gqa, head_dim);
}

/// The merge, per q row: `p` points at split 0's (m, l, o) triple for the row (the split stride is
/// `stride` floats), and the splits are combined IN ORDER - m* the maximum first, then l* and o* as the
/// sequential sums of exp(m_s - m*) weighted partials, out = o* / l*.  `scale` is folded into the scores
/// before the partials are written (the caller's contract), so the merge never sees it.
/// An empty range's partial (m = -inf, l = 0, o = 0) is inert: exp(-inf - m*) = 0.
MAYA_HD inline void glm_splitk_merge_row(const float* p, int64_t stride, int64_t splits, int64_t head_dim,
                                         float* out) {
    float m = p[0];
    for (int64_t s = 1; s < splits; ++s) m = fmaxf(m, p[s * stride]);
    float l = 0.0f;
    for (int64_t s = 0; s < splits; ++s) l += p[s * stride + 1] * expf(p[s * stride] - m);
    for (int64_t d = 0; d < head_dim; ++d) {
        float o = 0.0f;
        for (int64_t s = 0; s < splits; ++s) o += p[s * stride + 2 + d] * expf(p[s * stride] - m);
        out[d] = l > 0.0f ? o / l : 0.0f;
    }
}

}  // namespace maya::kernels