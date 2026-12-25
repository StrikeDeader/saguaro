// models/nemochonk/kernels/mqa.hpp - NemoChonk's sparse MQA attention (PLAN-nemochonk N0.6): 16 query heads x 256
// over 1 K/V head, the DSA indexer's top-2048 picked rows (N0.5's picks), scale 1/sqrt(256) = 1/16.  The math is
// tools/nemochonk/ref.py's dsa() attention - score = dot(q, k) * scale, softmax over the picked rows, weighted V -
// held to it at every seam by the tiny fixtures (models/nemochonk/tests/mqa_test.cpp): the scores, the max, the
// exps and both sums in f64 in that order, the output f32.
//
// The K/V the kernel reads is the int8 store of kernels/dsa.hpp (Q5: int8 K/V at every context), gathered by the
// picks' positions - a VRAM window or the host tier (N1.4) both arrive here as one pointer, the gather step is the
// only place the store is read.  Decode is split-K + merge (the picked rows split contiguously, each split a
// partial (m, l, o), merged in split order); prefill is the same core over row tiles.  Every entry carries the
// rows dimension (SCHED-1's shared step: any number of conversations, per-row picks), and a row's arithmetic
// depends on nothing but its own inputs - the #35129 ubatch > 64 parity cases pin exactly that.
//
// Library, not a runtime piece (N0): no allocation in the inline core, no device, no env knobs.  The functions
// marked NEMOCHONK_HD are host and device code; the host entries (kernels/mqa.cpp) allocate their scratch.
#pragma once

#include "nemochonk/kernels/dsa.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace nemochonk::mqa {

// ---- the geometry (PLAN-nemochonk sections 3-4; PLAN-nemochonk-flash 4F row N0.6).  The heads and the top-k
// are the file's hparams (attention.head_count, attention.indexer.top_k), the dim is the one K/V head's
// attention.key_length, and the scale is computed from it - never a literal (mqa_scale).  The named Configs
// are the two shipped geometries; a loaded file's own numbers reach the kernels through
// loader/layer_shapes.hpp's mqa_config() (F4).  Nano: 16 query heads x 256; Flash: 32 x 256.
struct Config {
    int heads = 16;     // nemochonk.attention.head_count
    int dim = 256;      // nemochonk.attention.key_length (the one K/V head's width)
    float scale = 0.0625f;  // mqa_scale(dim) = 1 / sqrt(dim)
    int topk = 2048;    // nemochonk.attention.indexer.top_k - the picks per row
};
// 1 / sqrt(dim) in f32.  Exact for the dims this family runs (64 -> 0.125, 256 -> 0.0625), which is why the
// reference's `dot / sqrt(dim)` and the kernel's `dot * scale` agree to the sums' own rounding.
inline constexpr float mqa_scale(int dim) { return 1.0f / std::sqrt((float) dim); }
inline constexpr Config kMqaNano{16, 256, 0.0625f, 2048};
inline constexpr Config kMqaFlash{32, 256, 0.0625f, 2048};

// The kernels' block: the merge's shared reductions are sized by it, so no launcher passes more threads
// (mqa_device.hpp's launchers and N0.11's shape table read it).
inline constexpr int kMqaBlock = 256;

// ---- the kernels' launch shape (N0.11's gfx1201 tuning pass): the block the gather / partial / merge run
// with.  The kernels stride over blockDim.x and their shared reductions are sized kMqaBlock, so any block
// up to kMqaBlock is the same arithmetic (the device test's one-thread run is the limit case).  One choice
// per process, resolved at load (CFG-2: no env knobs): the card batch walks the table and leaves the
// winner selected.  The splits (decode) and the tile (prefill) are the entries' own arguments - the recipe
// varies them beside the shape.
struct MqaShape {
    int block;   ///< the block's threads (<= kMqaBlock; a multiple of 32 on the wave32 cards)
};
inline constexpr MqaShape kMqaShapes[] = {
    {kMqaBlock},   // 0: the library's default
    {128},         // 1: four waves
    {64},          // 2: two waves
};
inline constexpr int kMqaNSHapes = 3;
inline int& mqa_shape_slot() {
    static int s = 0;
    return s;
}
inline void mqa_set_shape(int i) {
    mqa_shape_slot() = (i >= 0 && i < kMqaNSHapes) ? i : 0;
}
inline const MqaShape& mqa_shape() {
    return kMqaShapes[mqa_shape_slot()];
}

// ---- the int8 K/V token row: K's dim codes then V's dim codes (int8), K's kv_blocks scales then V's
// kv_blocks scales (f32) - dsa.hpp's quant_kv / dequant_kv per vector, kv_bytes(dim) a token's total (528 B at
// dim 256, section 3's arithmetic).
NEMOCHONK_HD inline void quant_kv_token(const float* k, const float* v, int dim, std::int8_t* code, float* scale) {
    const int nb = dsa::kv_blocks(dim);
    dsa::quant_kv(k, dim, code, scale);
    dsa::quant_kv(v, dim, code + dim, scale + nb);
}
NEMOCHONK_HD inline void dequant_kv_token(const std::int8_t* code, const float* scale, int dim, float* k, float* v) {
    const int nb = dsa::kv_blocks(dim);
    dsa::dequant_kv(code, scale, dim, k);
    dsa::dequant_kv(code + dim, scale + nb, dim, v);
}

// ---- one head's partial attention over the gathered rows [lo, hi): row i's K is k + i * kstride and V is
// v + i * vstride (the gather writes K and V side by side, so kstride = vstride = 2 * dim and v = k + dim).
// score_i = dot(q, k_i) * scale, m the largest, p_i = exp(score_i - m), l the sum of the p, o the unnormalised
// weighted V sum - every step f64 in ref.py's order, o's columns in row order.  scratch is hi - lo doubles;
// part is 2 + dim doubles (m, l, o[dim]).  An empty range (hi <= lo) writes m = -inf, l = 0, o = 0.
NEMOCHONK_HD inline void head_partial(const float* q, const float* k, long long kstride, const float* v,
                                      long long vstride, int lo, int hi, int dim, float scale, double* scratch,
                                      double* part) {
    part[1] = 0.0;
    for (int d = 0; d < dim; ++d) part[2 + d] = 0.0;
    if (hi <= lo) {
        part[0] = -HUGE_VAL;
        return;
    }
    const double s64 = (double) scale;
    double m = -HUGE_VAL;
    for (int i = lo; i < hi; ++i) {
        double dot = 0.0;
        const float* kr = k + (size_t) i * (size_t) kstride;
        for (int e = 0; e < dim; ++e) dot += (double) q[e] * (double) kr[e];
        const double s = dot * s64;
        scratch[i - lo] = s;
        if (s > m) m = s;
    }
    part[0] = m;
    double l = 0.0;
    for (int i = lo; i < hi; ++i) {
        const double p = std::exp(scratch[i - lo] - m);
        scratch[i - lo] = p;
        l += p;
    }
    part[1] = l;
    for (int d = 0; d < dim; ++d) {
        double o = 0.0;
        const float* vr = v + d;
        for (int i = lo; i < hi; ++i) o += scratch[i - lo] * (double) vr[(size_t) i * (size_t) vstride];
        part[2 + d] = o;
    }
}

// ---- the merge: `splits` contiguous partials (each 2 + dim doubles) into out (dim floats), the log-sum-exp
// combine in split order, f64.  At least one partial must be non-empty (the caller's np >= 1).
NEMOCHONK_HD inline void head_merge(int splits, int dim, const double* parts, float* out) {
    const size_t w = (size_t) (2 + dim);
    double m = -HUGE_VAL;
    for (int j = 0; j < splits; ++j) m = std::fmax(m, parts[(size_t) j * w]);
    double l = 0.0;
    for (int j = 0; j < splits; ++j) l += parts[(size_t) j * w + 1] * std::exp(parts[(size_t) j * w] - m);
    for (int d = 0; d < dim; ++d) {
        double o = 0.0;
        for (int j = 0; j < splits; ++j) o += parts[(size_t) j * w + 2 + d] * std::exp(parts[(size_t) j * w] - m);
        out[d] = (float) (o / l);
    }
}

// ---- split j of np rows: the contiguous range [lo, hi) - the same formula the device kernels use, so a split
// seam lands identically on the CPU and the card.
NEMOCHONK_HD inline void split_range(int np, int splits, int j, int* lo, int* hi) {
    *lo = (int) ((long long) np * j / splits);
    *hi = (int) ((long long) np * (j + 1) / splits);
}

// ---- the device entries' workspace (mqa_device.hpp's launchers read it): `tile` rows gathered
// (np_max * 2 * dim floats a row), then the (row, head, split) partials (2 + dim doubles), then the score
// scratch (ceil(np_max / splits) doubles a (row, head, split)).
struct Layout {
    size_t gathered = 0, partials = 0, scratch = 0, bytes = 0;
};
inline Layout ws_layout(int tile, int heads, int dim, int np_max, int splits) {
    Layout l;
    const int split_max = (np_max + splits - 1) / splits;
    l.gathered = (size_t) tile * (size_t) np_max * 2 * (size_t) dim * sizeof(float);
    l.partials = (size_t) tile * (size_t) heads * (size_t) splits * (size_t) (2 + dim) * sizeof(double);
    l.scratch = (size_t) tile * (size_t) heads * (size_t) splits * (size_t) split_max * sizeof(double);
    l.bytes = l.gathered + l.partials + l.scratch;
    return l;
}

// ---- the host entries (kernels/mqa.cpp).  q is (rows, heads * dim); the store is the int8 K/V of the layer's
// positions (code rows code_stride apart, scale rows scale_stride apart); picks[r] the row's picked positions
// (picks_stride apart, -1 past np[r]); np[r] their count (np <= 0 writes the row's out as zero).  out is
// (rows, heads * dim).  mqa_decode splits each row's picked rows into `splits` (>= 1); mqa_prefill runs the
// same core sequentially over row tiles of `tile` (>= 1) - the workspace-bound shape a long prefill walks.
void mqa_decode(const float* q, const std::int8_t* code, long long code_stride, const float* scale,
                long long scale_stride, const int* picks, long long picks_stride, const int* np, int rows,
                const Config& c, int splits, float* out);
void mqa_prefill(const float* q, const std::int8_t* code, long long code_stride, const float* scale,
                 long long scale_stride, const int* picks, long long picks_stride, const int* np, int rows,
                 const Config& c, int tile, float* out);

}  // namespace nemochonk::mqa
