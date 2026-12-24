// models/nemochonk/kernels/mqa.cpp - the NemoChonk MQA library's host side (PLAN-nemochonk N0.6): the decode
// (split-K + merge) and prefill (row tiles) entries over the inline core of kernels/mqa.hpp, so the CPU test and
// the device kernels (kernels/mqa.cu) run the same arithmetic.  Host code: it allocates (the gather and partial
// scratch) and is never compiled for the device.
#include "nemochonk/kernels/mqa.hpp"

#include <algorithm>
#include <vector>

namespace nemochonk::mqa {

namespace {

// one row's heads over its gathered picked rows: `splits` partials a head when splits > 0 is wanted, the merge
// always (splits == 1 gives the sequential path's own answer).  g is the row's gather scratch.
void row_heads(const float* qh, const float* g, int dim, int np, int heads, int splits, float scale,
               std::vector<double>& parts, std::vector<double>& sc, int split_max, float* out) {
    for (int h = 0; h < heads; ++h) {
        const float* q = qh + (size_t) h * dim;
        double* pp = parts.data() + (size_t) h * splits * (2 + dim);
        for (int s = 0; s < splits; ++s) {
            int lo = 0, hi = 0;
            split_range(np, splits, s, &lo, &hi);
            head_partial(q, g, 2 * dim, g + dim, 2 * dim, lo, hi, dim, scale,
                         sc.data() + ((size_t) h * splits + s) * (size_t) split_max, pp + (size_t) s * (2 + dim));
        }
        head_merge(splits, dim, pp, out + (size_t) h * dim);
    }
}

}  // namespace

void mqa_decode(const float* q, const std::int8_t* code, long long code_stride, const float* scale,
                long long scale_stride, const int* picks, long long picks_stride, const int* np, int rows,
                const Config& c, int splits, float* out) {
    if (rows <= 0) return;
    if (splits < 1) splits = 1;
    int np_max = 0;
    for (int r = 0; r < rows; ++r) np_max = std::max(np_max, np[r]);
    std::vector<float> g((size_t) np_max * 2 * c.dim);
    const int split_max = (np_max + splits - 1) / splits;
    std::vector<double> parts((size_t) c.heads * splits * (2 + c.dim), 0.0);
    std::vector<double> sc((size_t) c.heads * (size_t) splits * (size_t) split_max, 0.0);
    for (int r = 0; r < rows; ++r) {
        const int n = np[r];
        float* o = out + (size_t) r * c.heads * c.dim;
        if (n <= 0) {
            std::fill(o, o + (size_t) c.heads * c.dim, 0.0f);
            continue;
        }
        for (int i = 0; i < n; ++i) {
            const int pos = picks[(size_t) r * picks_stride + i];
            float* gi = g.data() + (size_t) i * 2 * c.dim;
            dequant_kv_token(code + (size_t) pos * (size_t) code_stride, scale + (size_t) pos * (size_t) scale_stride,
                             c.dim, gi, gi + c.dim);
        }
        row_heads(q + (size_t) r * c.heads * c.dim, g.data(), c.dim, n, c.heads, splits, c.scale, parts, sc,
                  split_max, o);
    }
}

void mqa_prefill(const float* q, const std::int8_t* code, long long code_stride, const float* scale,
                 long long scale_stride, const int* picks, long long picks_stride, const int* np, int rows,
                 const Config& c, int tile, float* out) {
    if (rows <= 0) return;
    if (tile < 1) tile = 1;
    for (int r0 = 0; r0 < rows; r0 += tile) {
        const int r1 = std::min(rows, r0 + tile);
        mqa_decode(q + (size_t) r0 * c.heads * c.dim, code, code_stride, scale, scale_stride,
                   picks + (size_t) r0 * picks_stride, picks_stride, np + r0, r1 - r0, c, 1,
                   out + (size_t) r0 * c.heads * c.dim);
    }
}

}  // namespace nemochonk::mqa
