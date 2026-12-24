// models/nemochonk/kernels/dsa.cpp - the NemoChonk DSA library's host side (PLAN-nemochonk N0.5): the score
// matrix over a chunk's rows with its causal end, each row's picks and near-tie margin, and the pick-seam rule
// the family's goldens are judged by.  The arithmetic itself is kernels/dsa.hpp's inline core, so the CPU test
// and the device kernel (kernels/dsa.cu) run the same functions.
//
// Host code: it allocates (the pick-flip scratch) and is never compiled for the device.
#include "nemochonk/kernels/dsa.hpp"

#include <algorithm>
#include <vector>

namespace nemochonk::dsa {

// ---- the score matrix.  Row t sees the n0 keys already in the cache plus its own t + 1 (the causal end);
// positions past it are -inf, which no pick can take while a finite one remains.
void index_scores_f32(const float* iq, const float* ik, const float* iw, int n0, int T, int n, int heads, int dim,
                      float* out) {
    for (int t = 0; t < T; ++t) {
        const int lim = n0 + t + 1;
        const float* q = iq + (size_t) t * heads * dim;
        const float* w = iw + (size_t) t * heads;
        float* row = out + (size_t) t * n;
        for (int s = 0; s < n; ++s) {
            if (s >= lim) {
                row[s] = -HUGE_VALF;
                continue;
            }
            row[s] = score_f32(q, ik + (size_t) s * dim, w, heads, dim);
        }
    }
}

void index_scores_i8(const float* iq, const std::int8_t* ik_code, const float* ik_scale, const float* iw, int n0,
                     int T, int n, int heads, int dim, float* out) {
    std::vector<std::int8_t> qcode((size_t) heads * dim);
    std::vector<float> qscale((size_t) heads * (dim / kActBlock));
    for (int t = 0; t < T; ++t) {
        const int lim = n0 + t + 1;
        const float* q = iq + (size_t) t * heads * dim;
        const float* w = iw + (size_t) t * heads;
        float* row = out + (size_t) t * n;
        quant_act_q8(q, heads * dim, qcode.data(), qscale.data());
        for (int s = 0; s < n; ++s) {
            if (s >= lim) {
                row[s] = -HUGE_VALF;
                continue;
            }
            row[s] = score_i8(qcode.data(), qscale.data(), ik_code + (size_t) s * dim, ik_scale[s], w, heads, dim);
        }
    }
}

// ---- the picks.  Row t takes n0 + t + 1 positions; the rest of its row stays -1 (a row with fewer than topk
// valid keys is dense and takes every one).  The score rows are score_stride apart.  scratch is one row's worth
// of floats.  Returns the largest count written.
int index_picks(const float* score, long long score_stride, int n0, int T, int topk, float* scratch, int* out,
                float* margin) {
    int wide = 0;
    for (int t = 0; t < T; ++t) {
        const int n = n0 + t + 1;
        int* row = out + (size_t) t * topk;
        for (int i = n; i < topk; ++i) row[i] = -1;
        const int w = select_picks(score + (size_t) t * (size_t) score_stride, n, topk, row, margin + t, scratch);
        wide = std::max(wide, w);
    }
    return wide;
}

// ---- the pick-seam rule (PLAN-nc-n0-5's NC BAR, goldens.py's pick_flips).  A row whose set of picked positions
// differs from the reference's is a flip; the flip is explained when every swapped position is closer in our
// scores than the two score sets' own disagreement on that row - 2 x max |ours - theirs| over the swapped
// entries.  Unexplained flips must be 0: they mean the pick's math moved, not its input.
// own / want are (rows, topk) rows of positions (-1 for none), valid[t] the row's valid count, and the score
// rows score_stride apart.
PickSeam pick_flips(const int* own, const int* want, int rows, int topk, const float* s_own, const float* s_want,
                    long long score_stride, const int* valid) {
    PickSeam r;
    std::vector<int> a, b, ro, lo;
    for (int t = 0; t < rows; ++t) {
        const int nv = valid[t];
        a.clear();
        b.clear();
        for (int i = 0; i < topk; ++i) {
            const int v = own[(size_t) t * topk + i];
            if (v >= 0 && v < nv) a.push_back(v);
        }
        for (int i = 0; i < topk; ++i) {
            const int v = want[(size_t) t * topk + i];
            if (v >= 0 && v < nv) b.push_back(v);
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a == b) continue;
        ++r.flips;
        ro.clear();
        lo.clear();
        for (int v : a)
            if (std::find(b.begin(), b.end(), v) == b.end()) ro.push_back(v);
        for (int v : b)
            if (std::find(a.begin(), a.end(), v) == a.end()) lo.push_back(v);
        double err = 0.0;
        const auto at = [&](const std::vector<int>& xs, const float* s) {
            double m = 0.0;
            for (int i : xs) m = std::fmax(m, std::fabs((double) s_own[(size_t) t * score_stride + i] -
                                                        (double) s[(size_t) t * score_stride + i]));
            return m;
        };
        err = 2.0 * std::fmax(at(ro, s_want), at(lo, s_want));
        double hi = HUGE_VAL, lw = -HUGE_VAL;
        for (int i : ro) hi = std::fmin(hi, (double) s_own[(size_t) t * score_stride + i]);
        for (int i : lo) lw = std::fmax(lw, (double) s_own[(size_t) t * score_stride + i]);
        if (!std::isfinite(err) || (hi - lw) > err) ++r.bad;
    }
    return r;
}

}  // namespace nemochonk::dsa