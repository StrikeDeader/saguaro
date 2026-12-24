// runtime/sample/include/saguaro/sample/chain.hpp - the sampling chain, host reference (PLAN-migration P8
// item 1, A9 2.6; ref/ARCH-saguaro.md 3.1 and 8: "host reference for tests").
//
// EVERY LINE HERE IS A TRANSCRIPTION OF QFN'S REFERENCE MATH - the device kernels
// (engines/qfn/src/kernels/cuda/sampler.cu: `sampler_greedy_kernel`, `sampler_kernel`, `sampled_probs_warp`)
// and their pinned host twins (engines/qfn/src/kernels/sampler_parity.cpp: `mirror_select`, `mirror_pick`).
// QFN is the reference engine: greedy and seeded output must be bit-identical to before, and
// `runtime/sample/tests/record_logits_gen.cpp` records the reference math's picks over a fixture battery
// (recorded_logits.inc) so a difference of one bit fails the build's tests.
//
// The chain, llama.cpp's order (issue #53), ONE penalties stage, first:
//
//     logit_bias -> penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// The order is observable and the fixtures prove it: temperature is monotonic so it cannot change which
// tokens top_k keeps, but it changes top_p's CUT (at T < 1 the distribution sharpens and fewer tokens
// survive).  Do not "simplify" the arithmetic: the double casts, the fmax chain, the -inf-seeded scans and
// the sentinel round below are the kernel's, instruction for instruction.
//
// This is the HOST reference: it runs over host buffers (the CPU-lane head, the tests, the recorded logits).
// The device path is the engine's own kernel launch, registered through Sampler::Backend (sampler.hpp); the
// two answer with the same token or the parity test fails.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "saguaro/sample/mask.hpp"
#include "saguaro/sample/rng.hpp"
#include "saguaro/sample/types.hpp"

namespace saguaro::sample {

/// The widest top_k list, `sampler_kernel`'s KMAX / `kSelMax`: top_k 1..64 as given; 0 ("off") and anything
/// wider keep 64; never more than the vocabulary.
inline constexpr int kSelMax = 64;

inline int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// The kept list of one row: ids in selection order (descending by value, ties to the lower index - the order
// the top_p cut is defined over) and their penalised logits.  `n` is the number of entries filled.  The arrays
// default-initialize to zero: select_row fills every entry it counts, and the zeros keep -Wmaybe-uninitialized
// quiet at the call sites without changing a pick (only [0, n) is ever read).
struct SelList {
    int ids[kSelMax] = {};
    float logit[kSelMax] = {};
    int n = 0;
};

// Occurrences of `v` in the window.  The kernel's bitmap drops history ids outside the vocabulary before the
// count scan; a candidate id is always inside it, so an out-of-range history entry can never match here -
// the same counts, as the bitmap's own comment says.
inline int history_count(const int* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i)
        if (h[i] == v) ++c;
    return c;
}

// `count_in_history` and the penalty application, transcribed from llama_sampler_penalties_apply via the
// kernel's `apply_penalties`.  The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive
// ones - dividing unconditionally is the natural reading of the source paper and it INVERTS the penalty on
// half the vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.
inline float apply_penalties(float logit, int count, const Params& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

// The penalty window is the TAIL: the last `penalty_last_n` entries of the row's history, clamped to what is
// there (`sampler_kernel` / `sampler_greedy_kernel`'s hlen, negatives clamped to 0).  A null history yields a
// null row and length 0 - the penalties then never fire.
inline const int* penalty_window(const int* history, int history_len, int penalty_last_n, int* hlen_out) {
    *hlen_out = 0;
    if (history == nullptr) return nullptr;
    int hlen = penalty_last_n < history_len ? penalty_last_n : history_len;
    if (hlen < 0) hlen = 0;
    *hlen_out = hlen;
    return history + history_len - hlen;
}

// The penalised score of one candidate: the bias (when given) added to the RAW logit, then the penalties over
// the row's window.  `apply_penalties` with a zero count returns the logit unchanged.
inline float candidate_score(const float* l, int v, const Params& p, const int* hrow, int hlen) {
    const float x = p.logit_bias ? l[v] + p.logit_bias[v] : l[v];
    return apply_penalties(x, history_count(hrow, hlen, v), p);
}

// The top_k list of one row: k rounds of an argmax over the not-yet-taken.  The scan is the kernel's: value-
// seeded at -inf, strict `>` walking `v` ascending, so the LOWEST index wins a tie, NaN and -inf are never
// picked (`s > bv` fails from -inf and for NaN alike), and a round that finds nothing yields the sentinel -
// stored as id 0 with the -inf value, and id 0 counts as taken from then on, as `sampler_kernel` does.  The
// mask hook skips a disallowed candidate exactly like a taken one; `nullptr` skips nothing (QFN today), which
// keeps the reference engine bit-identical.
inline void select_row(const float* l, int nv, const Params& p, const int* history, int history_len,
                       const MaskHook* mask, SelList& out) {
    const int k = sampled_k(p.top_k, nv);
    int hlen = 0;
    const int* hrow = penalty_window(history, history_len, p.penalty_last_n, &hlen);
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) s[(size_t) v] = candidate_score(l, v, p, hrow, hlen);
    std::vector<char> taken((size_t) nv, 0);
    out.n = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -std::numeric_limits<float>::infinity();
        int best = nv;   // the "no candidate" index: it loses every comparison to a real one
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v] || !mask_allows(mask, v)) continue;
            if (s[(size_t) v] > bv) { bv = s[(size_t) v]; best = v; }
        }
        const int id = best < nv ? best : 0;
        taken[(size_t) id] = 1;
        out.ids[(size_t) out.n] = id;
        out.logit[(size_t) out.n] = bv;
        ++out.n;
    }
}

// top_p over the whole top_k list (the penalised logits, descending as the selection produced them), THEN
// min_p on its survivors - llama.cpp's order (issue #53), `sampler_kernel`'s tail and `mirror_pick`'s head.
// top_p's cut is the first prefix whose cumulative probability reaches `top_p`, summed in double over
// exp(logit - max); `min_keep` floors it.  min_p is the descending prefix whose logit is at least
// `logit[0] + log(min_p)` - `p >= min_p * p_max` without the overflow an exp of raw logits risks; the head
// itself always survives, so the count never reaches zero.  Returns the number of survivors.
inline int cut_keep(const SelList& sel, const Params& p) {
    const int k = sel.n;
    int n_keep = k;
    float mx = sel.logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel.logit[i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel.logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel.logit[i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel.logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel.logit[i] < thresh) { n_keep = i; break; }
    }
    return n_keep;
}

// The row's post-chain distribution - the sampler's own `ex`, `sampled_probs_warp`'s arithmetic without the
// pick: top_p's cut in double over the top_k list (its terms normalised first, as the warp does), min_p's
// threshold in logit space, the temperature rescale and the second ordered sum, renormalised.  `ex[0..n)`
// sums to 1 over the survivors; returns n_keep.  The verify path's p list is exactly this (spec_prob.hpp:
// "NOT the raw softmax: using it would accept tokens the chain never emits").
inline int row_probs(const SelList& sel, const Params& p, double* ex) {
    const int k = sel.n;
    const float inv_t = p.temperature > kSampleTempFloor ? 1.0f / p.temperature : 0.0f;   // #9485: the floor guards 1/t
    int n_keep = k;
    float mx = sel.logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel.logit[i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) ex[i] = std::exp((double) sel.logit[i] - (double) mx);
        for (int i = 0; i < k; ++i) sum += ex[i];
        for (int i = 0; i < k; ++i) ex[i] = ex[i] / sum;
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += ex[i];
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel.logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel.logit[i] < thresh) { n_keep = i; break; }
    }
    float smx = sel.logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, sel.logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) ex[i] = std::exp((double) (sel.logit[i] * inv_t) - (double) smx);
    for (int i = 0; i < n_keep; ++i) sum += ex[i];
    for (int i = 0; i < n_keep; ++i) ex[i] = ex[i] / sum;
    return n_keep;
}

// The tail over a list's first `n_keep` entries: the temperature (AFTER the truncation filters - the
// survivors are chosen on the penalised raw logits and only then scaled), one Philox draw at
// (seed, counter + row) and the inverse-CDF pick, or the Gumbel-max pick when `p.gumbel`.  The fallback pick
// when no term overtakes the draw is the LAST survivor, as the kernel's initialiser has it.
inline int tail_pick(const SelList& sel, int n_keep, const Params& p, uint64_t row) {
    const float inv_t = p.temperature > kSampleTempFloor ? 1.0f / p.temperature : 0.0f;   // #9485
    auto scaled = [&](int i) { return sel.logit[i] * inv_t; };   // one penalties stage, before (#53)
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    int pick = sel.ids[(size_t) (n_keep > 0 ? n_keep - 1 : 0)];
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = std::exp((double) scaled(i) - (double) smx) / sum /
                             gumbel_exp(p.seed, p.counter + row, (uint32_t) sel.ids[(size_t) i]);
            if (r > best) { best = r; pick = sel.ids[(size_t) i]; }
        }
        return pick;
    }
    const float u = philox_uniform(p.seed, p.counter + row);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel.ids[(size_t) i]; break; }
    }
    return pick;
}

// THE GREEDY ARGMAX over the penalised, biased logits - `sampler_greedy_kernel`'s scan and tie rule: strict
// `>` walking `v` ascending keeps the FIRST maximum, so the lowest index wins a tie (-0 and +0 compare equal
// and fall to the id); NaN never wins a `>`; a row of nothing but -inf / NaN answers 0, as the kernel's
// "tie between two -inf candidates" note has it.  The mask hook skips a disallowed candidate like the
// selection's does.
inline int greedy_row(const float* l, int nv, const Params& p, const int* history, int history_len,
                      const MaskHook* mask) {
    int hlen = 0;
    const int* hrow = penalty_window(history, history_len, p.penalty_last_n, &hlen);
    float bv = -std::numeric_limits<float>::infinity();   // -inf
    int best = nv;
    for (int v = 0; v < nv; ++v) {
        if (!mask_allows(mask, v)) continue;
        const float s = candidate_score(l, v, p, hrow, hlen);
        if (s > bv) { bv = s; best = v; }
    }
    return best < nv ? best : 0;
}

// One row's token: the greedy argmax for a greedy request (`p.greedy`, or a temperature that is not usefully
// positive - #9485), else the sampled chain.  `row` is the row's absolute draw index offset (the kernel's
// `p.counter + t`); `history` is this ROW's history (the caller strides it), unused slots -1.
inline int sample_row(const float* l, int nv, const Params& p, const int* history, int history_len, uint64_t row,
                      const MaskHook* mask = nullptr) {
    if (greedy_request(p)) return greedy_row(l, nv, p, history, history_len, mask);
    SelList sel;
    select_row(l, nv, p, history, history_len, mask, sel);
    const int n_keep = cut_keep(sel, p);
    return tail_pick(sel, n_keep, p, row);
}

// (n_tokens, n_vocab) logits -> one sampled token id per row in `out`, the host reference over `sample_row`.
// `history` is (n_tokens, history_len) - ONE ROW PER TOKEN ROW, at a stride of `history_len`: the most recent
// tokens that row's pick follows, unused slots -1; only the last `p.penalty_last_n` of each row are counted.
// Pass null and 0 when no penalties apply.  A verify window's rows need DIFFERENT histories: `penalty_rows`
// below builds them, so drafting cannot change which tokens are penalised.
inline void sample_rows(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const Params& p, int* out, const MaskHook* mask = nullptr) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    for (int t = 0; t < n_tokens; ++t) {
        out[t] = sample_row(logits + (size_t) t * (size_t) n_vocab, n_vocab, p,
                            history != nullptr ? history + (size_t) t * (size_t) history_len : nullptr,
                            history_len, (uint64_t) t, mask);
    }
}

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last
// `h` tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so
// drafting cannot change which tokens are penalised.  Row 0 alone is the single row the engine staged before
// 0.1.19.  (QFN's strata::kernels::penalty_rows, moved here unchanged.)
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>((int64_t) h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

}  // namespace saguaro::sample