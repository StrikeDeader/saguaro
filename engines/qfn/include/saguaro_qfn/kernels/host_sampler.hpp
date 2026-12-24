// include/saguaro_qfn/kernels/host_sampler.hpp - the sampler chain on the host, with `sample_tokens`' exact semantics.
//
// Two parts, one file (header-only, no device code):
//   * the MIRROR - `host_philox_uniform`, `host_gumbel_exp`, `mirror_select`, `mirror_pick`: the CUDA kernels'
//     semantics in serial form (moved here from src/kernels/sampler_parity.cpp, which pins them to the kernels on a
//     GPU and keeps using them from here).  Slow on purpose: k scans of the vocabulary.  The two draws delegate to
//     the runtime's one transcription (saguaro::sample::rng, p8-one-sampler), pinned bit-for-bit against the
//     kernels' twins by runtime/sample/tests/record_logits_gen.cpp.
//   * the FAST row sampler - `RowSampler`: one scan of the row with a k-entry list, the penalised ids from a bitmap
//     over the history tail, then the mirror's own tail (`mirror_pick`).  The list it builds is the mirror's,
//     entry for entry (tests/core/host_sampler_test.cpp pins it on random rows with penalties, bias, NaN, +-inf and
//     ties), so its pick is the kernel's.
//
// The Metal engine samples here (src/core/verify.cpp under SAGUARO_GPU_METAL): its decode window computes the head's
// logits on the GPU and picks greedily there; a sampled, penalised or biased request picks again on the host from the
// same logits (unified memory: no copy).
//
// The chain (sampler.hpp, llama.cpp's order): logit_bias added, penalties over the row's history tail, top_k (ties to
// the LOWEST id; NaN and -inf never taken; a short list padded with id 0 at -inf), top_p over the list, min_p on its
// survivors, temperature, one Philox draw at (seed, counter + row) - or the Gumbel-max pick (p.gumbel).  A greedy
// request (sampler_greedy_request) takes the list's first entry: the argmax of the biased, penalised row, 0 if none.
#pragma once

#include "saguaro_qfn/kernels/sampler.hpp"

#include "saguaro/sample/rng.hpp"   // p8-one-sampler: host_philox_uniform / host_gumbel_exp delegate here

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::kernels::host_sampler {

// ---- the mirror ------------------------------------------------------------------------------------------------

// The Philox draw, host side - p8-one-sampler (PLAN-migration P8 item 1): DELEGATED to the runtime's one
// transcription (saguaro::sample::philox_uniform, runtime/sample/include/saguaro/sample/rng.hpp), so the shared
// sampler and the GPU parity test pin the DEVICE kernel against the library every engine will sample through,
// not against a second copy of it.
inline float host_philox_uniform(uint64_t seed, uint64_t counter) {
    return saguaro::sample::philox_uniform(seed, counter);
}

// The Gumbel-max noise, host side - a transcription of the kernel's `gumbel_exp` (SAGUARO_SPEC_GUMBEL): Exp(1) from
// a splitmix64 hash of (seed, counter, token id).  The pick is argmax_i p_i / E_i, an exact sample of p.
// Delegated to the runtime's transcription (saguaro::sample::gumbel_exp), as above.
inline double host_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    return saguaro::sample::gumbel_exp(seed, counter, token);
}

// The kernels' `apply_penalties` (llama_sampler_penalties_apply): the repeat penalty MULTIPLIES a non-positive logit
// and DIVIDES a positive one; the presence penalty is a boolean.  The calls below are written
// (apply_penalties)(...) - SamplerParams is saguaro::sample::Params since p8-one-sampler, so ADL would also find
// saguaro::sample::apply_penalties (runtime/sample chain.hpp) and the call is ambiguous; the parentheses keep this
// mirror's own function (the int-14f fix's spelling, sampler.cu's).
inline float apply_penalties(float x, int c, const SamplerParams& p) {
    if (c <= 0) return x;
    if (x <= 0.0f) x *= p.penalty_repeat; else x /= p.penalty_repeat;
    x -= (float) c * p.penalty_freq + (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return x;
}

// The sampled path's list length: 1..64 as given; 0 (off) and wider keep the widest list, 64.
inline int sampled_k(int top_k, int nv) { return std::min(nv, (top_k > 0 && top_k < 64) ? top_k : 64); }

struct SelList {
    std::vector<int> ids;
    std::vector<float> logit;
};

// The top_k list of `sampler_kernel` for one row: `window` is the counted history (the row's last penalty_last_n),
// `bias` the request's logit_bias (null: none), added before the penalties.  k argmax rounds, ties to the lowest id;
// a round that finds nothing (only -inf / NaN left) stores id 0 at -inf and marks id 0 taken, as the kernel does.
inline SelList mirror_select(const float* l, int nv, const std::vector<int>& window, const SamplerParams& p, int k,
                             const float* bias = nullptr) {
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) {
        int c = 0;
        for (int h : window) c += h == v;
        s[(size_t) v] = (apply_penalties)(bias ? l[v] + bias[v] : l[v], c, p);
    }
    SelList out;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = nv;
        float bv = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < nv; ++v)
            if (!taken[(size_t) v] && s[(size_t) v] > bv) { bv = s[(size_t) v]; best = v; }
        const int id = best < nv ? best : 0;
        taken[(size_t) id] = 1;
        out.ids.push_back(id);
        out.logit.push_back(bv);
    }
    return out;
}

// The tail of `sampler_kernel` over a list (its first `k` entries): top_p, min_p, temperature, the Philox draw (or
// the Gumbel-max pick) at (p.seed, p.counter + row).
inline int mirror_pick(const SelList& sel, int k, const SamplerParams& p, int row) {
    int n_keep = k;
    float mx = sel.logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel.logit[(size_t) i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel.logit[(size_t) i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel.logit[(size_t) i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel.logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel.logit[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = p.temperature > kSampleTempFloor ? 1.0f / p.temperature : 0.0f;   // #9485
    auto scaled = [&](int i) { return sel.logit[(size_t) i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    int pick = sel.ids[(size_t) (n_keep > 0 ? n_keep - 1 : 0)];
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = std::exp((double) scaled(i) - (double) smx) / sum /
                             host_gumbel_exp(p.seed, p.counter + (uint64_t) row, (uint32_t) sel.ids[(size_t) i]);
            if (r > best) { best = r; pick = sel.ids[(size_t) i]; }
        }
        return pick;
    }
    const float u = host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel.ids[(size_t) i]; break; }
    }
    return pick;
}

// SAGUARO_SPEC_GUMBEL=1: the target's pick is the Gumbel-max one (sampler.cu's gumbel_env, read the same way)
inline bool gumbel_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_SPEC_GUMBEL");
        return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;   // (env_flag)
    }();
    return on;
}

// ---- the fast row sampler ---------------------------------------------------------------------------------------

class RowSampler {
public:
    // The top_k list of one row, as mirror_select builds it: `win` the counted window (wn ids, any outside [0, nv)
    // ignored), `bias` null or nv floats.  One pass over the row: an id outside the window is compared with the
    // list's last entry and inserted only when it beats it; the window's ids (a bitmap marks them) are scored after,
    // each with its count.  The list order is (value descending, id ascending), the kernels' total order, so the
    // insertion order does not matter.
    void select(const float* l, int nv, const int32_t* win, int wn, const float* bias, const SamplerParams& p, int k,
                SelList& out) {
        n_ = 0;
        k_ = std::max(1, std::min(k, kMax));
        const bool pen = win != nullptr && wn > 0;
        if (pen) {
            if (bits_.size() < (size_t) (nv + 63) / 64) bits_.assign((size_t) (nv + 63) / 64, 0ull);
            hits_.clear();
            for (int i = 0; i < wn; ++i) {
                const int32_t v = win[i];
                if (v < 0 || v >= nv) continue;
                hits_.push_back(v);
                bits_[(size_t) v >> 6] |= 1ull << (v & 63);
            }
        }
        if (bias == nullptr) scan(l, nv, pen, [&](int v) { return l[v]; });
        else scan(l, nv, pen, [&](int v) { return l[v] + bias[v]; });
        if (pen) {
            std::sort(hits_.begin(), hits_.end());
            for (size_t i = 0; i < hits_.size();) {
                const int v = hits_[i];
                size_t j = i;
                while (j < hits_.size() && hits_[j] == v) ++j;
                bits_[(size_t) v >> 6] = 0ull;   // (cleared for the next row)
                insert((apply_penalties)(bias ? l[v] + bias[v] : l[v], (int) (j - i), p), v);
                i = j;
            }
        }
        out.ids.resize((size_t) k);
        out.logit.resize((size_t) k);
        for (int i = 0; i < k; ++i) {
            out.ids[(size_t) i] = i < n_ ? id_[i] : 0;
            out.logit[(size_t) i] = i < n_ ? val_[i] : -std::numeric_limits<float>::infinity();
        }
    }

    // One row's token, as `sample_tokens` picks it for row `row` of a launch: `hist` the row's history (hist_len
    // slots, most recent last; null: no penalties), `p.counter` the launch's first draw index.
    int pick(const float* l, int nv, const int32_t* hist, int hist_len, const float* bias, const SamplerParams& p_in,
             int row) {
        SamplerParams p = p_in;
        p.gumbel = p_in.gumbel || gumbel_env();
        int wn = 0;
        const int32_t* win = nullptr;
        if (hist != nullptr && hist_len > 0 && p.penalty_last_n > 0) {
            wn = std::min(p.penalty_last_n, hist_len);
            win = hist + (hist_len - wn);   // the window is the TAIL
        }
        if (sampler_greedy_request(p)) {
            select(l, nv, win, wn, bias, p, 1, sel_);
            return sel_.ids[0];
        }
        const int k = sampled_k(p.top_k, nv);
        select(l, nv, win, wn, bias, p, k, sel_);
        return mirror_pick(sel_, k, p, row);
    }

private:
    static constexpr int kMax = 64;
    // the kernels' order: a larger value first, on equality the lower id
    static bool better(float s, int v, float t, int w) { return s > t || (s == t && v < w); }
    void insert(float s, int v) {
        if (!(s > -std::numeric_limits<float>::infinity())) return;   // -inf and NaN are never taken
        if (n_ == k_) {
            if (!better(s, v, val_[k_ - 1], id_[k_ - 1])) return;
            --n_;
        }
        int i = n_;
        while (i > 0 && better(s, v, val_[i - 1], id_[i - 1])) {
            val_[i] = val_[i - 1];
            id_[i] = id_[i - 1];
            --i;
        }
        val_[i] = s;
        id_[i] = v;
        ++n_;
    }
    template <class F>
    void scan(const float* l, int nv, bool pen, F score) {
        (void) l;
        // ids ascend here, so a value equal to a full list's last entry loses (its id is higher): a strict `>`
        float floor = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < nv; ++v) {
            if (pen && ((bits_[(size_t) v >> 6] >> (v & 63)) & 1ull)) continue;
            const float s = score(v);
            if (!(s > floor)) continue;
            insert(s, v);
            if (n_ == k_) floor = val_[k_ - 1];
        }
    }
    std::vector<uint64_t> bits_;
    std::vector<int32_t> hits_;
    SelList sel_;
    float val_[kMax];
    int id_[kMax];
    int n_ = 0, k_ = 1;
};

// batch-logit-bias: does a batch slot's row need a pick past the window's own argmax?  The window's graph picks the
// UNBIASED, unpenalised argmax; a sampled request, a penalised row (both backends count the slot's penalties over
// set_slot_history's window) or a biased slot (its request's logit_bias moves the argmax: a biased greedy row takes
// the biased argmax) is drawn again.  A greedy slot with neither keeps the window's pick - the path it took before
// batch slots took a bias, byte for byte.  CUDA's sample_rows and Metal's metal_sample_rows both ask this
// (tests/core/slot_logit_bias_test.cpp pins its table).
inline bool slot_row_redraw(const SamplerParams& sp, bool penalised, bool biased) {
    return !sampler_greedy_request(sp) || penalised || biased;
}

}  // namespace strata::kernels::host_sampler
