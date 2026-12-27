// runtime/sample/include/saguaro/sample/logprobs.hpp - the model host's log-probabilities (host-logprobs-142;
// src/ds4/ds4_logprobs.hpp is the reference - QFN reports none, DS4 does, and its host reference is what this
// ports): for each token a request writes, the log-probability of that token and the n most likely tokens of
// the row it came from.  The distribution is the model's softmax over its logits after the request's penalties
// - the sampler's own candidate_score (the logit bias when there is one, then repeat / frequency / presence
// over the cell's penalty window), at temperature 1 and before top_k, top_p and min_p - OpenAI's convention:
// the same numbers whatever the request's temperature and cuts, the penalties included because they are part
// of the request's model of the next token.  A token the draw could never pick (its penalised logit -inf) has
// logprob -inf; NaN logits never count.  The sum is in double, as the reference's is.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "saguaro/sample/chain.hpp"

namespace saguaro::sample {

inline constexpr int kTopLogprobs = 20;   // OpenAI's top_logprobs at most (serve/server.py's TOP_LOGPROBS_MAX)

/// One written token's row: its own logprob and the row's top n (most likely first).  Plain data: the loop
/// fills it where the token is written and the wire carries it to the server (the blp frame).
struct LogprobRow {
    int32_t id = -1;     // the token written
    float lp = 0.0f;     // its logprob
    int32_t n = 0;       // alternatives below (n <= kTopLogprobs; fewer where the row has fewer finite logits)
    int32_t top[kTopLogprobs] = {};
    float top_lp[kTopLogprobs] = {};
};

/// The order of the top list: a before b (the higher logit, the lower id on a tie)
inline bool lp_before(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

/// The host reference (src/ds4/ds4_logprobs.hpp's logprob_row_host, over the sampler's own candidate_score):
/// `row` (V logits), `hist` (h ids - the cell's penalty window, as penalty_rows built it; null without
/// penalties; ids outside [0, V) count for nothing), the token written `id` and the top k (clamped to
/// 0 .. kTopLogprobs) -> `out`.  The chosen token's logprob and the list's are over one softmax: the
/// penalised logits at temperature 1, before top_k / top_p / min_p.
inline void logprob_row(const float* row, int V, const Params& p, const int32_t* hist, int h, int32_t id, int k,
                        LogprobRow& out) {
    const int* hrow = hist;
    const int hlen = h;
    const auto val = [&](int v) { return candidate_score(row, v, p, hrow, hlen); };
    float mx = -INFINITY;
    for (int v = 0; v < V; ++v) mx = std::max(mx, val(v));   // (std::max keeps mx over a NaN)
    double s = 0.0;
    for (int v = 0; v < V; ++v) {
        const float x = val(v);
        if (x > -INFINITY) s += std::exp((double) x - (double) mx);
    }
    const double lse = mx > -INFINITY ? (double) mx + std::log(s) : (double) -INFINITY;
    out = LogprobRow();
    out.id = id;
    out.lp = id >= 0 && id < V ? (float) ((double) val(id) - lse) : NAN;
    k = std::max(0, std::min(k, kTopLogprobs));
    std::vector<int> ord;
    for (int v = 0; v < V; ++v)
        if (val(v) > -INFINITY) ord.push_back(v);
    const size_t kk = std::min(ord.size(), (size_t) k);
    std::partial_sort(ord.begin(), ord.begin() + (long) kk, ord.end(),
                      [&](int a, int b) { return lp_before(val(a), a, val(b), b); });
    for (size_t j = 0; j < kk; ++j) {
        out.top[j] = ord[j];
        out.top_lp[j] = (float) ((double) val(ord[j]) - lse);
    }
    out.n = (int32_t) kk;
}

/// The blp frame's `lp`: the LP line's fields after the tag - `<id> <logprob> <id>:<logprob> ...` - as the
/// QFN engines write their LP line (serve/server.py's parse_lp reads these fields; -inf and nan as printf
/// spells them, %.7g as src/ds4/ds4_logprobs.hpp's lp_line does).
inline std::string lp_fields(const LogprobRow& r) {
    char b[48];
    std::snprintf(b, sizeof b, "%d %.7g", (int) r.id, (double) r.lp);
    std::string s = b;
    for (int j = 0; j < r.n && j < kTopLogprobs; ++j) {
        std::snprintf(b, sizeof b, " %d:%.7g", (int) r.top[j], (double) r.top_lp[j]);
        s += b;
    }
    return s;
}

}  // namespace saguaro::sample