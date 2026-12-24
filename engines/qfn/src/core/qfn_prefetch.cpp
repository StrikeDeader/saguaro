// X2: the guess behind SAGUARO_QFN_PREFETCH (see include/saguaro_qfn/core/qfn_prefetch.hpp).  Host-side bookkeeping
// only - the ring and its copies are ForesightSwap's, and no CUDA call is made from here.
#include "saguaro_qfn/core/qfn_prefetch.hpp"

#include <algorithm>
#include <cstdio>

namespace strata::core {

QfnPrefetch::QfnPrefetch(int64_t layers, int64_t experts)
    : n_layers(layers), n_expert(experts), pick_at((size_t) (layers * experts), 0), heat((size_t) layers) {}

void QfnPrefetch::set_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked) {
    std::lock_guard<std::mutex> lk(mu_);
    // `ranked` is hottest first (read_expert_profile's order); keep the first `rank` pairs of each layer.  A pair
    // of a layer outside the model, or of a repeated layer past its cap, is simply not kept.
    for (size_t r = 0; r < heat.size(); ++r) heat[r].clear();
    for (const auto& p : ranked) {
        if (p.first < 0 || p.first >= n_layers || p.second < 0 || p.second >= n_expert) continue;
        std::vector<int32_t>& h = heat[(size_t) p.first];
        if ((int) h.size() >= rank) continue;
        h.push_back(p.second);
    }
}

void QfnPrefetch::record(int64_t layer, const int32_t* ids, int64_t n, uint64_t win) {
    if (layer < 0 || layer >= n_layers || ids == nullptr || n <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t stamp = win + 1;   // 0 means "this pair was never routed"
    const size_t base = (size_t) layer * (size_t) n_expert;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) continue;
        uint64_t& at = pick_at[base + (size_t) e];
        if (stamp > at) at = stamp;   // a pipelined second window may stamp ahead; the newest wins
    }
}

/// One layer's candidates, in the order they should spend a copy: the conversation's own recent picks, newest
/// first (the strongest signal: DS4's guesses are wrong by a whole window too, and so is any heat ranking, but a
/// pick one token old is this conversation's expert), then the profile's heat for what has not been routed
/// lately.  Each list is capped at `rank`; a recent that is also hot is not handed twice.  X2b's lane plan
/// (`lane_plan`, set once before the decode): the recorded picks ARE the CPU lane's work (the dispatch stamps
/// only those) and the heat step is dropped - a corpus ranking spends copies on experts nobody will compute.
void QfnPrefetch::list_locked(int64_t layer, uint64_t win, std::vector<int32_t>& out) {
    rec_.clear();
    const size_t base = (size_t) layer * (size_t) n_expert;
    for (int32_t e = 0; e < n_expert; ++e) {
        const uint64_t at = pick_at[base + (size_t) e];
        // a pipelined second window can stamp ahead of this one's clock: a stamp from the future is recent too
        if (at == 0 || (at <= win + 1 && win + 1 - at > (uint64_t) recent_win)) continue;
        rec_.push_back({at, e});
    }
    std::sort(rec_.begin(), rec_.end(), [](const std::pair<uint64_t, int32_t>& a, const std::pair<uint64_t, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;   // newest pick first
        return a.second < b.second;                          // then by index: deterministic
    });
    // each list capped at `rank`: a chatty layer's recents cannot push the heat (or the next layer) out of the hands
    for (const auto& r : rec_) {
        if ((int) out.size() >= rank) break;
        out.push_back(r.second);
    }
    if (lane_plan) return;   // X2b: the lane's own plan alone - recents of what its CPU lane computes
    for (const int32_t e : heat[(size_t) layer]) {
        if ((int) out.size() >= 2 * rank) break;
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    }
}

std::string QfnPrefetch::report() const {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[384];
    std::snprintf(buf, sizeof buf, "qfn prefetch: %llu guesses handed, %llu copies queued, over %llu layer steps",
                  (unsigned long long) guesses, (unsigned long long) issued, (unsigned long long) layer_steps);
    std::string r = buf;
    if (gated > 0) {
        char extra[128];
        std::snprintf(extra, sizeof extra, " (%llu layer steps gated: more than one conversation was decoding)",
                      (unsigned long long) gated);
        r += extra;
    }
    return r;
}

void QfnPrefetch::log_line_locked(uint64_t win) {
    std::fprintf(stderr, "saguaro serve: qfn prefetch: window %llu: %llu guesses handed, %llu copies queued\n",
                 (unsigned long long) win, (unsigned long long) guesses, (unsigned long long) issued);
}

uint64_t QfnPrefetch::steps() const {
    std::lock_guard<std::mutex> lk(mu_);
    return layer_steps;
}

uint64_t QfnPrefetch::guess_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return guesses;
}

uint64_t QfnPrefetch::issued_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return issued;
}

uint64_t QfnPrefetch::gated_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return gated;
}

}  // namespace strata::core
