// src/ds4/ds4_prefetch_recent.hpp - SAGUARO_DS4_PREFETCH_RECENT (the recent-pick signal of REPORT-ds4-qfn-ideas.md's
// brief 1, QFN's qfn_prefetch ported): the decode prefetch's second guess signal.  DS4 guesses the next layers'
// experts from their router gate (DS4_AHEAD's lookahead, DS4_PREFETCH's ring); QFN's own comment rates that guess
// weak - "DS4's guesses are wrong by a whole window too" (qfn_prefetch.cpp:40) - and adds a stronger, complementary
// one: the conversation's own recent picks, newest first ("a pick one token old is this conversation's expert",
// qfn_prefetch.cpp:39-41), then the profile's heat for what has not been routed lately (list_locked).
//  - each layer keeps its most recent `keep` picks (the ring below): an expert distinct - a re-pick moves it to the
//    front - each stamped with the window that picked it (the request's seq + 1; 0: never, as qfn_prefetch.cpp's)
//  - record() stamps a request's picks as they go by; prefetch_candidates() lists a layer's guess candidates: the
//    recents first (newest first, at most `keep`), then the caller's heat (the profile's hottest, deduped), at most
//    2 * keep of them - qfn_prefetch.cpp's list_locked's shape, its recents / heat caps kept
//  - the model feeds the list to the prefetches ahead of the gate's guesses (ds4_model.cu's ahead_ask / xp_ask):
//    the same experts are fetched / staged, only in a better order - a placement-class change (the DS4 placement
//    effect), never a routing one
// Host code only (no GPU runtime): tests/ds4_store_test.cpp runs the ring and the candidate order over it.  The
// service thread is the only reader and writer (record at each request's picks, list at the next layers' guesses),
// so there is no mutex here - QFN's is for its multi-threaded dispatch (qfn_prefetch.hpp:25-26).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

/// The conversation's recent picks, per layer (qfn_prefetch.cpp's record / list_locked, ported): each layer's
/// ring holds its most recent `keep` picks, newest first, each stamped with the window that picked it.
struct RecentPicks {
    struct Pick {
        int e = -1;
        uint64_t win = 0;   // the window's id + 1 (the request's seq + 1) that picked it (0: never)
    };
    /// [layer]: the layer's routed experts (bounds the picks record keeps); keep <= 0: off (nothing recorded)
    void init(const std::vector<int>& n_exp, int keep_) {
        n_keep = keep_ > 0 ? keep_ : 0;
        nexp = n_exp;
        rings.assign(n_exp.size(), {});
    }
    int keep() const { return n_keep; }
    /// The window just routed these ids at `layer` (n entries, out-of-range ones ignored): stamp them as this
    /// conversation's latest picks of the layer at window `win` (the request's seq).  A re-pick moves the expert
    /// to the front with the new stamp; the ring keeps the most recent `keep` of them.
    void record(size_t layer, const int* ids, int n, uint64_t win) {
        if (n_keep <= 0 || layer >= rings.size() || ids == nullptr || n <= 0) return;
        std::vector<Pick>& r = rings[layer];
        const uint64_t stamp = win + 1;   // (0 means "never picked", as qfn_prefetch.cpp:29's)
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= nexp[layer]) continue;
            size_t k = 0;
            while (k < r.size() && r[k].e != e) ++k;
            if (k < r.size()) r.erase(r.begin() + (ptrdiff_t) k);   // (a re-pick: it moves to the front)
            r.insert(r.begin(), Pick{e, stamp});
            if ((int) r.size() > n_keep) r.pop_back();
            ++picks;
        }
    }
    /// The layer's recent picks, newest first (at most `keep`), appended to `out`
    void list(size_t layer, std::vector<int>& out) const {
        if (n_keep <= 0 || layer >= rings.size()) return;
        const std::vector<Pick>& r = rings[layer];
        for (const Pick& p : r) out.push_back(p.e);
    }
    /// (layer, expert)'s stamp in the ring (win + 1), 0: not in it
    uint64_t last(size_t layer, int e) const {
        if (layer >= rings.size()) return 0;
        for (const Pick& p : rings[layer])
            if (p.e == e) return p.win;
        return 0;
    }
    uint64_t picks = 0;   // (recorded, the service thread's counter)

private:
    int n_keep = 0;
    std::vector<std::vector<Pick>> rings;
    std::vector<int> nexp;
};

/// The layer's guess candidates in the order they should spend a prefetch or a ring copy (qfn_prefetch.cpp's
/// list_locked): the recent picks first, newest first (at most the ring's `keep`), then `heat` - the layer's
/// hottest experts, hottest first (the caller's; DS4's is the profile's) - deduped, at most 2 * keep of them (a
/// chatty layer's recents cannot crowd the heat out of the hands, nor the heat the recents).  Appended to `out`
/// cleared; empty with the switch off or no candidates.
inline void prefetch_candidates(const RecentPicks& rp, size_t layer, const std::vector<int>& heat,
                                std::vector<int>& out) {
    out.clear();
    const int keep = rp.keep();
    if (keep <= 0) return;
    rp.list(layer, out);   // (the recents, newest first; the ring's own cap is keep)
    if ((int) out.size() > keep) out.resize((size_t) keep);
    for (int e : heat) {
        if ((int) out.size() >= 2 * keep) break;
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    }
}

}  // namespace maya::ds4