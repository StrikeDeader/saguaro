// src/ds4/ds4_win_shared.hpp - the verify window's shared-expert stream rule (maya-ds4's DS4_STREAM_SHARED /
// SAGUARO_DS4_STREAM_SHARED, off by default): of a DSpark verify window's CPU-lane routed experts, the ones N or more
// of its tokens route to stream to the GPU - their bytes cross the link once and the device computes them once for all
// their tokens - while single-use ones stay on the CPU lane, where nothing streams for one row.  The rule replaces the
// window split's cost model (ds4_model.cu's lane_take_win) until the cards measure it; the picks stay the same, only
// the lane each expert computes on moves, and a streamed expert sums as a VRAM one does.  Pure logic, no engine: the
// window's own tokens-per-expert histogram rides along (WinSharedHist), for the INFO line that proves the rule ran.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

// routed picks a token takes at most (kPicks in ds4_kernels.cuh), tokens a window takes at most (kWin)
constexpr int kWinSharedPicks = 8;
constexpr int kWinSharedMaxTok = 16;

// a window's CPU-lane picks ((expert, t * kWinSharedPicks + i) pairs, as serve_lane's picks hold them) as one entry
// per expert: (-tokens, expert), most-shared first, ties by expert id - the order the stream takes them in.  A token
// routing to an expert through two of its picks counts once: the rule counts tokens, not picks.
inline std::vector<std::pair<int, int>> win_shared_experts(const std::vector<std::pair<int, int>>& picks) {
    std::vector<std::pair<int, int>> sp = picks;
    std::sort(sp.begin(), sp.end());
    std::vector<std::pair<int, int>> ex;
    for (size_t a = 0; a < sp.size();) {
        size_t b = a;
        int tok = 0, last = -1;
        while (b < sp.size() && sp[b].first == sp[a].first) {
            const int t = sp[b].second / kWinSharedPicks;
            if (t != last) ++tok;   // (sorted by (expert, pick): the token numbers come ascending)
            last = t;
            ++b;
        }
        ex.push_back({-tok, sp[a].first});
        a = b;
    }
    std::sort(ex.begin(), ex.end());
    return ex;
}

// how many of the ordered entries the rule streams: the leading ones with `n_min` tokens or more - the list is
// most-shared first, so those are one prefix - at most `cap` of them (the device's slots).  The rest stay on the CPU
// lane; an expert that met the threshold past the cap is the counter's "capped".
inline int win_shared_count(const std::vector<std::pair<int, int>>& ex, int n_min, int cap) {
    int n = 0;
    while (n < cap && n < (int) ex.size() && -ex[(size_t) n].first >= n_min) ++n;
    return n;
}

// the rule's counter (ds4_model.cu's lane_take_win, which is its only caller, and one thread's): the windows it chose
// in, their experts by the tokens that shared them, and what the rule did - the tokens-per-expert histogram the
// FUTURE-IMPROVEMENTS item asked for, kept apart from the stream so the cards can read it off the INFO line
struct WinSharedHist {
    int64_t wins = 0;      // windows it chose in
    int64_t experts = 0;   // their CPU-lane experts (the candidates it saw)
    int64_t streamed = 0;  // streamed to the GPU: the ones with enough tokens, inside the slots
    int64_t capped = 0;    // met the threshold past the slots: the window had more shared experts than room
    int64_t hist[kWinSharedMaxTok + 1] = {};   // candidates by token count (the last bucket: kWinSharedMaxTok or more)

    // a window's ordered candidates (win_shared_experts', warm ones), its threshold and how many it streamed
    void add(const std::vector<std::pair<int, int>>& ex, int n_min, int ns) {
        ++wins;
        int met = 0;
        for (const auto& p : ex) {
            ++experts;
            const int t = -p.first;
            ++hist[t < kWinSharedMaxTok ? t : kWinSharedMaxTok];
            met += t >= n_min ? 1 : 0;
        }
        streamed += ns;
        capped += met > ns ? met - ns : 0;
    }

    // "windows=.. experts=.. streamed=.. capped=.. tokens 1:.. 2:.. ..." (zero buckets left out except 1 and 2)
    std::string text() const {
        char b[96];
        std::snprintf(b, sizeof b, "windows=%lld experts=%lld streamed=%lld capped=%lld tokens", (long long) wins,
                      (long long) experts, (long long) streamed, (long long) capped);
        std::string s(b);
        for (int t = 1; t <= kWinSharedMaxTok; ++t) {
            if (hist[t] == 0 && t > 2) continue;
            std::snprintf(b, sizeof b, " %d:%lld", t, (long long) hist[t]);
            s += b;
        }
        return s;
    }
};

}  // namespace maya::ds4
