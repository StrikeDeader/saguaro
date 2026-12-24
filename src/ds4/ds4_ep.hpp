// src/ds4/ds4_ep.hpp - DS4_EP's arithmetic (SAGUARO_DS4_EP, X10): the pairs' parsing, the share's limit, the pool's
// greedy pick and the rule the engines that move experts follow beside it - pure functions, CPU only, shared by
// ds4_model.cu and tests/ds4_ep_test.cpp (ds4_borrow.hpp's shape)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

// SAGUARO_DS4_EP_SHARE: a number, 0.05 .. 0.95
inline bool ep_share_ok(const char* sv) {
    char* e = nullptr;
    const double s = std::strtod(sv, &e);
    return e != sv && *e == 0 && s >= 0.05 && s <= 0.95;
}
inline double ep_share(const char* sv) { return std::strtod(sv, nullptr); }

// SAGUARO_DS4_EP_PAIRS "a:b[,c:d]" (CUDA ids, both of a pair layer devices): the pairs as devs indices through
// di_of (-1: no such device).  false + why: a malformed pair, a device not in the engine, a pair of one device
// twice, or a device in two pairs
inline bool ep_parse_pairs(const std::string& ps, const std::function<int(int)>& di_of,
                           std::vector<std::pair<int, int>>& out, std::string& err) {
    out.clear();
    for (size_t p = 0; p < ps.size();) {
        const size_t c = ps.find(':', p), n = ps.find(',', p);
        if (c == std::string::npos || (n != std::string::npos && c > n)) {
            err = "a:b[,c:d] (CUDA ids)";
            return false;
        }
        const int a = di_of(std::atoi(ps.c_str() + p)), b = di_of(std::atoi(ps.c_str() + c + 1));
        if (a < 0 || b < 0 || a == b) {
            err = "each pair two different layer devices, each in one pair";
            return false;
        }
        for (const auto& q : out)
            if (q.first == a || q.first == b || q.second == a || q.second == b) {
                err = "each pair two different layer devices, each in one pair";
                return false;
            }
        out.push_back({a, b});
        p = n == std::string::npos ? ps.size() : n + 1;
    }
    if (out.empty()) {
        err = "a:b[,c:d] (CUDA ids)";
        return false;
    }
    return true;
}

// one pool candidate: a CPU-lane expert of the owner's layers - its layer index in L, its expert, the share of a
// token's picks the profile gives it, and the bytes it takes in the pool
struct EpCand {
    int layer = 0, e = 0;
    double share = 0.0;
    size_t bytes = 0;
};

// the pool's greedy pick: the most-routed first (ties: the candidate order, stable), every one that fits in what
// is left takes its room; one too big for the pool does not stop the scan (a smaller, still-hot one may fit)
inline std::vector<EpCand> ep_select_pool(std::vector<EpCand> c, size_t cap) {
    std::stable_sort(c.begin(), c.end(), [](const EpCand& a, const EpCand& b) { return a.share > b.share; });
    std::vector<EpCand> got;
    size_t used = 0;
    for (const EpCand& x : c)
        if (used + x.bytes <= cap) {
            got.push_back(x);
            used += x.bytes;
        }
    return got;
}

// the rule the engines that give an expert a place on the OWNER share beside EP: an expert the partner holds has no
// room there - the swaps (cache_queue's VRAM arm), the prefetch ring's mapping and the stream lane's pulls take
// this for a candidate: false for one the partner already computes (its partial is added after the owner's own sum
// exactly once).  The RAM tier is not covered: a held expert's RAM copy only feeds the prompt path and the CPU
// lane's fallbacks, where it is an ordinary CPU-lane expert
inline bool ep_swappable(bool ep_owned) { return !ep_owned; }

}  // namespace maya::ds4
