// models/nemochonk/model/nc_ep.hpp - DS4_EP's arithmetic for the family's expert parallel (PLAN-nc-speed-ep's
// "the latent MoE FFNs: EXPERT PARALLEL within each pair ... DS4's SAGUARO_DS4_EP (cards paired 0<->1/2<->3,
// decode 12 -> 23 tok/s solo) is the measured reference design: read and port its scheme").  A port of
// src/ds4/ds4_ep.hpp's pure functions (the file's own note: "pure functions, CPU only, shared by
// ds4_model.cu and tests/ds4_ep_test.cpp"), cited line by line; the pairing DS4 parses from
// SAGUARO_DS4_EP_PAIRS (ds4_ep.hpp:31-56's "a:b[,c:d]") the family already has placement-driven -
// pair_partner()'s consecutive stages over a peer copy (nc_place.hpp), the same 0<->1 / 2<->3 on mangonel's
// 2+2 - so the parse is not ported (the placement's facts are the better source).
//
// What DS4's measured design adds over an even split, and what lands here:
//   - the share's limit (ds4_ep.hpp:19-25): the partner's pool for the owner's experts takes a share of
//     the expert room - SAGUARO_DS4_EP_SHARE, 0.05 .. 0.95, default 0.5 (ds4_model.cu:18530-18543:
//     "each card's pool for its partner's experts (share %.2f of its expert room)") - the family's
//     NEMOCHONK_EP_SHARE;
//   - the pool's greedy pick (ds4_ep.hpp:59-77): the most-routed first (ties: the candidate order,
//     stable), every one that fits in what is left takes its room; one too big for the pool does not stop
//     the scan (a smaller, still-hot one may fit);
//   - the rule the engines that move experts follow beside it (ds4_ep.hpp:79-84): an expert the partner
//     holds has no room on the owner - no swap, no prefetch map, no lane pull - "false for one the
//     partner already computes (its partial is added after the owner's own sum exactly once)".  The
//     family's far_ table + ops::ep_merge already land that rule (the merge copies the far row only where
//     the owner's table has no expert AND the far table has it, 845044096's note); ep_swappable names it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk::model {

// NEMOCHONK_EP_SHARE: a number, 0.05 .. 0.95 (ds4_ep.hpp:19-25's ep_share_ok, the bound for the byte)
inline bool ep_share_ok(const char* sv) {
    char* e = nullptr;
    const double s = std::strtod(sv, &e);
    return e != sv && *e == 0 && s >= 0.05 && s <= 0.95;
}
inline double ep_share(const char* sv) { return std::strtod(sv, nullptr); }

// one pool candidate: an expert of the owner's layer - its layer index in L, its expert, the share of a
// token's picks the profile gives it, and the bytes it takes in the pool (ds4_ep.hpp:59-65's EpCand)
struct EpCand {
    int layer = 0, e = 0;
    double share = 0.0;
    size_t bytes = 0;
};

// the pool's greedy pick: the most-routed first (ties: the candidate order, stable), every one that fits
// in what is left takes its room; one too big for the pool does not stop the scan (a smaller, still-hot
// one may fit) - ds4_ep.hpp:66-77's ep_select_pool, body for body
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

// the rule the engines that give an expert a place on the OWNER share beside EP: an expert the partner
// holds has no room there - the swaps (cache_queue's VRAM arm), the prefetch ring's mapping and the
// stream lane's pulls take this for a candidate: false for one the partner already computes (its partial
// is added after the owner's own sum exactly once).  The RAM tier is not covered: a held expert's RAM
// copy only feeds the prompt path and the CPU lane's fallbacks, where it is an ordinary CPU-lane expert
// (ds4_ep.hpp:79-84's ep_swappable, body for body)
inline bool ep_swappable(bool ep_owned) { return !ep_owned; }

}  // namespace nemochonk::model