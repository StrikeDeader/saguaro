// runtime/exec/include/saguaro/exec/rules.hpp - today's measured placement rules, AS DATA (PLAN-p9-exec-
// choose: "Encode today's measured rules as data, not code").  Every row is one measured topology shape and
// the plan shape it dictates; choose() walks the table in order and takes the first row that matches
// TopoSummary (facts.hpp).  A new measured rule is a new row, not a new branch - the tuning-table pattern
// (CFG-5's compiled tables, arch_defaults' rows) applied to placement.  The rows and where each measurement
// lives:
//
//   one-card        mortar's single card: one stage, no Comm (ARCH 6: "Metal: single device, no Comm").
//   nvlink-flat     an NVLink box (the fake 4xV100): every pair NVLink, so the collectives span every card
//                   over NVLink - "an NVLink V100 box is a different LinkMatrix" (ARCH 6), the design is the
//                   same (PLAT-3).
//   socket-pairs    2+2 cards across sockets, P2P only within a pair (mangonel's 4xT4): TP and EP stay within
//                   a socket pair so the all-reduce stays on the local bridge (two-plus-two-concurrency,
//                   ARCH 6); stages go across sockets; DS4's EP pairs default "0:1,2:3" (ds4_model.cu's
//                   SAGUARO_DS4_EP_PAIRS).  Generalised N-way: every socket holds the same count of the SAME
//                   card, so the fake 8-card box (4 sockets x 2) takes the same row with 4 stages - a mixed
//                   box layer-splits instead (the plan's rule; the mixed-split row below).
//   peer-tier       the P40 + 1080 case (Paul): a mixed box without P2P whose small card holds under half
//                   the big card's VRAM - the 8 GB card is a peer expert tier (SAGUARO_PEER_HOT's measured
//                   0.45 hot-pair share, generate.cpp:5927), not a layer stage; its rows travel the host
//                   bounce (peer_experts.cpp: no P2P -> the host route).
//   no-p2p-split    a no-P2P box: layer split is the default (the plan's rule; QFN's --layer-split with the
//                   handoff over the host route - peer_experts.cpp's host path, SAGUARO_PEER_NO_P2P).
//   mixed-split     a mixed box: layer split too (gpu_roles.py: the best card is Main and runs the LAST
//                   stage, the others Helper; "two or more [GPUs] is a layer split" - docs/SETTINGS.md's
//                   "gpu" row).
//
// No row matched -> choose() answers the conservative default: the layer split across every card, each
// handoff on the best link the facts show (PLAT-5: refuse only what physically cannot run - the chooser
// never refuses; the engine's own split search - QFN's priced placements, generate.cpp:6449+ - refines the
// boundaries later, P9 item 3).
#pragma once

#include <climits>
#include <vector>

#include "saguaro/exec/facts.hpp"

namespace saguaro::exec {

/// The plan shape a rule dictates.
enum class Mode {
    Single,       // one card: one stage, tp = ep = 1, no Comm
    FlatAll,      // one stage over every card: TP/EP spans the box over NVLink
    SocketPairs,  // one stage per socket group: TP/EP within the group over P2P, stages across sockets
    LayerSplit,   // one card per stage: no collectives, handoffs carry the activations
    PeerTier,     // the layers on the big card(s); the small card a peer expert tier over the host bounce
};

/// One measured rule: a topology shape (the window and the comparisons below, matched against TopoSummary)
/// and the plan it dictates.  The -1 fields are "any"; the rest are exact.
struct Rule {
    const char* id;
    const char* source;      // where the measurement lives (the report quotes these)
    int min_devs;
    int max_devs;            // kAnyInt: no upper bound
    int sockets;             // the exact socket count, or kAnyInt
    int homo;                // kAnyInt / 0 = must be mixed / 1 = must be homogeneous
    int p2p;                 // kAnyInt / 0 = no P2P anywhere / 1 = some P2P
    int nvlink;              // kAnyInt / 0 = no NVLink / 1 = every pair NVLink
    int p2p_local;           // kAnyInt / 0 = P2P must cross sockets / 1 = P2P must stay within sockets
    int even_groups;         // kAnyInt / 0 = the sockets must hold uneven card counts / 1 = even, >= 2 each
    int small_card;               // kAnyInt / 0 = the smallest card is NOT under the ratio / 1 = it IS (a peer tier)
    Mode mode;
};

inline constexpr int kAnyInt = -1;

/// The table, in match order (first match wins).  Data: adding a measured box is adding a row here.
inline const std::vector<Rule>& measured_rules() {
    static const std::vector<Rule> kRules = {
        {"one-card", "ARCH 6 (single device, no Comm); mortar's one card",
         1, 1, kAnyInt, kAnyInt, kAnyInt, kAnyInt, kAnyInt, kAnyInt, kAnyInt, Mode::Single},
        {"nvlink-flat", "ARCH 6: an NVLink V100 box is a different LinkMatrix",
         2, INT_MAX, kAnyInt, kAnyInt, kAnyInt, 1, kAnyInt, kAnyInt, kAnyInt, Mode::FlatAll},
        {"socket-pairs", "ARCH 6 two-plus-two; DS4_EP_PAIRS default 0:1,2:3; mangonel 2+2 (R26)",
         2, INT_MAX, kAnyInt, 1, 1, kAnyInt, 1, 1, kAnyInt, Mode::SocketPairs},
        {"peer-tier", "Paul P40 + GTX 1080: SAGUARO_PEER_HOT 0.45 (generate.cpp:5927); no P2P -> host route",
         2, INT_MAX, kAnyInt, 0, 0, kAnyInt, kAnyInt, kAnyInt, 1, Mode::PeerTier},
        {"no-p2p-split", "the plan's rule: layer split is the default for a no-P2P box; peer_experts.cpp's host route",
         2, INT_MAX, kAnyInt, kAnyInt, 0, kAnyInt, kAnyInt, kAnyInt, kAnyInt, Mode::LayerSplit},
        {"mixed-split", "gpu_roles.py: Main runs the last stage, the others Helper; SETTINGS.md's \"gpu\" row",
         2, INT_MAX, kAnyInt, 0, kAnyInt, kAnyInt, kAnyInt, kAnyInt, kAnyInt, Mode::LayerSplit},
    };
    return kRules;
}

/// The id the conservative default answers under when no row matched.
inline constexpr const char* kFallbackRuleId = "layer-split-default";

/// Does the row match the summary?  Pure comparison over the derived facts - no bandwidth, no model.
inline bool matches(const Rule& r, const TopoSummary& s) {
    if (s.n < r.min_devs || (r.max_devs != INT_MAX && s.n > r.max_devs)) return false;
    if (r.sockets != kAnyInt && s.n_sockets != r.sockets) return false;
    if (r.homo != kAnyInt && (r.homo != 0) != s.homogeneous) return false;
    if (r.p2p != kAnyInt && (r.p2p != 0) != s.any_p2p) return false;
    if (r.nvlink != kAnyInt && (r.nvlink != 0) != s.nvlink_all) return false;
    if (r.p2p_local != kAnyInt && (r.p2p_local != 0) != s.p2p_local) return false;
    if (r.even_groups != kAnyInt) {
        const bool even = s.socket_group >= 2;
        if ((r.even_groups != 0) != even) return false;
    }
    if (r.small_card != kAnyInt && (r.small_card != 0) != s.small_card) return false;
    return true;
}

/// The row that fires (the first match in the table), or nullptr when none does - choose() then answers
/// kFallbackRuleId's conservative layer split.
inline const Rule* first_matching_rule(const TopoSummary& s) {
    for (const Rule& r : measured_rules())
        if (matches(r, s)) return &r;
    return nullptr;
}

}  // namespace saguaro::exec