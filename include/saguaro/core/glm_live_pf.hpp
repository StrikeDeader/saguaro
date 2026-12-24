// include/saguaro/core/glm_live_pf.hpp - the SAGUARO_GLM_IDLE_PREFETCH pass's decisions (X8, the GLM idle-link expert
// prefetch), as pure host code the CPU test pins.  The engine (src/core/glm_fast_path.cu) keeps every CUDA call, the
// tier states and the copies; what lives here is the two rules the card test's counters read: how much of the link one
// pass may take and which free slot takes which expert.
//
// The idea (same shape as X2's SAGUARO_QFN_PREFETCH and DS4_PREFETCH, for GLM's per-conversation shadow/alloc target):
// the target's experts that sit in the RAM tier move to the card while the link is idle, instead of waiting for the
// next token boundary's burst (CONV_PREFETCH runs at boundaries, beside a prompt read and at its start - between
// turns, where the link is idle for seconds, no boundary fires and nothing moves; and a card's boundaries are one per
// pipelined verify window).  So the card's SERVICE thread, when its route ring has been quiet (the card computes or
// nothing runs), hands copies itself - and because the card is NOT parked then, the rules are the conservative half
// of the boundary pass:
//   * a copy takes only a FREE slot: never a resident's slot (the header's own safety rule - at a boundary the device
//     is idle so any victim is safe; mid-token only a slot no table entry names is),
//   * no table edit: the expert goes live at the next boundary's landing pass, the unchanged step (5a) - a route that
//     fetches it before then still finds its RAM entry, and the landing's duplicate rule frees the later copy,
//   * the copies ride the link only while it serves nobody else: the pass runs when no route waited and no prompt is
//     read, from the card's one credit bucket shared with the boundary preload.
// A hand therefore changes WHEN bytes move, never which expert computes a token: exact with the switch off (nothing
// calls this), and bit-identical answers with it on (the tiers, the tables and the plans are untouched).
//
// Switches (read by the engine, said at start): SAGUARO_GLM_IDLE_PREFETCH=1 opts in (default off);
// _RATE (experts/s) and _BURST (experts) bound the link, _MAX the hands one pass (default 275 / 32 / 8,
// the rate and burst chaining to their CONV_PREFETCH settings),
// _LAYER caps one layer's share a pass (default 2, 0 = no cap), _LOG says a line every N copies (default 512).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::core {

// A candidate: an expert of the published target (level > 0) that lives in the RAM tier (slot rs holds it), is not
// resident in VRAM and has no copy of its own on its way.  The engine resolves all three before calling: this file
// knows no states, only the ordering.
struct LivePfCand {
    uint32_t lv;   // the target's level (1..65, 65 the floor; the higher the more wanted)
    int il;        // the layer
    int e;         // the expert within the layer
    int rs;        // the RAM-tier slot whose bytes go over the link
};

// A hand: layer il's free slot `slot` takes expert e from RAM slot rs.
struct LivePfHand {
    int il, e, slot, rs;
    uint32_t lv;
};

// the card's one link-credit bucket, experts: what a pass after waiting `dt` seconds (already clamped to the
// caller's dt_max by its caller) may spend - `prev` plus dt x `rate`, capped at `burst` (> 0: the cap; <= 0: none);
// `kick` is a floor for the pass that starts something new - the engine computes its prompt-read kick inline on the
// boundary arm and no caller passes this today, it is here for the arm that would spend the bucket on a start.
// rate <= 0: no credit grows (a dt of 0 keeps what there was: two calls at one instant spend the same bucket once).
inline double live_pf_credit(double prev, double dt, double rate, double burst, double kick = 0.0) {
    double c = prev;
    if (rate > 0.0 && dt > 0.0) c += dt * rate;
    if (burst > 0.0) c = std::min(c, burst);
    if (kick > 0.0) c = std::max(c, kick);
    return c;
}

// the pass's hands, best-level first: the candidates sorted by level down - ties by layer, then expert, so two passes
// over an unchanged state hand the same experts in the same order - each one into its layer's first still-free slot,
// at most `max_hands` hands in all and at most `max_a_layer` of one layer (<= 0: no per-layer cap).  A layer with no
// free slot in `free_slots` takes nothing; a slot is handed once.  `out` is replaced.
inline void live_pf_plan(std::vector<LivePfCand> cands, const std::vector<std::vector<int>>& free_slots,
                         int max_hands, int max_a_layer, std::vector<LivePfHand>& out) {
    out.clear();
    if (max_hands <= 0) return;
    std::stable_sort(cands.begin(), cands.end(), [](const LivePfCand& a, const LivePfCand& b) {
        if (a.lv != b.lv) return a.lv > b.lv;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    });
    std::vector<size_t> next(free_slots.size(), 0);   // (per layer: the first free slot not handed yet)
    std::vector<int> taken(free_slots.size(), 0);
    for (const LivePfCand& c : cands) {
        if ((int) out.size() >= max_hands) break;
        if (c.lv == 0 || c.il < 0 || c.il >= (int) free_slots.size()) continue;
        if (max_a_layer > 0 && taken[(size_t) c.il] >= max_a_layer) continue;
        const std::vector<int>& fs = free_slots[(size_t) c.il];
        if (next[(size_t) c.il] >= fs.size()) continue;
        out.push_back(LivePfHand{c.il, c.e, fs[next[(size_t) c.il]++], c.rs, c.lv});
        ++taken[(size_t) c.il];
    }
}

}  // namespace maya::core
