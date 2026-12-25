// slot_fit_card.hpp - one card's half of generate.cpp's slot_fit (q1-fix-140b4-pair), and the admission's
// device ask to the give-way Broker.  Header-only, no GPU: generate.cpp passes the engine's calls in as
// hooks, slot_fit_pair_test.cpp passes a fake 16 GB card's.
//
// The fit is the authority on backing.  The Broker's walk (grow_path.hpp) runs first and gives in MEM-7's
// order, but its ask is an estimate and a grow inside the claim asks nothing, so the fit still gives the
// expert cache's remaining shortfall itself, down to `floor` (paul-kv-giveway-164k: 0 for an admission or
// a grow - CTX-1, never a refusal while the cache can give).  v1.4.0-beta.4 dropped that give (p3-grow-path
// F3) and refused 16K-24K prompts on mortar while the cache still held 4.3 GB of give-way room.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace strata::program::slot_fit {

// The bytes an admission asks the Broker for on one card: the claim's bytes past what the slot holds, and
// never less than the chunks its arrays (and its RoPE table) still lack for the claim - the per-cell figure
// misses each array's chunk rounding and the rope table.
inline int64_t admit_device_ask(int64_t claim_bytes, int64_t backed_bytes, int64_t need_chunks, int64_t granularity) {
    return std::max<int64_t>(std::max<int64_t>(claim_bytes - backed_bytes, need_chunks * granularity), 0);
}

// The engine's calls for slot b on card k.
struct CardHooks {
    std::function<bool(bool trim)> fits;             // session_slot_fit(target, trim) || session_slot_fit(need, false)
    std::function<int64_t()> budget_free;            // the card's free slot-budget chunks
    std::function<int64_t(int64_t cells)> need;      // session_slot_need: chunks still unmapped for `cells`
    std::function<int64_t(int64_t chunks)> fresh_room;   // free VRAM made into budget chunks; > 0: some came
    std::function<bool()> quiet;                     // the card may give now
    std::function<bool()> rest_candidate;            // an idle slot could rest once the card is quiet
    std::function<bool()> rest_one;                  // one idle slot rested (its pages back to the budget)
    std::function<bool()> wake;                      // slot_wake: the grown slot's residency restarts
    std::function<bool()> can_give;                  // give_on && the cache sits above the floor
    std::function<bool()> host_refused;              // the last fits() was refused host RAM (null: never)
    std::function<void(int64_t chunks)> give;        // the cache gives at least `chunks` to the budget, to the floor
};

// 0: backed; 1: no memory; 2: the card could give but is busy (retry when quiet).  `ring`: the slot has a
// VRAM ring (slot_cells >= 0); without one only its host copies were fitted and there is no budget to feed.
inline int card_fit(bool trim, bool ring, int64_t need_cells, int64_t target_cells, const CardHooks& h) {
    bool ok = h.fits(trim);
    const auto budget_short = [&] { return h.need(need_cells) > h.budget_free(); };
    if (!ok && ring && budget_short()) {
        const int64_t fr = h.budget_free();
        if (h.fresh_room(std::max<int64_t>(h.need(target_cells) - fr, 16)) > 0) ok = h.fits(false);
    }
    if (!ok && ring && budget_short()) {
        if (!h.quiet()) {
            if (h.rest_candidate()) return 2;
        } else {
            while (!ok && budget_short() && h.rest_one()) ok = h.fits(false);   // idle VRAM gives before experts (MEM-7)
        }
    }
    if (ok) return h.wake() ? 0 : 1;
    if (!ring) return 1;   // host copies only: the RAM give-way ran inside the failed host grow
    // only host RAM is short: the expert cache's VRAM cannot help, and each retry would drain it further
    if (h.host_refused && h.host_refused() && !budget_short()) return 1;
    if (!h.give || !h.can_give()) return 1;
    if (!h.quiet()) return 2;
    h.give(std::max<int64_t>(h.need(target_cells) - h.budget_free(), 16));
    return h.fits(false) && h.wake() ? 0 : 1;
}

// A running answer's grow the cards refused (fit: 1): the idle conversations of the card that is short give theirs, one at
// a time.  `short_card`: the card the last fit() stopped at, -1 when VRAM is not what it lacked; the others have room, or
// are asked once this one has.  `reclaim(card)`: 0 when one gave.
inline int room_from_idle(int r, const std::function<int()>& fit, const std::function<int()>& short_card,
                          const std::function<int(int card)>& reclaim) {
    while (r == 1) {
        const int k = short_card();
        if (k < 0 || reclaim(k) != 0) break;
        r = fit();
    }
    return r;
}

}  // namespace strata::program::slot_fit
