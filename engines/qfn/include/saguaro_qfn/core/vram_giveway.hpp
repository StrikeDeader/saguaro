// The VRAM give-way when another process takes the card's memory (PLAN-qe4-vram-giveway, idea 5 of the k5 QEngine
// survey: QEngine watches free VRAM every 200 ms and moves resident expert groups to host in bounded chunks -
// <= 256 MB per step - at the same address, and brings them back when the memory is freed; the survey's
// scratch/qengine/src/flash/flash.cu:3062-3120).  Pure policy - the serve loop's settle (generate.cpp,
// elastic_idle -> giveway_step, beside vram_floor) samples the card, runs the numbers here and carries out the
// calls (free_to_driver / qsa_slot_budget_add / take_back).  No QEngine code is copied; the shape of the rule is.
//
// WHY: mortar is a gaming PC and the owner's rule is that the engine gives way to other apps.  The engine already
// carries a static --vram-reserve-mib and a once-a-second floor check (SAGUARO_VRAM_FLOOR_MIB: the card's expert
// cache gives the difference back when free VRAM falls under the engine's OWN working slack) - but the floor's
// give-back is one-way: chunks released to the driver never come back, and nothing watches for the card being
// taken and then freed again.  This is the watcher:
//   * free VRAM under SAGUARO_VRAM_GIVEWAY_MIB (the trigger; the #2065 line by default - the free level under
//     which the driver pages GPU memory and a window can never finish) means another process has the card: the
//     expert cache gives chunks to the driver, in steps of at most SAGUARO_VRAM_GIVEWAY_STEP_MIB a round
//     (QEngine's bounded host time per step), until free reaches the top of the band or the cache is at its floor;
//   * free VRAM back ABOVE the band top (trigger + SAGUARO_VRAM_GIVEWAY_BAND_MIB) means the card is free again:
//     the cache maps chunks back (the driver's free pool makes them again) and refills its hottest experts - and
//     only back to what the band leaves free, so a give-way that left the card at the band top is never grown
//     back by a sample at the band top.  The band IS the hysteresis: no oscillation around one line.
//   * a give-way whose bytes never show up as free VRAM on the next sample (another hand took them straight
//     back) stops being asked for after two rounds (giveback::give_was_answered's quarter rule, on the card):
//     stripping the cache for a tug-of-war it cannot win is the failure P125y c3 paid for on the host side.
// What the give-way does NOT do: it never parks a conversation itself (that stays SAGUARO_ELASTIC_IDLE's
// machinery; the giveway only lowers its idle bar while the cache has given all it can - generate.cpp, eidle_tick),
// and it never touches the prompt path's loan (the give path's own floor and loan guard).
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::vram_giveway {

struct Limits {
    // SAGUARO_VRAM_GIVEWAY_MIB: free VRAM under this (bytes) is the card being taken; the give-way starts.
    // generate.cpp defaults it to the engine's own #2065 paging floor (vram::safe_floor_mib()).
    uint64_t below_bytes = 512ull << 20;
    // SAGUARO_VRAM_GIVEWAY_BAND_MIB: the band above the trigger.  A give-way round tops the card up to the band
    // top (trigger + band); the growth back starts only above it.  The band is the hysteresis - wide enough that
    // one round of giving and one of growing cannot chase each other across a single line.
    uint64_t band_bytes = 512ull << 20;
    // SAGUARO_VRAM_GIVEWAY_STEP_MIB: the most one round moves, either way (QEngine bounds its per-step host time
    // the same way: <= 256 MB a step).  The rest waits for the next round (the settle runs about once a second).
    uint64_t step_bytes = 256ull << 20;
};

/// The band's top: what a give-way round leaves free, and what the growth back must exceed to run at all.
inline uint64_t band_top(const Limits& l) { return l.below_bytes + l.band_bytes; }

/// The bytes the card's expert cache gives the driver this round: 0 while free VRAM is at or above the trigger,
/// or when there is nothing to give (`giveable_bytes` - the budget's spare chunks plus the cache above its floor,
/// in bytes: 0 there, nothing is asked).  Under the trigger the ask tops the card up to the band top, capped by
/// the step and by what can actually be given this round.
inline uint64_t shrink_ask(uint64_t free_bytes, const Limits& l, uint64_t giveable_bytes) {
    if (free_bytes >= l.below_bytes || giveable_bytes == 0) return 0;
    const uint64_t ask = band_top(l) - free_bytes;
    return std::min(std::min(ask, l.step_bytes), giveable_bytes);
}

/// The bytes the cache maps back this round: 0 while free VRAM is at or under the band top (the hysteresis: a
/// give-way that left the card AT the band top is not grown back by the sample that sees it there), or when the
/// cache has no holes to map into (`room_bytes` - the given region's unmapped bytes: 0 when it gave nothing).
/// Above the band top the ask is the excess over it, capped by the step and by the room.
inline uint64_t grow_ask(uint64_t free_bytes, const Limits& l, uint64_t room_bytes) {
    if (free_bytes <= band_top(l) || room_bytes == 0) return 0;
    const uint64_t ask = free_bytes - band_top(l);
    return std::min(std::min(ask, l.step_bytes), room_bytes);
}

/// A give-way's bytes count as answered when the next sample's free VRAM rose by at least a quarter of them
/// (giveback::give_was_answered's rule, on the card): a chunk release really frees (the settle syncs after it -
// P124e round 9), so free NOT rising says another hand took the bytes straight back, and asking again only
/// strips the cache in a tug-of-war.  Free that fell over the round answers nothing either.
inline bool give_was_answered(uint64_t claimed_bytes, uint64_t free_before, uint64_t free_now) {
    if (claimed_bytes == 0) return true;
    const uint64_t gain = free_now > free_before ? free_now - free_before : 0;
    return gain >= claimed_bytes / 4;
}

}  // namespace strata::core::vram_giveway