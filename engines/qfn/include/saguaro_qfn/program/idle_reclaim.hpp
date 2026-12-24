// include/saguaro_qfn/program/idle_reclaim.hpp - qe1: when an idle --batch slot gives its VRAM back (SAGUARO_ELASTIC_IDLE).
//
// The k5 QEngine survey's idea 1 (SURVEY.md): QEngine does not wait a fixed timer for an idle conversation to give
// its VRAM back to the expert cache - the wait follows the PRESSURE.  While another conversation is decoding and
// the expert cache holds under 90% of its slots, an idle conversation gives way after a short wait
// (SAGUARO_ELASTIC_IDLE_FAST_S; 1.3.5: off by default - 1.3.4's 2 s default evicted agent slots in their
// tool-call gaps and every park stopped the batch loop, so the timer alone is the default now): its slot's VRAM
// returns to the budget, the cache takes it back and refills, and the decoder whose experts were streaming from
// the RAM tier gets them in VRAM again.  Else the fixed timer (SAGUARO_ELASTIC_IDLE_S).  The moving conversation
// is never the one that gives way.
//
// QFN's give-back machinery (the elastic slots, the give / take-back of the expert cache) already exists; this is
// the policy on top of it - the same decision the idle tick (generate.cpp's eidle_tick) makes for every slot.
//
// Pure (no GPU, no clock, no environment read): the idle tick passes in what it knows and applies what comes back.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::program {

/// The fast wait from SAGUARO_ELASTIC_IDLE_FAST_S's value: unset is 0 (OFF - the timer alone; 1.3.4's 2 s default
/// evicted agent slots in their tool-call gaps and every park stopped the batch loop, eidle-nonblocking), a value
/// over 0 is that many seconds, anything else 0.  The engine's getenv result goes in (nullptr: unset).
inline double idle_fast_seconds(const char* v) {
    if (v == nullptr) return 0.0;
    const double s = std::atof(v);
    return s > 0.0 ? s : 0.0;
}

/// The percent of its slots an expert cache must hold to count as NOT short of experts (QEngine's 90).
constexpr int64_t kCacheHoldPct = 90;

/// True when the expert cache is short: fewer than `pct` percent of its `full` slots hold experts (`held`).
/// A cache with no slots is never short (there is nothing to be short of); one that holds everything is not.
inline bool cache_short(int64_t held, int64_t full, int64_t pct = kCacheHoldPct) {
    return full > 0 && held >= 0 && held * 100 < full * pct;
}

/// What one idle slot's stretch decides this tick.
enum class IdleVerdict {
    None,   ///< wait: the stretch has reached neither wait
    Fast,   ///< give way now: another conversation decodes, the cache is short, and the fast wait is reached
    Timer,  ///< give way now: the fixed timer (SAGUARO_ELASTIC_IDLE_S) is reached
};

/// One tick's decision for one slot.  `idle_s` is the stretch the slot has kept the same conversation (SlotIdleSeen);
/// `moving` is the slot decoding, reading or being admitted - never the one that gives way; `decoding_elsewhere`
/// another conversation is decoding; `short_cache` the expert cache holds under its percent of its slots;
/// `fast_s` the fast wait (SAGUARO_ELASTIC_IDLE_FAST_S, <= 0: off - the timer alone); `timer_s` the fixed timer.
inline IdleVerdict idle_reclaim(double idle_s, bool moving, bool decoding_elsewhere, bool short_cache,
                                double fast_s, double timer_s) {
    if (moving) return IdleVerdict::None;
    if (idle_s >= timer_s) return IdleVerdict::Timer;
    if (fast_s > 0.0 && decoding_elsewhere && short_cache && idle_s >= fast_s) return IdleVerdict::Fast;
    return IdleVerdict::None;
}

}  // namespace strata::program