// The order in which a Saguaro host gives RAM back under memory pressure (PLAN-p125y).  Pure policy - the serve
// loop's park_tick (generate.cpp) samples the memory, runs the tiers through this file and carries out the calls
// (FileExpertSource::relieve_ram_floor / restore_resident, park::plan).
//
// THE ORDER OF GIVE-WAY (Ken 11-28, after the mortar card: 6.8 GiB free, 5.5 GiB of swap, and the ONLY lever the
// engine had was dropping a parked 111K-token conversation):
//   1) the EXPERT RAM tier unpins and frees its coldest experts (their reads fall back to the file / SSD tier),
//      in steps, until the pressure clears or a floor - a minimum expert RAM tier, configurable - is reached.
//      Experts can always be read again from the SSD; a dropped conversation costs its whole re-read.
//   2) only THEN parked conversations leave RAM - and only once their session file is complete, so they can be
//      restored from disk (park::Limits::keep_unsaved: never an unsaved drop on this path).
//   3) when the RAM is free again the tier grows back: it re-reads the HOTTEST of the experts it gave back into
//      its places, rate-limited, and never while the host is still under pressure.
// This is the arithmetic of that order; the tier's byte-for-byte safety (grace windows, the registered prefix,
// the re-check of a trimmed slot) is expert_source's, and what the conversations release is park_policy's.
#pragma once

#include "saguaro_qfn/core/park_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core::giveback {

struct Limits {
    // SAGUARO_EXPERT_TIER_FLOOR_GIB: the floor of the expert RAM tier under give-way, in bytes of held experts
    // (0: give as much as the tier can until the pressure clears; the GPU-registered prefix and a cudaHostAlloc
    // arena are lower bounds relief cannot pass either way).
    uint64_t floor_bytes = 0;
    // SAGUARO_EXPERT_TIER_STEP_GIB: one give-way round asks for at most this much (the tier gives back IN STEPS:
    // each round re-measures with the next tick).
    uint64_t step_bytes = 8ull << 30;
    // SAGUARO_EXPERT_TIER_TAKE_GIB: one take-back round re-reads at most this much (rate limit 3).
    uint64_t regrow_bytes = 4ull << 30;
};

/// 1): the bytes the expert RAM tier hands back before any parked conversation does - what the pressure asks,
/// capped by what the tier holds above its floor.  Unknown pressure (0) asks nothing; a tier already at or
/// under its floor (it started small, or a previous round reached it) gives nothing.
inline uint64_t tier_give_bytes(uint64_t tier_live_bytes, uint64_t need, uint64_t floor_bytes) {
    if (need == 0 || tier_live_bytes <= floor_bytes) return 0;
    return std::min(need, tier_live_bytes - floor_bytes);
}

/// The conversations' share: what the pressure still asks after the tier's bytes came back.  park::plan gets the
/// same figure as `pending_bytes` (RAM on its way back that must not be asked for twice), so a tier that answered
/// the whole ask leaves every park in place.
inline uint64_t need_after_tier(uint64_t need, uint64_t tier_gave) { return need > tier_gave ? need - tier_gave : 0; }

/// The give-way measured against the HOST, not against its own madvise (PLAN-p125y c3): a round that handed over
/// `claimed` bytes is answered when the available RAM came up by at least a quarter of them between the tick
/// that asked and the next one.  MADV_DONTNEED is a request, not a promise - pages a driver still pins survive
/// it, and mortar's card of 2026-11-29 counted 68 GiB 'given back' across 15 rounds while `available` never
/// left 12-15 GiB: the tick kept believing 5 GiB a round had come, stripped the tier to zero (decode 28.8 ->
/// 4.2 tok/s on file reads) and dropped the parks anyway.  A quarter, not all: RAM that really comes back is
/// shared with every other hand on the host (the test itself restored GBs between samples), and this guards
/// against a give-way that answers NOTHING, not against every byte of noise.  Unanswered twice in a row: the
/// host keeps those pages pinned, and asking again only strips the tier for file-read decode.
inline bool give_was_answered(uint64_t claimed, uint64_t avail_before, uint64_t avail_now) {
    if (claimed == 0) return true;
    const uint64_t gain = avail_now > avail_before ? avail_now - avail_before : 0;
    return gain >= claimed / 4;
}

/// 3): the bytes the tier takes back this round - rate-limited, and only while the host is calm: no pressure
/// (park::pressure_need, the own_pinned credit included), no swap above the bar (P124x), no stalls above the PSI
/// bar, known telemetry, and the step itself must not take the available RAM under the park's free floor (a
/// take-back that starts the next storm is no growth at all).  `tier_target`: the size the tier was pinned at -
/// the take-back grows back toward it, never past it.
inline uint64_t tier_take_back_bytes(uint64_t tier_live_bytes, uint64_t tier_target_bytes, const park::Memory& mem,
                                     const park::Limits& lim, const Limits& gl) {
    if (gl.regrow_bytes == 0 || tier_target_bytes <= tier_live_bytes) return 0;
    if (!mem.available || mem.swapping_out || park::swap_high(mem, lim) || park::psi_high(mem, lim)) return 0;
    if (park::pressure_need(mem, lim) > 0 || park::severe(mem, lim)) return 0;
    const uint64_t step = std::min(gl.regrow_bytes, tier_target_bytes - tier_live_bytes);
    if (*mem.available <= lim.free_bytes + step) return 0;
    return step;
}

// PLAN-repin-off-batch (1.3.5's last stall-gate failure, Paul 12-08): the take-back used to run whole on the
// serve loop's thread - 587 experts / 1.15 GiB re-read in ONE call, 2676 ms with a slot answering ("stall
// 2676 ms: park tick").  It runs on the expert source's own background thread now, in steps: every step
// re-reads at most `step_bytes` (the source's restore_resident capped at it), so no single step's file reads -
// and with them its complement_mu_ holds - run long, and the round stops between steps when the give-way needs
// the bytes back (the growth never blocks a growing K/V: the experts become resident as they land, and the
// decode reads a not-yet-restored one from the files meanwhile).

/// One step of the background take-back: at most this many bytes re-read per step.  SAGUARO_REPIN_STEP_MIB
/// (unset, 0 or below: the default).
constexpr uint64_t kRepinStepBytesDefault = 64ull << 20;

inline uint64_t repin_step_bytes(const char* v) {
    if (v == nullptr) return kRepinStepBytesDefault;
    const long long mib = std::atoll(v);
    return mib > 0 ? ((uint64_t) mib << 20) : kRepinStepBytesDefault;
}

/// One take-back round, in steps: `apply` is asked for at most `step_bytes` a step and lands what it gets (the
/// source's restore_resident, capped at the step); a step answering less than it was asked ends the round
/// (nothing more to take: the trims ran out, a place was re-homed, a guard refused), and `stop` - checked
/// between steps, and inside the source per expert - ends it early.  Returns the bytes landed.  Pure: the
/// stepping is the policy here, the bytes are the source's (take_back_test pins both).
template <class Apply, class Stop>
inline uint64_t take_back_round(uint64_t want, uint64_t step_bytes, Apply&& apply, Stop&& stop) {
    if (want == 0 || step_bytes == 0) return 0;
    uint64_t got = 0, left = want;
    while (left > 0 && !stop()) {
        const uint64_t ask = left < step_bytes ? left : step_bytes;
        const uint64_t g = apply(ask);
        got += g;
        if (g < ask) break;   // (the step could not answer all it was asked: nothing more this round)
        left -= g;
    }
    return got;
}

}  // namespace strata::core::giveback
