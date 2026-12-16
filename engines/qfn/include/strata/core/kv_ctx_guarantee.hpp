#pragma once
// kv_ctx_guarantee.hpp - paul-kv-180k (Ken's binding rule, SPEC CTX-1/CTX-3, restated by the
// RCA-paul-164k correction plan B): the configured context is guaranteed at load.  A streamed
// conversation's K/V lives in its pinned host copy, which grows with the conversation: the copy's
// ADDRESSES are reserved for the whole --max-context and the RAM is pinned as the cells arrive
// (kv_host_growth.hpp's arithmetic; layer.cpp's SAGUARO_KV_HOST_ELASTIC).  A box whose RAM cannot
// pin a conversation's whole-context copy would refuse the request mid-conversation ("no RAM is
// left to pin this request's context") - the rule forbids it - so the LOAD proves the configured
// context's copies fit the RAM the box can give, and rejects the config with the numbers when they
// do not (CTX-3: never a request).  The expert tier then takes what the guarantee leaves (the
// PLE-room rule turned around: K/V first, caches second - resident_policy.hpp, expert_source.hpp's
// tier_room).  Pure arithmetic - no GPU, no allocation (the kv_host_growth.hpp / kv_resident_elastic
// .hpp pattern, unit-testable on a CPU).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::core {

/// The headroom the guarantee keeps beside the K/V: the same 4 GiB the host RAM plan and the
/// expert tier's what-fits clamp keep (host_ram_plan.hpp's kReserveBytes; generate.cpp's
/// SAGUARO_RESIDENT_HEADROOM_GIB default).
inline constexpr uint64_t kCtxHeadroomBytes = 4ull << 30;

/// What the load knows about the box and the configured context.
struct CtxFacts {
    uint64_t max_context = 0;   ///< the configured --max-context (cells)
    uint64_t reserved = 0;      ///< qsa_kv_host_reserved_bytes: the whole-context K/V every session holder's copy reserves
    uint64_t backed = 0;        ///< qsa_kv_host_bytes: the pages pinned now (the elastic copies' start steps)
    uint64_t available = 0;     ///< the RAM reading: MemAvailable under the cgroup limits, the commit capacity beside it (the min)
    uint64_t pin_cap = 0;       ///< SAGUARO_KV_HOST_MIB's cap in bytes (0: no cap - what the OS gives)
    bool known = false;         ///< the RAM reading succeeded
};

/// The verdict: whether the configured context's K/V is guaranteed at load, the room it was judged
/// against, the largest context the room holds, and the one line saying it.
struct CtxVerdict {
    bool checked = false;   ///< the facts say something: a RAM reading, a context and reserved copies
    bool elastic = false;   ///< the copies still grow (reserved past backed): the guarantee is about the growth
    bool fits = false;      ///< the configured context's whole-context K/V fits the room (or is already committed)
    uint64_t room = 0;      ///< what the box can pin: min(available - headroom, pin_cap), 0 at or under
    uint64_t need = 0;      ///< what the configured context needs: reserved (the holders' whole-context copies)
    uint64_t ctx_fits = 0;  ///< the largest context the room holds for the same holders (0: not even one cell)
    std::string why;        ///< the one line: the numbers, and the way out
};

/// The guarantee: `reserved` (every holder's copy reserved for the whole `max_context`) plus the
/// headroom against the RAM the box can give.  A copy already pinned whole (reserved == backed) has
/// committed its RAM at load - the load itself proved it, nothing to refuse.  An elastic copy's
/// growth must fit: reserved <= room.  The room takes SAGUARO_KV_HOST_MIB's cap when one is set (a
/// cap under the reserve refuses the same config, with the cap named).
inline CtxVerdict guarantee_ctx_at_load(const CtxFacts& f) {
    CtxVerdict v;
    v.checked = f.known && f.max_context > 0 && f.reserved > 0;
    if (!v.checked) {
        v.why = "not checked (no RAM reading, no configured context, or no session holds a streamed K/V)";
        return v;
    }
    v.elastic = f.reserved > f.backed;
    uint64_t room = f.available > kCtxHeadroomBytes ? f.available - kCtxHeadroomBytes : 0;
    if (f.pin_cap > 0) room = std::min(room, f.pin_cap);
    v.room = room;
    v.need = f.reserved;
    // reserved scales with the context (every holder's copy reserves the whole context's K/V), so
    // the room holds `room / (reserved per cell)` cells for the same holders - the per-cell figure
    // rounded UP, so the answer is never a context the room does not hold (and no multiply that
    // could overflow: the figures are one load's byte counts).
    const uint64_t per_cell = (f.reserved + f.max_context - 1) / f.max_context;
    v.ctx_fits = per_cell > 0 ? std::min(f.max_context, room / per_cell) : f.max_context;
    if (!v.elastic) {
        v.fits = true;   // pinned whole at load: the RAM is committed, the load proved the box holds it
        v.why = "the sessions' K/V copies are pinned whole: the box holds the configured context";
        return v;
    }
    v.fits = f.reserved <= room;
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "%.2f GiB of pinned K/V for the sessions at that context (%.2f GiB room: %s)",
                  (double) f.reserved / 1073741824.0, (double) room / 1073741824.0,
                  f.pin_cap > 0 ? "the SAGUARO_KV_HOST_MIB cap and the RAM"
                                : "MemAvailable less the 4 GiB headroom");
    v.why = buf;
    return v;
}

}  // namespace strata::core