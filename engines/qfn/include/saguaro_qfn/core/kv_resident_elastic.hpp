#pragma once
// kv_resident_elastic.hpp - the pure arithmetic of the elastic KV resident window
// (SAGUARO_KV_RESIDENT_ELASTIC, docs/design/kv-vram-elastic.md).  The window is a streamed state's
// K/V slot pool growing into free VRAM and giving it back; these helpers answer "what is the window's
// start / step / floor / ceiling, how many slots and chunks does it hold or need, what does the
// over-carve cost, what does the giveway band ask, which chunks are coldest" for a (kv-resident,
// max-context, format) combination without a GPU, so the grow/shrink bookkeeping is unit-testable
// (the slot_sizing.hpp / kv_host_growth.hpp pattern: the growth sizing is a unit-tested helper).
//
// The window's size in CELLS:
//   start = max(--kv-resident, qsa_kv_resident_min())   what the load maps - the window as today
//   floor = qsa_kv_resident_min()                        the shrink floor (the resolve guard's 1024
//                                                        slots and the MTP verify window's 4,112
//                                                        distinct blocks both fit under it)
//   max   = min(--max-context, SAGUARO_KV_RESIDENT_ELASTIC_MAX when it is > 0)
//   step  = SAGUARO_KV_RESIDENT_ELASTIC_STEP (default 8192 cells, the kvg.step precedent): the
//           window's target moves in WHOLE steps, so the driver is called once per step, not per chunk
//
// The window's size in SLOTS (one page slot = page_size = 4 cells = one indexer block): a chunk of the
// device's granularity (2 MiB) holds `gran / bytes_per_slot` whole slots - 496 int8 slots
// (496 x 4,224 B = 1,984 cells) - and a grow maps / a shrink unmaps WHOLE chunks, never a partial one.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

#include "saguaro_qfn/core/vram_giveway.hpp"

namespace strata::core {

/// The window's shape at load, from the three numbers the load knows (all cells) plus the step.
struct KvWindowLimits {
    int64_t start_cells = 0;   ///< max(--kv-resident, min): what the load maps, the window as today
    int64_t floor_cells = 0;   ///< the shrink floor (qsa_kv_resident_min(): 20480 cells = 5120 slots)
    int64_t max_cells = 0;     ///< min(--max-context, the SAGUARO_KV_RESIDENT_ELASTIC_MAX cap)
    int64_t step_cells = 8192; ///< the logical step (whole steps; <= 0: no rounding)
};

/// The limits from the load's numbers.  `kv_resident`: --kv-resident (N > 0 - streaming); `min_cells`:
/// qsa_kv_resident_min(); `max_context`: the state's context; `cap_cells`:
/// SAGUARO_KV_RESIDENT_ELASTIC_MAX (0: no cap past --max-context); `step_cells`:
/// SAGUARO_KV_RESIDENT_ELASTIC_STEP (<= 0: the default 8192).  start >= floor always (the load's
/// window is at least the floor); max >= start whenever the context is streamed at all (a context
/// that fits is mode 0 - kv_plan - and has no window).
inline KvWindowLimits kvw_limits(int64_t kv_resident, int64_t min_cells, int64_t max_context,
                                 int64_t cap_cells, int64_t step_cells) {
    KvWindowLimits l;
    l.floor_cells = std::max<int64_t>(min_cells, 1);
    l.start_cells = std::max<int64_t>(kv_resident, l.floor_cells);
    int64_t max_cells = max_context;
    if (cap_cells > 0) max_cells = std::min(max_cells, cap_cells);
    l.max_cells = std::max(max_cells, l.start_cells);
    l.step_cells = step_cells > 0 ? step_cells : 8192;
    return l;
}

/// The live slot count a captured graph reads (the ctl[10] rule, kv_stream.cu's resolve and reset):
/// ctl[10] when the host wrote it (the window grew - SAGUARO_KV_RESIDENT_ELASTIC), the carved
/// m.n_slots when it is 0, so a graph captured without the switch behaves exactly as today.
inline int64_t kvw_ctl_live_slots(int32_t ctl_live, int64_t n_slots) {
    return ctl_live > 0 ? (int64_t) ctl_live : n_slots;
}

/// Page slots `cells` cells need (at least one).
inline int64_t kvw_slots(int64_t cells, int64_t page_size) {
    return std::max<int64_t>((cells + page_size - 1) / page_size, 1);
}

/// The grow's whole-step target for a conversation that reached `need` cells (the kvg.step rule,
/// generate.cpp's kvg_ensure): `need` rounded UP to a whole step, capped at the window's ceiling and
/// never below what the window already holds (a grow never shrinks).  A conversation that FITS what the
/// window already holds asks for nothing: the window keeps exactly what it holds - a live window that
/// is not step-aligned (after a tail shrink to an arbitrary slot target, or a --kv-resident that is
/// not a multiple of the step) is never rounded UP past what was asked (design 3.3: the window never
/// exceeds the conversation's own cells).  `live_cells` <= 0: no floor.
inline int64_t kvw_grow_target(int64_t need_cells, int64_t live_cells, const KvWindowLimits& l) {
    const int64_t want = std::min(std::max(need_cells, (int64_t) 1), l.max_cells);
    if (want <= live_cells) return live_cells;   // the conversation fits: no grow, and no rounding up past it
    int64_t t = std::max(want, live_cells);
    if (l.step_cells > 0) t = (t + l.step_cells - 1) / l.step_cells * l.step_cells;
    return std::min(t, l.max_cells);
}

/// The settle's one-step rule (design 3.4 trigger 1): a round asks for at most ONE step past the live
/// window - the band is the hysteresis, a grow never chases the conversation further than one step a
/// round - and never past the conversation's own cells (a block past n_kv is never named).
inline int64_t kvw_settle_target(int64_t live_cells, int64_t conv_cells, const KvWindowLimits& l) {
    const int64_t step = std::max<int64_t>(l.step_cells, 1);
    return std::min<int64_t>(kvw_grow_target(std::min(l.max_cells, conv_cells), live_cells, l),
                             live_cells + step);
}

/// Whole chunks one pool array needs for `slots` page slots (the pool_chunks / slot_chunks rule).
inline int64_t kvw_chunks(int64_t slots, uint64_t per_slot, uint64_t gran) {
    if (gran == 0 || per_slot == 0) return 0;
    return (int64_t) (((uint64_t) std::max<int64_t>(slots, 0) * per_slot + gran - 1) / gran);
}

/// The chunks a grow from `live_slots` to `target_slots` must map for one array (0 when the target
/// needs no new chunk - the tail chunk may already hold the new slots).
inline int64_t kvw_grow_chunks(int64_t live_slots, int64_t target_slots, uint64_t per_slot, uint64_t gran) {
    return std::max<int64_t>(kvw_chunks(target_slots, per_slot, gran) - kvw_chunks(live_slots, per_slot, gran), 0);
}

/// Whole slots one chunk holds for an array of `per_slot` bytes (496 for int8's 4,224 B a slot).
inline int64_t kvw_slots_per_chunk(uint64_t per_slot, uint64_t gran) {
    return per_slot == 0 || gran == 0 ? 0 : (int64_t) (gran / per_slot);
}

/// The window's mapped bytes at `slots` page slots (every pool array, whole chunks).
inline uint64_t kvw_mapped_bytes(int64_t slots, const std::vector<uint64_t>& per_slot, uint64_t gran) {
    uint64_t n = 0;
    for (const uint64_t b : per_slot) n += (uint64_t) kvw_chunks(slots, b, gran) * gran;
    return n;
}

/// The over-carve the residency map's five arrays (slot_block/stamp/ref, miss_block/miss_slot) gain
/// over today's carve: (max_slots - start_slots) x 5 ints.  Address space only - carved whole at
/// load, never unmapped (the window's VMM range holds the POOL arrays, not the map).
inline uint64_t kvw_overcarve_bytes(int64_t max_slots, int64_t start_slots) {
    return (uint64_t) std::max<int64_t>(max_slots - start_slots, 0) * 4 * 5;
}

/// The bytes the window can still map (the giveway band's grow ask's cap): the ceiling's mapped bytes
/// less the live ones.
inline uint64_t kvw_growable_bytes(int64_t live_slots, int64_t max_slots, const std::vector<uint64_t>& per_slot,
                                   uint64_t gran) {
    return kvw_mapped_bytes(max_slots, per_slot, gran) - kvw_mapped_bytes(live_slots, per_slot, gran);
}

/// The bytes the window can give back (the giveway band's shrink ask's cap): the live mapped bytes
/// less the floor's.
inline uint64_t kvw_shrinkable_bytes(int64_t live_slots, int64_t floor_slots,
                                     const std::vector<uint64_t>& per_slot, uint64_t gran) {
    return kvw_mapped_bytes(live_slots, per_slot, gran) - kvw_mapped_bytes(floor_slots, per_slot, gran);
}

/// The giveway band's window asks (vram_giveway.hpp's rules on the window's bytes - the band IS the
/// hysteresis): the window grows only while free VRAM is ABOVE the band top, and gives back only
/// while it is UNDER the trigger - and it gives BEFORE the cache gives to the driver (the window is
/// performance-only; the cache's chunks are experts the decode is waiting for).
inline uint64_t kvw_grow_ask(uint64_t free_bytes, const vram_giveway::Limits& g, uint64_t growable_bytes) {
    return vram_giveway::grow_ask(free_bytes, g, growable_bytes);
}
inline uint64_t kvw_shrink_ask(uint64_t free_bytes, const vram_giveway::Limits& g, uint64_t shrinkable_bytes) {
    return vram_giveway::shrink_ask(free_bytes, g, shrinkable_bytes);
}

/// The page-slot target that frees the MOST bytes without exceeding `cap_bytes` (the largest shrink
/// within the cap), never below `floor_slots`: the window is a MAPPED PREFIX (the clock sweep claims
/// any slot below the live count, so a hole would fault the copy kernel), so a shrink gives back from
/// the TAIL - whole chunks of every pool array past the target.  `freed_bytes` (nullable): the bytes
/// the target's chunks free (<= cap, and 0 when the cap frees nothing - the target is then the
/// chunk-aligned live count, and the driver unmaps nothing).  freed(target) is monotone in the
/// target, so the search is a binary one.
inline int64_t kvw_shrink_target(int64_t live_slots, int64_t floor_slots, uint64_t cap_bytes,
                                 const std::vector<uint64_t>& per_slot, uint64_t gran,
                                 uint64_t* freed_bytes = nullptr) {
    floor_slots = std::max<int64_t>(std::min(floor_slots, live_slots), 0);
    // freed(target) = mapped(live) - mapped(target) DEcreases as the target grows, so "freed <= cap"
    // is false for small targets and true for large ones; the smallest target that satisfies it is the
    // one that shrinks the window as far as the cap allows (whole chunks, never past the floor).
    int64_t lo = floor_slots, hi = live_slots;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        const uint64_t freed = kvw_mapped_bytes(live_slots, per_slot, gran) - kvw_mapped_bytes(mid, per_slot, gran);
        if (freed <= cap_bytes) hi = mid; else lo = mid + 1;
    }
    if (freed_bytes != nullptr)
        *freed_bytes = kvw_mapped_bytes(live_slots, per_slot, gran) - kvw_mapped_bytes(lo, per_slot, gran);
    return lo;
}

/// The coldness order of the window's chunk groups (design 3.5 step 2): one D2H read of
/// slot_stamp / slot_ref (the caller's), the groups scored by (fewest referenced slots, oldest
/// minimum stamp) - the COLDEST first.  A group is `group_slots` consecutive slots (the arrays lay
/// units out in order, so a chunk's slots are a contiguous run).  Pure: the eviction order's
/// bookkeeping.  `stamp` / `ref` are the host copies of the device arrays (live_slots ints each);
/// a group past the last whole one scores its remainder.
inline std::vector<int64_t> kvw_cold_order(const int32_t* stamp, const int32_t* ref, int64_t live_slots,
                                           int64_t group_slots) {
    const int64_t groups = group_slots > 0 ? (live_slots + group_slots - 1) / group_slots : 0;
    std::vector<std::pair<std::pair<int64_t, int64_t>, int64_t>> scored;
    scored.reserve((size_t) std::max<int64_t>(groups, 0));
    for (int64_t gr = 0; gr < groups; ++gr) {
        const int64_t b = gr * group_slots, e = std::min(live_slots, b + group_slots);
        int64_t refs = 0;
        int64_t min_stamp = INT64_MAX;
        for (int64_t s = b; s < e; ++s) {
            refs += ref[s] != 0 ? 1 : 0;
            min_stamp = std::min<int64_t>(min_stamp, stamp[s]);
        }
        scored.emplace_back(std::make_pair(refs, min_stamp), gr);
    }
    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first.first != b.first.first) return a.first.first < b.first.first;   // fewest referenced
        return a.first.second < b.first.second;                                     // oldest minimum stamp
    });
    std::vector<int64_t> order;
    order.reserve(scored.size());
    for (const auto& x : scored) order.push_back(x.second);
    return order;
}

/// The fill a fresh run of the over-carved residency-map arrays must hold (design 3.1: "a fresh
/// chunk of those arrays must hold -1 / -1 / 0 or nothing reads them legally" - the values
/// kv_stream_reset writes and the clock sweep reads): slot_block / slot_stamp = -1 (every 0xFF
/// byte, follow_fill_locked's kSlotFillPending), slot_ref = 0.
constexpr uint32_t kvw_fill_pending_u32 = 0xFFFFFFFFu;   // int32 -1, every byte
constexpr uint32_t kvw_fill_zero_u32 = 0u;

}  // namespace strata::core