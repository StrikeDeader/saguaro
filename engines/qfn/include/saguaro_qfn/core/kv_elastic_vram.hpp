// include/saguaro_qfn/core/kv_elastic_vram.hpp - PLAN-kv-elastic-vram: fill unused VRAM with the resident K/V.
//
// A streamed QSA layer (--kv-resident) keeps its AUTHORITATIVE K/V in a pinned host copy and a pure CACHE of
// `n_slots` pages in VRAM (include/saguaro_qfn/kernels/kv_stream.hpp).  Decode reads a cell OUTSIDE the resident
// window through `kv_stream_resolve`: a missing block is claimed once, a CLOCK sweep frees a victim slot, and a
// copy kernel stages the block from the host copy over PCIe (zero-copy) into it.  Writers always write the host
// copy and the slot only when the block is resident, so a dropped cell is never stale and never written back -
// the VRAM window is a cache, and room in it is room to be had for the asking.
//
// This rule makes that window the LOWEST-priority borrower of the card's EXISTING elastic pool: the slot budget
// the expert cache feeds (SAGUARO_ELASTIC_SLOTS_GIVE; "elastic slots: CUDA%d's expert cache gives %lld MiB to
// the slots or the context state" / "takes %lld MiB back", generate.cpp's give / take_back).  The borrowers ahead
// of the K/V, in order: the NEW SLOTS and the PROMPT BUFFERS (a conversation's own room, and a read's loan), then
// the PROFILE-HOT EXPERTS (the cache's residents).  The resident K/V takes only what is left over - the budget's
// spare above its keep and the decoding slots' low water, exactly what take_back would hand back to the cache -
// and gives it straight back the moment one of them asks.
//
//   grow   - on a settle over a quiet card (elastic_idle), the window grows into that spare, in whole steps,
//            never past the cap (what a full --max-context window would take).
//   shrink - a borrower that needs room takes it from the window FIRST (it is the lowest priority): the cells are
//            marked non-resident (page_table -> -1) and the chunks handed back.  NO COPY - the host copy is the
//            authority, so a dropped cell is a miss later, never a write-back now.
//   inside the K/V, the LONGEST ACTIVE conversation's window is grown first and trimmed LAST (order / distribute).
//   a request is NEVER blocked on it: the grow and the shrink both run on a settle, never on the token path.
//
// SAGUARO_KV_ELASTIC_VRAM (default off until the card A/B) switches the rule on; with it off the window stays
// exactly --kv-resident and nothing below is ever consulted.  Pure arithmetic - no GPU, no CUDA/HIP - so the
// borrow, the order and the rate limit are unit-testable beside park_policy / resident_policy / vmm_grow.
//
// UNITS: every count below is CELLS of one layer's window (the window all QSA layers share a size for).  The
// serve loop converts a VRAM surplus (bytes / VMM chunks) to cells with qsa_kv_bytes_per_cell(g) x the QSA layer
// count before it calls in here, and converts a window target back to chunks when it maps.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core::kv_elastic {

/// SAGUARO_KV_ELASTIC_VRAM, read once (unset, empty or 0: off - the resident window stays --kv-resident).
inline bool on() {
    static const bool s = [] {
        const char* v = std::getenv("SAGUARO_KV_ELASTIC_VRAM");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return s;
}

/// One growth step in cells (SAGUARO_KV_ELASTIC_VRAM_STEP, default 8192 - the elastic K/V's own step).  The
/// window grows in whole steps so a borrow is a chunk-sized decision, not a per-cell one; 0 grows by exactly
/// the spare (no stepping).
inline int64_t step_cells() {
    static const int64_t s = [] {
        const char* v = std::getenv("SAGUARO_KV_ELASTIC_VRAM_STEP");
        if (v == nullptr) return 8192LL;
        char* e = nullptr;
        const long long n = std::strtoll(v, &e, 10);
        return (e != v && n >= 0) ? n : 8192LL;
    }();
    return s;
}

/// One conversation's claim on the K/V's share: `cells` its live context (the cells it could hold resident),
/// `have` the resident window it holds now, `active` whether it is decoding or reading right now.
struct Conv {
    int64_t id = 0;
    int64_t cells = 0;
    int64_t have = 0;
    bool active = false;
};

/// The conversations in the order the K/V's share is given and taken back: the longest ACTIVE context first,
/// then the longest idle one, `id` breaking a tie so the order never depends on the slot numbering.  Growth
/// walks this list front to back; a trim walks it back to front, so the longest active conversation is the
/// last to give its borrow up.
inline std::vector<int64_t> order(const std::vector<Conv>& convs) {
    std::vector<size_t> idx(convs.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        const Conv& ca = convs[a];
        const Conv& cb = convs[b];
        if (ca.active != cb.active) return ca.active;          // (active before idle)
        if (ca.cells != cb.cells) return ca.cells > cb.cells;  // (longest first)
        return ca.id < cb.id;                                  // (deterministic)
    });
    std::vector<int64_t> out;
    out.reserve(idx.size());
    for (size_t i : idx) out.push_back(convs[i].id);
    return out;
}

/// How far ONE window may grow, in cells.  `in_use`: what it holds now.  `surplus`: the cells the elastic
/// pool has spare AFTER the borrowers ahead of the K/V are served - the K/V is the lowest priority, so it
/// borrows only this.  `cap`: the ceiling the window never passes.  Grows by whole `step` units of the surplus,
/// clamped to [in_use, cap]; `step` <= 0 grows by exactly the surplus.  Never returns less than `in_use`
/// (this is the grow side; the shrink side is shrink_target).
inline int64_t grow_target(int64_t in_use, int64_t surplus, int64_t cap, int64_t step = step_cells()) {
    if (surplus <= 0 || cap <= in_use) return in_use;
    int64_t room = cap - in_use;                    // (what the ceiling allows)
    int64_t add = surplus < room ? surplus : room;  // (what the spare allows)
    if (step > 0) add = (add / step) * step;        // (whole steps; a sub-step surplus borrows nothing)
    return in_use + add;
}

/// How far one window shrinks when a borrower ahead of the K/V needs `give` cells the pool's spare cannot
/// cover: the window hands them back, never below `base` (the cells --kv-resident pins - one verify window's
/// selections must fit at once, qsa_kv_resident_min).  Instant, and a request is never blocked on it.
inline int64_t shrink_target(int64_t in_use, int64_t base, int64_t give) {
    if (give <= 0) return in_use;
    const int64_t left = in_use > give ? in_use - give : 0;
    return left > base ? left : base;
}

/// Greedy split of a borrow `budget` (cells) across the conversations: the longest ACTIVE first (order()), each
/// raised toward its `cells` (never past it - a conversation cannot hold more resident than it has), until the
/// budget runs out.  Conversations already at their context cost nothing; the ones the budget does not reach
/// keep what they hold.  Returns each conversation's new window, in the input order.
inline std::vector<int64_t> distribute(const std::vector<Conv>& convs, int64_t budget) {
    std::vector<size_t> idx(convs.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        const Conv& ca = convs[a];
        const Conv& cb = convs[b];
        if (ca.active != cb.active) return ca.active;
        if (ca.cells != cb.cells) return ca.cells > cb.cells;
        return ca.id < cb.id;
    });
    std::vector<int64_t> out(convs.size());
    int64_t left = budget;
    for (size_t i : idx) {
        out[i] = convs[i].have;  // (the default: keep what it holds)
        if (left <= 0) continue;
        const int64_t room = convs[i].cells > convs[i].have ? convs[i].cells - convs[i].have : 0;
        const int64_t give = room < left ? room : left;
        out[i] += give;
        left -= give;
    }
    return out;
}

/// The log line's cadence in seconds (SAGUARO_KV_ELASTIC_VRAM_LOG_S, default 5; 0: every change is logged).
inline long long log_interval_s() {
    static const long long s = [] {
        const char* v = std::getenv("SAGUARO_KV_ELASTIC_VRAM_LOG_S");
        if (v == nullptr) return 5LL;
        char* e = nullptr;
        const long long n = std::strtoll(v, &e, 10);
        if (e == v) return 5LL;
        return n > 0 ? n : 0LL;
    }();
    return s;
}

/// The rate-limit gate, pure: TRUE when a grow/shrink at `now` may print - the last line was at least
/// `interval_s` ago (interval_s <= 0 logs every change).  The serve loop keeps `last` (its own clock); this
/// decides whether this change prints, so a burst of settles does not flood the log.
inline bool log_due(std::chrono::steady_clock::time_point now, std::chrono::steady_clock::time_point last,
                    long long interval_s) {
    if (interval_s <= 0) return true;
    return now >= last + std::chrono::seconds(interval_s);
}

}  // namespace strata::core::kv_elastic