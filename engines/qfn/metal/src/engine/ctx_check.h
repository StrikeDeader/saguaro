// ctx_check.h - metal-ctx-check-1311 (PLAN-metal-ctx-check-1311, SPEC CTX-3): the load-time context check on
// Metal - the configured context's K/V for every session against what the memory guard says macOS can give -
// as plain arithmetic so it can be tested without a Mac (metal/tests/ctx_check_test.cpp, the arena_budget.h
// pattern).  The CUDA/HIP builds' guarantee (saguaro_qfn/core/kv_ctx_guarantee.hpp, 1.3.10's paul-kv-180k item 3)
// keys on the KV-streaming pinned HOST copies' reserve - a mechanism a Mac does not have: the window's K/V is
// unified memory that grows with the conversations (window.cpp's kv_resize, lazily backed), so that check has
// nothing to judge here and 1.3.10's Mac load printed no line.  What the box must hold on Metal is the K/V at
// the configured context for every session the server can hold - the figure the window's own load line prints
// (add_slots: slots x cells x per-cell bytes) - against the room its memory guard reports: what macOS can give
// now without paging anything out (arena_budget.h's arena_avail, mac_avail_now) less the floor the guard keeps
// (arena_keep + arena_ple_reserve - kv_room's own rule).  A WARNING and never a refusal in 1.3.x (the
// 1.3.10-rc5 rule): the load goes on, and a K/V that grows past the room runs on memory macOS compresses and
// swaps for - slower, never stopped (window.cpp's kv_room; 5e736824f0).  No GPU, no allocation: the figures
// arrive in a CtxFigures the decode window fills (window.cpp's window_ctx_figures) and generate.cpp prints.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::metal_engine {

/// The figures the check judges and the HMEM/KMEM gauges carry, off the decode window.
struct CtxFigures {
    uint64_t max_context = 0;         // the configured --max-context (cells per slot); the caller fills it
    uint64_t cells = 0;               // the window's cells per slot at the configured context (max_cells_)
    uint64_t slots = 0;               // every slot the server can hold (the main one and the batch slots)
    uint64_t per_cell = 0;            // kv_cell_bytes(): the K/V bytes one cell of one slot holds
    uint64_t held = 0;                // the K/V buffer bytes the window holds now (the HMEM pinned)
    std::vector<uint64_t> per_slot;   // each slot's held bytes (the HMEM slots), one per slot
    double available = 0;             // what macOS can give now without paging anything out (arena_avail)
    double keep = 0;                  // the memory guard's floor: arena_keep + arena_ple_reserve
    bool known = false;               // the window is up and the available reading succeeded
};

/// The room: what the box can give the K/V - the available reading less the guard's floor, 0 at or under.
/// The same figure kv_room's own rule computes (window.cpp: avail less arena_keep + arena_ple_reserve).
inline double ctx_room(const CtxFigures& f) { return f.available > f.keep ? f.available - f.keep : 0.0; }

/// The verdict: whether the configured context's K/V is guaranteed at load, the room it was judged against,
/// the largest context the room holds, and the one line saying it (the CUDA/HIP CtxVerdict's shape, on
/// unified memory's numbers - GB, the window's own line's unit).
struct CtxCheckVerdict {
    bool checked = false;   // the figures say something: a window up, a context, slots, cells and a per-cell size
    bool fits = false;      // the configured context's K/V for every session fits the room
    double room = 0;        // ctx_room: what the box can give the K/V (bytes)
    double need = 0;        // slots x cells x per_cell: the K/V at the full context for every session (bytes)
    uint64_t ctx_fits = 0;  // the largest context the room holds for the same slots (0: not even one cell)
    std::string why;        // the one line: the numbers, and where the room comes from
};

/// The guarantee: `need` (every slot's copy at the whole context) against the room macOS can give less the
/// guard's floor.  The room holds `room / (one cell of the context, every slot)` cells for the same slots -
/// rounded DOWN, so the answer is never a context the room does not hold (the CUDA/HIP guarantee's own rule,
/// its per-cell figure rounded up).  checked gates everything: no window, no context or no K/V says nothing.
inline CtxCheckVerdict metal_ctx_check(const CtxFigures& f) {
    CtxCheckVerdict v;
    v.checked = f.known && f.max_context > 0 && f.cells > 0 && f.slots > 0 && f.per_cell > 0;
    if (!v.checked) {
        v.why = "not checked (no window, no configured context, or no slot holds a K/V)";
        return v;
    }
    v.room = ctx_room(f);
    const uint64_t per_slot = f.slots * f.per_cell;   // one cell of the context, every slot
    v.need = (double) f.cells * (double) per_slot;
    const uint64_t room_b = v.room > 0.0 ? (uint64_t) v.room : 0;
    v.ctx_fits = per_slot > 0 ? std::min<uint64_t>(f.max_context, room_b / per_slot) : f.max_context;
    v.fits = v.need <= v.room;
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "%.2f GB of K/V for the sessions at that context (%.2f GB room: what macOS can give less the "
                  "keep floor)",
                  v.need / 1e9, v.room / 1e9);
    v.why = buf;
    return v;
}

}  // namespace strata::metal_engine