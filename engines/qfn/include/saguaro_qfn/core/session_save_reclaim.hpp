// Optional SAVE admission: free reconstructible host caches, never the live device state.
#pragma once

#include "saguaro_qfn/core/conversation_file.hpp"
#include "saguaro_qfn/core/conversation_memory.hpp"

namespace strata::core {

struct SessionSaveReclaimed {
    size_t checkpoints = 0, parked = 0, bytes = 0;
};

// Called BEFORE session_save_checkpoints selects a pointer into chain. Probe after each
// eviction: freed capacity is not necessarily physical RAM returned by the allocator.
// No allocation happens here: the pressure path runs where allocating is what must not happen.
// Preserve every explicit pin and exactly the checkpoints the file would have selected
// (session_save_selected: the off rule's pair - the deepest one and its floor - or with SAGUARO_CKPT_SPREAD on
// the spread set; `spacing` names it explicitly for a test, the default is the knob).
template<class Probe>
SessionSaveReclaimed session_save_reclaim(std::vector<ConversationCheckpoint>& chain,
                                        ConversationCache& cache, const SessionSaveLive& live,
                                        uint64_t floor, Probe available,
                                        int64_t spacing = checkpoint_spread_tokens()) {
    SessionSaveReclaimed out;
    // What the file would carry, summed without a copy or an allocation (the preflight runs where allocating is
    // exactly what must not happen): session_save_selected answers the spread rule's keep for one item.
    uint64_t selected_bytes = 0;
    for (size_t i = 0; i < chain.size(); ++i) {
        if (!session_save_selected(chain, i, spacing)) continue;
        const uint64_t b = (uint64_t) chain[i].bytes();
        selected_bytes = selected_bytes > UINT64_MAX - b ? UINT64_MAX : selected_bytes + b;
    }
    const uint64_t need = session_save_peak_bytes_total(selected_bytes, live);
    auto room = available();
    auto done = [&] { return !room || need == UINT64_MAX || conversation_memory_admit(room, need, floor); };
    if (done()) return out;
    if (cache.retained_bytes()) {
        out.bytes += cache.retained_bytes();
        { auto unused = cache.take_reuse(); }
        room = available();
        if (done()) return out;
    }
    while (true) {
        const size_t before = cache.bytes();
        if (!cache.evict_oldest()) break; // pinned conversations stay parked
        ++out.parked;
        out.bytes += before - cache.bytes();
        room = available();
        if (done()) return out;
    }
    // Erase from the back: what the file would not carry goes first; erasing at i never moves the items below it,
    // so re-asking session_save_selected for each remaining index stays exact, and the kept checkpoints' order and
    // storage are preserved.
    for (size_t i = chain.size(); i-- > 0;) {
        if (session_save_selected(chain, i, spacing) || chain[i].pinned) continue;
        out.bytes += chain[i].bytes();
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
        ++out.checkpoints;
        room = available();
        if (done()) break;
    }
    return out;
}

} // namespace strata::core
