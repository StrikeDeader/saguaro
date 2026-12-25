// admit_room.hpp - what gives way, and in which order, while a conversation's context does not fit its slot.
// Header-only, no GPU: generate.cpp passes the engine's calls in as hooks (ram_reclaim, slot_admit_fit),
// admit_room_test.cpp passes a fake machine's.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace strata::program::admit_room {

enum Give : int {
    kGave = 0,      // room was made: try the fit again
    kNothing = 1,   // nothing left to give
    kBusy = 2,      // something in flight holds what could give: not now
    kLanding = 3,   // conversation saves on their way to the disk give their RAM when they land
};

enum Park : int {
    kParked = 0,
    kUnsaved = 1,   // its save failed: it keeps its memory
    kFault = 2,     // a device fault
};

struct GiveHooks {
    std::function<bool()> busy;          // a read, a share or a window in flight
    std::function<bool()> host_short;    // host RAM is what the last fit was refused
    std::function<void()> land_saves;    // the waiting saves are written now, before their delay (no wait)
    std::function<bool()> idle_ram;      // RAM no conversation needs was given
    // the idle conversation to park, -1: none (own: also the one the asking prompt starts from; unsaved: also one
    // whose save failed)
    std::function<int(bool own, bool unsaved)> pick;
    std::function<bool()> soon;          // one was passed over that may go in a moment (its save lands, its request asks again)
    std::function<bool(int slot)> unsaved_later;   // too early to drop this one without a save: another try comes first
    std::function<int(int slot, bool unsaved)> park;    // a Park (unsaved: it goes without a save)
    std::function<bool(bool own, bool unsaved)> evict;  // the oldest conversation kept in RAM only for a return was
                                                        // dropped: one on disk, else (unsaved) any.  Never waits
    std::function<bool()> saves_pending;                // saves still hold RAM and are landing
};

// One step.  The order: RAM nobody uses, the idle conversations (coldest first), the ones kept in RAM for a return, the
// saves on their way, what the asking prompt itself starts from, and last the conversations no save could be made of.
// A conversation gives its RAM and its part of the card together.
inline Give give_one(const GiveHooks& h) {
    if (h.busy()) return kBusy;
    const bool host = h.host_short();
    if (host && h.idle_ram()) return kGave;
    const auto idle = [&](bool own, bool unsaved) -> int {   // kGave, kNothing, or -1: a device fault
        for (;;) {
            const int j = h.pick(own, unsaved);
            if (j < 0) return kNothing;
            const int p = h.park(j, unsaved);
            if (p == kFault) return -1;
            if (p == kParked) return kGave;
            if (unsaved) return kNothing;   // (pick passes over a failed one from here on)
        }
    };
    int r = idle(false, false);
    if (host) h.land_saves();   // (after the park: a save the writer has just begun is one its slot must recognize)
    if (r == kGave) return kGave;
    if (r < 0) return kNothing;
    if (host && h.evict(false, false)) return kGave;
    if (host && h.saves_pending()) return kLanding;
    if (h.soon()) return kBusy;
    if ((r = idle(true, false)) == kGave) return kGave;
    if (r < 0) return kNothing;
    if (h.soon()) return kBusy;
    if (host && h.evict(true, false)) return kGave;
    const int u = h.pick(true, true);
    if (u >= 0 && h.unsaved_later(u)) return kBusy;
    if (idle(true, true) == kGave) return kGave;
    return host && h.evict(true, true) ? kGave : kNothing;
}

enum class Room {
    backed,
    none,    // nothing can make room
    later,   // not now, but something will give: the request asks again
};

// The admission's loop: the others give way one at a time until the slot holds the prompt.
inline Room make_room(const std::function<bool()>& fit, const std::function<int()>& give) {
    while (!fit()) {
        const int q = give();
        if (q != kGave) return q == kNothing ? Room::none : Room::later;
    }
    return Room::backed;
}

// The cells a refused grow to `target` settles for: all the host copy backs already, else each token of an answer asks
// for the same refused step again.  `host_backed` -1: that copy does not grow.
inline int64_t grow_fallback(int64_t need, int64_t target, int64_t host_backed) {
    return std::max(need, std::min(target, host_backed));
}

}  // namespace strata::program::admit_room
