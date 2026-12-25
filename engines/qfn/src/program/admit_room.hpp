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

struct GiveHooks {
    std::function<bool()> busy;                // a read, a share or a window in flight
    std::function<bool()> host_short;          // host RAM is what the last fit was refused
    std::function<void()> land_saves;          // the waiting turn saves are written now, before their delay (no wait)
    std::function<bool()> idle_ram;            // RAM no conversation needs was given
    std::function<int(bool source)> pick;      // the idle conversation to park, -1: none (source: the one the asking
                                               // prompt starts from may go too)
    std::function<bool(int slot)> park;        // it is saved and gives its memory; false: a device fault
    std::function<bool()> evict_saved;         // the oldest conversation kept in RAM only for a return was dropped
    std::function<bool()> saves_pending;       // saves still hold RAM
};

// One step.  The order: RAM nobody uses, the idle conversations (coldest first; the asking prompt's own source last),
// the conversations kept in RAM for a return.  A conversation gives its RAM and its part of the card together.
inline Give give_one(const GiveHooks& h) {
    if (h.busy()) return kBusy;
    const bool host = h.host_short();
    if (host) {
        h.land_saves();
        if (h.idle_ram()) return kGave;
    }
    int j = h.pick(false);
    if (j < 0) {
        if (host && h.evict_saved()) return kGave;
        if (host && h.saves_pending()) return kLanding;
        j = h.pick(true);
    }
    return j >= 0 && h.park(j) ? kGave : kNothing;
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
