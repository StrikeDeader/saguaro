#pragma once
// SAGUARO_ELASTIC_IDLE: how long a --batch slot has kept the same conversation idle.  Pure (slot_idle_test).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

/// One slot as last seen: `stamp` names the request it served last (its start time), `n` the tokens it holds.  An idle
/// stretch starts whenever the slot is not keeping a conversation, or keeps another one (stamp or length changed).
template<class Time>
struct SlotIdleSeen {
    Time stamp{}, since{};
    size_t n = 0;
    bool kept = false;

    /// Records the slot at `now`; true when it has kept the same conversation since `since` (the stretch goes on).
    bool see(Time now, bool keeps, Time stamp_now, size_t n_now) {
        if (keeps && kept && stamp == stamp_now && n == n_now) return true;
        stamp = stamp_now;
        since = now;
        n = n_now;
        kept = keeps;
        return false;
    }
};

/// Whether a window's end may cut slot b back to what its conversation holds: not while anything writes it - a decode, a
/// read, or an admission backing it (`admit`: the main session's, `fill`: one prepared beside the slots).
inline bool slot_settles(int b, bool active, bool reading, int skip, int admit, int fill) {
    return !active && !reading && b != skip && b != admit && b != fill;
}

/// One slot's say in which idle conversation rests (gives its K/V pages up, its host copy stays).
struct RestSlot {
    bool idle = false;        ///< nothing decodes, reads or waits in it
    bool holds_pages = false;
    long long used = 0;       ///< when its last request started
};

/// The next one to rest: the idle slot used longest ago that holds pages; -1: none.  `keep_newest` leaves the slot of the
/// most recent conversation alone (nobody needs its pages yet).
inline int next_to_rest(const std::vector<RestSlot>& v, bool keep_newest) {
    int oldest = -1, newest = -1;
    for (int b = 0; b < (int) v.size(); ++b) {
        if (newest < 0 || v[(size_t) b].used > v[(size_t) newest].used) newest = b;
        if (!v[(size_t) b].idle || !v[(size_t) b].holds_pages) continue;
        if (oldest < 0 || v[(size_t) b].used < v[(size_t) oldest].used) oldest = b;
    }
    if (keep_newest && oldest == newest) return -1;
    return oldest;
}

/// How many of `n` chunks of `chunk` bytes may come from VRAM nobody uses: `keep` bytes of the `free` ones stay free.
inline int64_t fresh_chunks(int64_t n, int64_t free, int64_t keep, int64_t chunk) {
    if (n <= 0 || chunk <= 0 || free <= keep) return 0;
    const int64_t room = (free - keep) / chunk;
    return n < room ? n : room;
}

}  // namespace strata::program
