// models/ds4/ds4_room.hpp - the room the host's plan gave the experts at the load and the engine left free: it keeps the
// conversations' whole context free from the start, so it holds fewer experts than the plan's slots. The host asks for
// that room as the conversations grow (Model::give_way) and hands it back when they shrink; no expert moves. Host code.
#pragma once

#include <algorithm>
#include <cstdint>

namespace saguaro::model::ds4 {

struct CacheRoom {
    uint64_t slot = 0, left = 0, given = 0;

    // `planned`: the plan's experts at the load, `held`: what the engine's take
    void init(uint64_t slot_bytes, uint64_t planned, uint64_t held) {
        slot = slot_bytes, given = 0;
        left = slot && planned > held ? (planned - held) / slot * slot : 0;
    }
    uint64_t give(uint64_t bytes) {   // (whole slots, rounded up)
        const uint64_t n = slot ? std::min(left, (bytes + slot - 1) / slot * slot) : 0;
        left -= n, given += n;
        return n;
    }
    uint64_t take(uint64_t bytes) {   // (whole slots, rounded down, at most what was given)
        const uint64_t n = slot ? std::min(given, bytes / slot * slot) : 0;
        left += n, given -= n;
        return n;
    }
};

}  // namespace saguaro::model::ds4
