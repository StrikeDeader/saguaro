// eidle_park.hpp: 1.3.5 (eidle-nonblocking) - the elastic-idle save's two decisions: the fast wait's default
// (SAGUARO_ELASTIC_IDLE_FAST_S unset: off, the timer alone - 1.3.4's 2 s default evicted agent slots in their
// tool-call gaps) and the room check (no host room for the capture: KEEP the slot, never a direct-to-disk
// write on the batch thread).
#include "saguaro_qfn/program/eidle_park.hpp"
#include "saguaro_qfn/program/idle_reclaim.hpp"

#include <cstdio>
#include <optional>

using strata::program::eidle_room;
using strata::program::idle_fast_seconds;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the fast wait's default: unset is OFF - the timer alone (the 1.3.3 behaviour)
    CHECK(idle_fast_seconds(nullptr) == 0.0);
    CHECK(idle_fast_seconds("") == 0.0);        // (atof("") = 0: off)
    CHECK(idle_fast_seconds("0") == 0.0);
    CHECK(idle_fast_seconds("-1") == 0.0);
    CHECK(idle_fast_seconds("junk") == 0.0);    // (atof: 0 - off, never a stall)
    CHECK(idle_fast_seconds("2") == 2.0);
    CHECK(idle_fast_seconds("0.5") == 0.5);
    // ... and with the default the timer alone decides, however short the stretch and however the pressure stands
    CHECK(strata::program::idle_reclaim(10.0, false, true, true, idle_fast_seconds(nullptr), 300.0)
          == strata::program::IdleVerdict::None);
    CHECK(strata::program::idle_reclaim(1000.0, false, false, false, idle_fast_seconds(nullptr), 300.0)
          == strata::program::IdleVerdict::Timer);

    // the room decision: no room (or none known) -> KEEP the slot
    const uint64_t floor = 4ull << 30;
    CHECK(!eidle_room(std::nullopt, 0, floor));              // unknown RAM: no room - the guard cannot price it
    CHECK(!eidle_room(std::nullopt, 1 << 30, floor));
    CHECK(!eidle_room(0, 0, floor));                         // nothing available
    CHECK(!eidle_room(floor - 1, 0, floor));                 // under the floor: no room
    CHECK(eidle_room(floor, 0, floor));                      // at the floor, nothing to allocate: room
    CHECK(!eidle_room(floor, 1, floor));                     // a byte over: no room
    CHECK(eidle_room(floor + 100, 100, floor));              // exactly the room over the floor
    CHECK(!eidle_room(floor + 99, 100, floor));
    CHECK(eidle_room(16ull << 30, 12ull << 30, floor));      // a 12 GiB capture over a 4 GiB floor in 16 GiB
    CHECK(!eidle_room(16ull << 30, 13ull << 30, floor));
    // the decision the engine applies on a refusal: keep when there is no room (eidle_tick's retry path)
    auto keeps = [&](std::optional<uint64_t> avail, uint64_t alloc) { return !eidle_room(avail, alloc, floor); };
    CHECK(keeps(std::nullopt, 1 << 30));
    CHECK(!keeps(64ull << 30, 1 << 30));

    if (fails == 0) std::printf("eidle_park_test: all passed\n");
    return fails == 0 ? 0 : 1;
}