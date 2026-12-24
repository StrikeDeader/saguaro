// host_give_wait.hpp: hang-2111 follow-up 1 - the host K/V give-way picks another victim or waits
// while a request that will need host room right after is queued for the conversation.  The
// 12-19 21:10 hang: slot 2's idle 258K conversation gave way (15.1 s of host K/V release), its own
// request came back seconds later and was re-pinned from zero (11 steps, 41.9 s) - the give-back
// then the re-pin was pure waste.
#include "saguaro_qfn/program/host_give_wait.hpp"

#include <cstdio>
#include <vector>

using strata::program::HostGiveCand;
using strata::program::host_give_pick;

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the pick's order is D-002's (the coldest first), as vram_park_pick's: 0 idle (t=5), 1 idle (t=9),
    // 2 idle (t=2), 3 busy - the coldest (2) gives way
    const std::vector<HostGiveCand> four = {
        {0, false, true, false, 5.0}, {1, false, true, false, 9.0},
        {2, false, true, false, 2.0}, {3, true, true, false, 0.5},
    };
    CHECK(host_give_pick(four, -1) == 2);
    CHECK(host_give_pick(four, 2) == 0);    // the slot asking never gives way
    // a slot holding no host K/V is not a victim (nothing worth giving back)
    const std::vector<HostGiveCand> resting = {{0, false, false, false, 1.0}, {1, false, true, false, 2.0}};
    CHECK(host_give_pick(resting, -1) == 1);
    CHECK(host_give_pick({{0, false, false, false, 1.0}}, -1) == -1);

    // hang-2111 follow-up 1: the queued victim is never picked - the give-way picks ANOTHER victim
    // (the coldest whose re-admission is not queued), exactly the incident's shape reversed: slot 2's
    // conversation's request is queued (its re-admission would re-pin what the give-back releases),
    // so slot 0 - not slot 2 - gives way
    const std::vector<HostGiveCand> incident = {
        {0, false, true, false, 5.0},
        {1, false, true, false, 9.0},
        {2, false, true, true, 2.0},    // the coldest holder - but its request is queued
    };
    CHECK(host_give_pick(incident, -1) == 0);
    // ... and when the queued one is the ONLY holder, the give-way WAITS (-1): no give-back, no re-pin
    CHECK(host_give_pick({{0, false, true, true, 5.0}}, -1) == -1);
    // the queued flag beats the order: a queued coldest holder is passed over for a warmer clean one
    const std::vector<HostGiveCand> two = {{0, false, true, true, 1.0}, {1, false, true, false, 9.0}};
    CHECK(host_give_pick(two, -1) == 1);

    // busy never gives way whatever (the serve loop's in-use set minus the admission state)
    CHECK(host_give_pick({{0, true, true, false, 1.0}}, -1) == -1);
    CHECK(host_give_pick({{0, true, true, true, 1.0}}, -1) == -1);
    // every exclusion at once: nothing left to give
    CHECK(host_give_pick({{0, true, false, true, 1.0}, {1, false, false, true, 2.0},
                          {2, false, true, true, 3.0}, {3, false, true, false, 4.0}, {4, false, true, false, 4.0}},
                         3) == 4);
    CHECK(host_give_pick({}, -1) == -1);

    if (fails) return 1;
    std::printf("host_give_wait_test: %d checks OK\n", checks);
    return 0;
}
