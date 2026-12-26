// models/nemochonk/tests/lanes_test.cpp - a launch that fails for one lane's step does not reach the other's
// (model/nc_lanes.hpp): the other goes on, the failed one lands, says why once and is free again.
#include "nemochonk/model/nc_lanes.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace nemochonk::model;
static int fails = 0;
#define CHECK(x) \
    do { \
        if (!(x)) ++fails, std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); \
    } while (0)

struct Lane : LaneState {
    int launched = 0;
};

int main() {
    std::vector<Lane> l(2);
    const auto done = [] { return true; };
    const auto wait = [] {};
    l[0].start(true), l[1].start(true);
    CHECK(!lane_landed(l[0], done));   // (its last card's event is an older step's until its tail is launched)
    lanes_tails(l, [&](size_t i) {
        if (i == 0) throw std::runtime_error("no memory");
        ++l[i].launched;
    });
    CHECK(l[1].launched == 1 && l[1].err.empty() && lane_landed(l[1], done));
    CHECK(lane_landed(l[0], [] { return false; }));
    lanes_tails(l, [&](size_t i) { ++l[i].launched; });
    CHECK(l[0].launched == 0 && l[1].launched == 1);   // (nothing twice, nothing after a failure)
    bool waited = false;
    CHECK(lane_finish(l[0], [&] { waited = true; }) == "no memory" && !waited && !l[0].active);
    CHECK(lane_finish(l[1], wait).empty() && !l[1].active);
    l[0].start(true);
    CHECK(l[0].err.empty());
    lanes_tails(l, [&](size_t i) { ++l[i].launched; });
    CHECK(l[0].launched == 1 && lane_finish(l[0], wait).empty());
    l[0].start(false);
    CHECK(lane_finish(l[0], [] { throw std::runtime_error("the card failed"); }) == "the card failed" && !l[0].active);
    std::printf("%d failed\n", fails);
    return fails != 0;
}
