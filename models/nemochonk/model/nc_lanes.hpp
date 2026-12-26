// models/nemochonk/model/nc_lanes.hpp - the steps under way, one a lane: a failure stays with the lane it happened in.
#pragma once

#include <exception>
#include <string>
#include <utility>

namespace nemochonk::model {

struct LaneState {
    bool active = false, tail = false;   // a step under way; its later groups not launched yet
    std::string err;                     // why its later groups did not start
    void start(bool more) { active = true, tail = more, err.clear(); }
    void drop() { active = tail = false, err.clear(); }
};

// launches what every lane still has to launch; a lane that fails keeps the reason for its own finish()
template <class Lanes, class Launch>
void lanes_tails(Lanes& lanes, Launch&& launch) {
    for (size_t l = 0; l < lanes.size(); ++l) {
        LaneState& s = lanes[l];
        if (!s.active || !s.tail) continue;
        s.tail = false;
        try {
            launch(l);
        } catch (const std::exception& e) {
            s.err = e.what();
            if (s.err.empty()) s.err = "a launch failed";
        }
    }
}

template <class Done>
bool lane_landed(const LaneState& s, Done&& done) {
    return !s.active || !s.err.empty() || (!s.tail && done());
}

// waits for the lane's step; the lane is free after it, whatever happened.  Its failure, or empty
template <class Wait>
std::string lane_finish(LaneState& s, Wait&& wait) {
    std::string err = std::move(s.err);
    s.drop();
    try {
        if (err.empty()) wait();
    } catch (const std::exception& e) {
        err = e.what();
    }
    return err;
}

}  // namespace nemochonk::model
