// include/saguaro_qfn/program/turn_bases.hpp - what a turn save may leave out: the positions that still hold what an
// earlier capture of the same place wrote to its file (header-only, CPU).
//
// A queued save is dropped when its conversation goes on, so a capture continues an older one than the last: the
// last to land, or the first, whole one while it waits.  A turn that rewrote positions below that one's end counts
// even when its own save was dropped - the file still holds what was there before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program {

class TurnBases {
public:
    /// A request goes on from `at`: everything from there on is written again.
    void wrote(int64_t at) {
        for (Capture& c : captures_) c.same = std::min(c.same, at);
    }
    void captured(uint64_t seq, int64_t tokens) { captures_.push_back({seq, tokens}); }
    /// How many leading positions are still as capture `seq` left them (-1: not a capture of this place).
    int64_t same_as(uint64_t seq) const {
        for (const Capture& c : captures_)
            if (c.seq == seq) return c.same;
        return -1;
    }
    /// The captures before `seq` are nobody's base any more.
    void settle(uint64_t seq) {
        captures_.erase(std::remove_if(captures_.begin(), captures_.end(), [&](const Capture& c) { return c.seq < seq; }),
                        captures_.end());
    }
    void clear() { captures_.clear(); }
    size_t size() const { return captures_.size(); }

private:
    struct Capture { uint64_t seq; int64_t same; };
    std::vector<Capture> captures_;
};

}  // namespace strata::program
