// engines/qfn/src/program/slot_saves.hpp - what the give-ways remember of the idle slots' saves: a conversation leaves its
// slot once its save is safe, and without one only when it was really tried and nothing else gives.  Pure: the caller
// brings the clock.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

// One small record a slot, void once its conversation moved on (`t0`: its last request's start).  Slots may be added
// while the engine runs, so no index is out of range.
class SlotSaves {
public:
    static constexpr double kRetryS = 30.0;    // a direct write runs on the serving thread: a failed one waits this long
    static constexpr double kAgainS = 3.0;     // what made a save fail may pass: the last try comes this much later
    static constexpr double kLandS = 60.0;     // a save on its way for longer hangs
    static constexpr double kForgetS = 180.0;  // a gap between two looks after which the count starts over (the Mac's
                                               // regrow may look only every 160 s)

    void on_way(int slot, double t0, double now) {
        One& o = at(slot, t0);
        if (o.since < 0.0 || now - o.seen > kForgetS) o.since = now;
        o.seen = now;
    }
    // `direct`: straight to disk was tried, not only a copy in RAM.
    void failed(int slot, double t0, uint64_t folder_bytes, double now, bool direct) {
        One& o = at(slot, t0);
        if (o.first < 0.0 || now - o.last > kForgetS) { o.first = now; o.direct = false; }
        o.since = -1.0;
        o.last = now;
        o.folder = folder_bytes;
        o.direct = o.direct || direct;
    }
    void clear(int slot) { if (slot >= 0 && (size_t) slot < all_.size()) all_[(size_t) slot] = {}; }

    bool hangs(int slot, double t0, double now) const {
        const One* o = find(slot, t0);
        return o && o->since >= 0.0 && now - o->since >= kLandS;
    }
    // The next try goes straight to disk, whatever runs beside it: the one before the conversation may be dropped.
    bool try_direct(int slot, double t0, double now) const {
        const One* o = find(slot, t0);
        return o && o->first >= 0.0 && !o->direct && now - o->first >= kAgainS && now - o->last <= kForgetS;
    }
    // Not worth another try yet: it failed a moment ago and the folder got no smaller.  The second try comes soon: until
    // it failed too the conversation holds its memory.
    bool waits(int slot, double t0, uint64_t folder_bytes, double now) const {
        const One* o = find(slot, t0);
        return o && o->first >= 0.0 && folder_bytes >= o->folder && now - o->last < (o->last == o->first ? kAgainS : kRetryS) && !try_direct(slot, t0, now);
    }
    // It may go without a save, when nothing else gives.
    bool may_go(int slot, double t0, double now) const {
        const One* o = find(slot, t0);
        return hangs(slot, t0, now) ||
               (o && o->first >= 0.0 && o->direct && o->last - o->first >= kAgainS && now - o->last <= kForgetS);
    }

private:
    struct One {
        double t0 = 0.0;
        double since = -1.0, seen = 0.0;   // on its way since, last looked at
        double first = -1.0, last = 0.0;   // failed first and last
        uint64_t folder = 0;
        bool direct = false;
    };
    One& at(int slot, double t0) {
        if ((size_t) slot >= all_.size()) all_.resize((size_t) slot + 1);
        One& o = all_[(size_t) slot];
        if (o.t0 != t0) { o = {}; o.t0 = t0; }
        return o;
    }
    const One* find(int slot, double t0) const {
        return slot >= 0 && (size_t) slot < all_.size() && all_[(size_t) slot].t0 == t0 ? &all_[(size_t) slot] : nullptr;
    }
    std::vector<One> all_;
};

// Seconds before a turn save that failed `n` times over is captured anew: each costs a whole capture.
inline int recapture_pause_s(int n) { return n >= 5 ? 600 : 30 << (n < 0 ? 0 : n); }

// Whether the saves under way are worth waiting for: not once nothing of them landed for kLandS (a hung disk).
class SavesPending {
public:
    bool worth_waiting(uint64_t pending_bytes, double now) {
        if (since_ < 0.0 || least_ == 0 || pending_bytes < least_ || now - seen_ > SlotSaves::kLandS) since_ = now;
        least_ = pending_bytes;
        seen_ = now;
        return pending_bytes > 0 && now - since_ < SlotSaves::kLandS;
    }

private:
    double since_ = -1.0, seen_ = 0.0;
    uint64_t least_ = 0;
};

}  // namespace strata::program
