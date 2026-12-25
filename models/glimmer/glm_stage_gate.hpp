#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace saguaro::model::glimmer {

// Who works in a stage: a read beside steps stands back between two of its layers while a step (or the drafter) is there,
// for at most `share` of its own time - QFN's SAGUARO_BATCH_DECODE_SHARE, kept a stage.
class StageGate {
public:
    using Done = bool (*)(void*);   // is an event's work over
    explicit StageGate(Done d) : done(d) {}
    void open(size_t stages, double share) {
        std::lock_guard lk(mu_);
        share_ = share;
        t0_ = Clock::now();
        held_.assign(stages, Held{});
    }
    // A step's stage: under way from `start` (null: from now) to `end`.  leave() before the events are used again.
    void enter(int owner, int stage, void* start, void* end) {
        std::lock_guard lk(mu_);
        in_.push_back({++id_, owner, stage, start, end});
    }
    void leave(int owner) {
        std::lock_guard lk(mu_);
        std::erase_if(in_, [&](const In& i) { return i.owner == owner; });
    }
    double held_ms(size_t stage) {
        std::lock_guard lk(mu_);
        return held_[stage].ms;
    }
    // The read's threads, before a layer: waits for the steps that are in the stage now, while its share allows.
    void stand_back(size_t stage) {
        std::unique_lock lk(mu_);
        if (share_ < 0) return;
        Held& h = held_[stage];
        const uint64_t last = id_;
        for (bool waits = false;; waits = true) {
            const bool busy = std::any_of(in_.begin(), in_.end(), [&](const In& i) {
                return i.id <= last && i.stage == (int) stage && (!i.start || done(i.start)) && !(i.end && done(i.end));
            });
            const auto now = Clock::now();
            if (!waits) {
                const double ran = std::chrono::duration<double, std::milli>(now - t0_).count() - h.ms;
                if (!busy || h.ms >= share_ * ran) return;
                if (h.waiting++ == 0) h.since = now;
            } else if (!busy) {
                if (--h.waiting == 0) h.ms += std::chrono::duration<double, std::milli>(now - h.since).count();
                return;
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            lk.lock();
        }
    }

private:
    using Clock = std::chrono::steady_clock;
    const Done done;
    struct In {
        uint64_t id;
        int owner, stage;
        void *start, *end;
    };
    struct Held {
        double ms = 0;
        int waiting = 0;
        Clock::time_point since{};
    };
    std::mutex mu_;
    std::vector<In> in_;
    std::vector<Held> held_;
    uint64_t id_ = 0;
    double share_ = -1;
    Clock::time_point t0_{};
};

}  // namespace saguaro::model::glimmer
