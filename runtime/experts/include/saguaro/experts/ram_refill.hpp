// runtime/experts/include/saguaro/experts/ram_refill.hpp - what a give-way took from the expert RAM store is read in again
// once the memory is free, on a thread of its own: no step and no serve thread waits for the drive.
//
// From QFN: the "saguaro-repin" thread (expert_source.cpp take_back_request / take_back_worker / take_back_cancel), its
// steps of 64 MiB (ram_giveback_policy.hpp repin_step_bytes), and the serve loop's pace of 4 GiB every 10 s, never sooner
// after a give-way (generate.cpp gb_take_s, regrow_bytes).
#pragma once

#include "saguaro/experts/host_mem.hpp"   // (kPage)
#include "saguaro/experts/source.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace saguaro::experts {

struct RefillPace {
    std::chrono::milliseconds calm{10000};   ///< after a give-way, and between two rounds
    uint64_t round = 4ull << 30;             ///< at most this much before the next pause
    uint64_t step = 64ull << 20;             ///< at most this much before it looks whether to stop
};

class RamRefill {
public:
    /// `full`: the store's bytes after its load, it never grows past them.  `said`: the bytes an ask brought back and why
    /// it ended early, on this class's thread.
    RamRefill(ExpertSource& src, uint64_t full, RefillPace pace = {}, std::function<void(uint64_t, const std::string&)> said = {})
        : src_(src), full_(full), pace_(pace), said_(std::move(said)) {
        pace_.step = std::max<uint64_t>(pace_.step, src.layout().max_blob() + kPage);   // (an expert is taken whole)
    }
    ~RamRefill() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    RamRefill(const RamRefill&) = delete;
    RamRefill& operator=(const RamRefill&) = delete;

    /// Call it before a give-way: a refill under way stops at its next step, and the calm starts anew.
    void giving() {
        { std::lock_guard<std::mutex> lk(mu_); gave_ = Clock::now(); any_ = true; ++gives_; busy_ = false; }
        cv_.notify_all();
    }
    /// At a quiet point: `held` is what the store holds, `room` what it may take now.  Never waits.  False: nothing was
    /// given back, the store is whole, or a refill is under way already.
    bool quiet(uint64_t held, uint64_t room) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!any_ || busy_ || held >= full_) return false;
            want_ = std::min(full_ - held, room);
            busy_ = true;
            if (!th_.joinable()) th_ = std::thread([this] { run(); });
        }
        cv_.notify_all();
        return true;
    }
    bool busy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return busy_;
    }

private:
    using Clock = std::chrono::steady_clock;

    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || busy_; });
            if (quit_) return;
            const uint64_t gives = gives_;
            uint64_t want = want_, got = 0;
            Clock::time_point from = gave_;
            std::string err;
            auto over = [&] { return quit_ || gives_ != gives; };
            for (bool more = true; more && !over();) {
                if (cv_.wait_until(lk, from + pace_.calm, over)) break;
                // (a step without room too: it serves again what a reader kept in memory)
                for (uint64_t round = 0; more && !over() && round < pace_.round;) {
                    const uint64_t ask = std::min(want, pace_.step);
                    lk.unlock();
                    const uint64_t n = src_.take_back(ask, err);
                    lk.lock();
                    want -= std::min(want, n);
                    round += n;
                    got += n;
                    more = n > 0 && want > 0 && err.empty();
                }
                from = Clock::now();
            }
            if (gives_ == gives) busy_ = false;
            if (said_ && (got > 0 || !err.empty())) {
                lk.unlock();
                said_(got, err);
                lk.lock();
            }
        }
    }

    ExpertSource& src_;
    const uint64_t full_;
    RefillPace pace_;
    std::function<void(uint64_t, const std::string&)> said_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    Clock::time_point gave_{};
    uint64_t want_ = 0, gives_ = 0;
    bool any_ = false, busy_ = false, quit_ = false;
};

}  // namespace saguaro::experts
