// models/nemochonk/moe/moe_lane_pool.hpp - NemoChonk's MoE CPU lane's persistent workers (job 141,
// PLAN-speed-single-card-141 step 3).  moe_start spawns the lane's workers fresh per MoE layer (nw-1
// std::threads, 28 layers a decode step): a scheduler wake-up and a stack setup on the lane thread's path
// per layer, which on a single-card step - where the lane's RAM experts are most of the step's wall time -
// is a measurable share of it.  QFN's engine keeps its CPU workers alive between batches instead
// (engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp: a park that spins kSpinBeforeSleep then sleeps,
// and claims that carry the epoch so a late sleeper cannot join the wrong batch - its issue #29).  This is
// that idea at the lane's scale: one pool per NcModel, made at the first lane dispatch, lane_threads()
// workers; dispatch(f) runs f once per worker and returns when every worker is back from it.  The callable
// keeps the lane's own claim loop (fetch_add over the layer's misses) - every pick writes its own slot and
// the sums are per expert, so the numbers do not depend on which worker claims what: bit-identical to the
// spawn-per-layer path by construction.  NEMOCHONK_LANE_POOL=1 selects it (nc_model.cpp's moe_start; off
// until a card measures it, ref/RULES.md), the spawn path stays the other arm.  The host side only: no
// card, no GPU.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>   // _mm_pause: the spin's hint (QFN's pool spins the same way)
#endif

namespace nemochonk::moe {

// The lane's persistent workers.  dispatch(f) runs f once per worker and blocks until every worker has
// returned from it (or the pool is stopping).  A worker that finishes a dispatch spins briefly for the next
// - the gaps inside a decode step are short and an OS wake-up costs more than that (QFN's kSpinBeforeSleep
// reasoning) - then sleeps on the condition variable, so an idle model costs no core.  f keeps its own
// errors the way the lane's worker lambda does (it captures into werr); should one escape, the pool keeps
// the first and rethrows it from dispatch(), and the worker still counts as back, so a throwing task cannot
// wedge the next dispatch.  dispatch is not reentrant (the lane's dispatches are sequential: moe_finish
// joins the lane before the next moe_start).  Not copyable or movable.  Destroy it while no dispatch is in
// flight: the model owns one and destroys it between steps.
class LanePool {
public:
    // spin_ms: how long a worker that finished a dispatch spins for the next before sleeping.  QFN's
    // kSpinBeforeSleep is 20 ms for its denser dispatch pattern; the lane's gaps are shorter and a shorter
    // spin frees an idle box's cores sooner.  0 makes the workers sleep at once (the test's arm for the
    // sleep path).
    explicit LanePool(int workers, int spin_ms = 2)
        : n_((size_t) (workers < 1 ? 1 : workers)), spin_(std::chrono::milliseconds(spin_ms < 0 ? 0 : spin_ms)) {
        for (size_t i = 0; i < n_; ++i) th_.emplace_back([this] { run(); });
    }
    ~LanePool() {
        stop_.store(true, std::memory_order_release);
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    LanePool(const LanePool&) = delete;
    LanePool& operator=(const LanePool&) = delete;

    size_t workers() const { return n_; }

    void dispatch(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> g(mu_);
            task_ = std::move(f);
            idle_ = 0;
            terr_ = nullptr;
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return stop_.load(std::memory_order_acquire) || idle_ == n_; });
        if (terr_) std::rethrow_exception(terr_);
    }

private:
    void run() {
        uint64_t last = 0;
        for (;;) {
            // Spin for the next dispatch without the mutex.  The task's visibility comes from the EPOCH, not from
            // a lock this path never takes: the dispatcher writes task_ and release-stores the epoch under mu_
            // (:62-69), and the acquire load below orders that write before task_() - the same ordering :106
            // relies on.  mu_ is only the fallback's wait channel, once the spin deadline passes.
            const auto deadline = std::chrono::steady_clock::now() + spin_;
            uint64_t e;
            for (;;) {
                e = epoch_.load(std::memory_order_acquire);
                if (e != last || stop_.load(std::memory_order_acquire)) break;
                if (std::chrono::steady_clock::now() >= deadline) break;
#if defined(__x86_64__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
            }
            if (e == last) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, last] {
                    return epoch_.load(std::memory_order_acquire) != last || stop_.load(std::memory_order_acquire);
                });
                e = epoch_.load(std::memory_order_acquire);
            }
            if (e == last) return;   // stopping
            last = e;
            try {
                task_();   // the dispatcher's write of task_ happens before its release store of the epoch
                           // this worker acquired, so the read is ordered; no other writer exists until
                           // every worker is back (dispatch waits for idle_)
            } catch (...) {
                std::lock_guard<std::mutex> g(mu_);
                if (!terr_) terr_ = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> g(mu_);
                ++idle_;
            }
            cv_.notify_all();
        }
    }

    const size_t n_;
    const std::chrono::milliseconds spin_;
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> epoch_{0};
    std::function<void()> task_;   // written by dispatch under mu_, read by the workers ordered by the epoch
    size_t idle_ = 0;              // under mu_: how many workers are back from the current dispatch
    std::exception_ptr terr_;      // under mu_: the first exception a task let escape
    std::atomic<bool> stop_{false};
};

}  // namespace nemochonk::moe