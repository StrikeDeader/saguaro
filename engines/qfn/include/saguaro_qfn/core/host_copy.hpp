// include/saguaro_qfn/core/host_copy.hpp - the threaded host memcpy the conversation snapshot copies run (X3, 12-03).
//
// Moved out of src/core/conversation_snapshot.cpp (host_copy_threaded) unchanged, so a tool can reproduce the
// park/restore host copy off the engine (bench/micro/park_copy_bench.cpp) and a CPU test can run the worker without
// a device.  CUDA-free and GPU-free on purpose: a job whose ends are not host memory never reaches this (the
// caller checks first); these threads only run std::memcpy.
#pragma once

#include "saguaro_qfn/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core::conversation_detail {

struct CopyJob {
    void* dst;
    const void* src;
    size_t n;
};

/// One memcpy runs at one core's memory speed, so a bulk host copy runs its jobs on threads (X3: the 11-19
/// park-stall worker, verbatim).  Threads take whole jobs through `next`; a thread that runs out of jobs is done,
/// and the caller keeps beating (watchdog, #2049) while they run.  `wake_on_done`: the last job to land wakes the
/// caller (SAGUARO_PARK_FAST's shape); false: the caller wakes on its own 20 ms ticks.  Returns once every job has
/// been copied and every thread joined.
inline void memcpy_jobs_on_threads(const std::vector<CopyJob>& jobs, int nt, bool wake_on_done) {
    constexpr size_t kStep = (size_t) 1 << 20;   // (#2049: a beat per MiB that lands, as copy_checkpoint_beating)
    std::atomic<size_t> next{0}, done{0}, moved{0};
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> th;
    for (int t = 0; t < (wake_on_done ? std::min<int>(nt, (int) jobs.size()) : nt); ++t)
        th.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
                const CopyJob& j = jobs[i];
                for (size_t o = 0; o < j.n; o += kStep) {
                    const size_t m = std::min(kStep, j.n - o);
                    std::memcpy(static_cast<uint8_t*>(j.dst) + o, static_cast<const uint8_t*>(j.src) + o, m);
                    moved.fetch_add(m, std::memory_order_relaxed);
                }
                if (done.fetch_add(1) + 1 == jobs.size() && wake_on_done) {
                    std::lock_guard<std::mutex> g(mu);
                    cv.notify_all();
                }
            }
        });
    size_t seen = 0;
    while (done.load() < jobs.size()) {
        if (wake_on_done) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return done.load() >= jobs.size(); });
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (const size_t d = moved.load(std::memory_order_relaxed); d != seen) { seen = d; core::progress_beat(); }
    }
    for (auto& x : th) x.join();
    core::progress_beat();
}

/// X3 (SAGUARO_RESTORE_BATCH): the same copy on a PERSISTENT pool of copy threads.  One threaded call spawns and
/// joins its threads; a 2.5 GB restore is many calls (per K/V part today, per layer with the batch), and at
/// tens of microseconds each spawn the restores pay it again every request.  The pool's threads are created on
/// first use, kept (leaked on purpose like the copy-handle pool), and each call hands them a job vector to work
/// through the same way.  Never CUDA.  Concurrent callers: one holds the pool, the other copies on fresh threads
/// (memcpy_jobs_on_threads) rather than queueing - the two shapes move the same bytes.
struct CopyThreadPool {
    std::mutex mu;
    std::condition_variable work, done;
    std::vector<std::thread> workers;
    std::vector<CopyJob> jobs;                 // the current batch (stable while the workers run)
    size_t generation = 0;                     // raised per batch; a worker's seen value lags it
    size_t active = 0;                         // workers expected to report for this batch
    std::atomic<size_t> next{0}, moved{0};
    size_t finished = 0;                       // workers done with this batch (under mu)
    bool busy = false;                         // a caller holds the pool
};
inline CopyThreadPool& copy_thread_pool() {
    static CopyThreadPool* p = new CopyThreadPool;   // (leaked: workers outlive the statics)
    return *p;
}
inline long copy_pool_threads() {   // (review nit: workers.size() is only stable under mu - a caller may be growing
    CopyThreadPool& P = copy_thread_pool();   //  the pool on another thread right now)
    std::lock_guard<std::mutex> g(P.mu);
    return (long) P.workers.size();
}

/// How the pool's worker sees one batch: the 1 MiB beats (watchdog) identical to the spawned shape.
inline void pool_worker_body(CopyThreadPool& P) {
    constexpr size_t kStep = (size_t) 1 << 20;
    for (size_t i; (i = P.next.fetch_add(1)) < P.jobs.size();) {
        const CopyJob& j = P.jobs[i];
        for (size_t o = 0; o < j.n; o += kStep) {
            const size_t m = std::min(kStep, j.n - o);
            std::memcpy(static_cast<uint8_t*>(j.dst) + o, static_cast<const uint8_t*>(j.src) + o, m);
            P.moved.fetch_add(m, std::memory_order_relaxed);
        }
    }
}

inline void memcpy_jobs_pooled(const std::vector<CopyJob>& jobs, int nt) {
    if (jobs.empty()) return;
    CopyThreadPool& P = copy_thread_pool();
    std::unique_lock<std::mutex> lk(P.mu);
    if (nt < 1) nt = 1;
    if (P.busy) {   // (a second threaded copy at once: fresh threads, no queueing)
        lk.unlock();
        memcpy_jobs_on_threads(jobs, nt, true);
        return;
    }
    P.busy = true;
    try {
    while ((int) P.workers.size() < nt)
        P.workers.emplace_back([&P] {
            size_t seen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> wl(P.mu);
                    P.work.wait(wl, [&] { return P.generation != seen; });
                    seen = P.generation;
                }
                pool_worker_body(P);
                std::lock_guard<std::mutex> gl(P.mu);
                if (++P.finished == P.active) P.done.notify_all();
            }
        });
    P.jobs = jobs;
    P.next.store(0);
    P.moved.store(0);
    P.finished = 0;
    P.active = P.workers.size();
    ++P.generation;
    P.work.notify_all();
    // the caller beats while the batch runs (watchdog, #2049): same shape as the spawned worker's poll
    size_t seen = 0;
    while (P.finished < P.active) {
        if (P.done.wait_for(lk, std::chrono::milliseconds(20), [&] { return P.finished >= P.active; })) break;
        if (const size_t d = P.moved.load(std::memory_order_relaxed); d != seen) { seen = d; core::progress_beat(); }
    }
    P.jobs.clear();
    P.busy = false;
    core::progress_beat();
    } catch (...) {   // (a thread this process cannot create, or a throwing beat/wait: the pool must not stay
                      //  claimed - but only a caller that holds no running batch may hand it on.  finished ==
                      //  active means every worker has reported (or none was ever woken), so nobody can still
                      //  read P.jobs: release it.  Mid-batch (the only way to a still-running worker here) the
                      //  pool stays claimed - a fresh caller would overwrite the job vector under their memcpys;
                      //  later copies take the fresh-thread path instead (OOM-class territory either way)
        if (P.finished == P.active) {
            P.jobs.clear();
            P.busy = false;
        }
        throw;
    }
}

} // namespace strata::core::conversation_detail
