// include/saguaro_qfn/exec/stage_serve.hpp - the stage serve threads that lived in generate.cpp's anonymous namespace
// (P4 item 1's seventeenth unit, PLAN-p4-unit-17: the map's M12 leaf, R16 - StageServe, the CPU-lane serve thread
// (pool, vers[], drives[], cores, the worker threads), and StagePools, the stages sharing the engine's pool, with
// the spin_pause only they call).
//
// Moved from engines/qfn/src/program/generate.cpp; generate.cpp includes this and calls through.  The map's "Device:
// none (the 2 dev lines are comments)" holds for the moved code - no device call in it - but the header is not
// CPU-only like unit 9's: the loop serves the verifiers' doorbells, so it needs strata::core::Verifier whole, and
// verify.hpp reaches <cuda_runtime.h> (the strata_mem coupling REPORT-p4-unit-12 names).  The unit therefore joins
// the GPU gate beside strata_mem (engines/qfn/CMakeLists.txt), and the Metal build seats the file under
// metal_compat (metal/CMakeLists.txt's host-source list, the unit-8/9/12 seat).
//
// The two types are templates over the Drive they serve.  Drive is generate.cpp's file-local type and stays there
// (the map: "the Drive/SplitDrive they serve stay (R14/R15 - qwen4-ep-build's territory)"), so - as unit 13's
// SplitSearchState carries the GpuStage barrier's reach-through - the type parameterises what the moved code holds
// (drives), and generate.cpp instantiates it where Drive is complete.  One seam the move forces beyond the
// parameter: the loop served the doorbells with &drive_pool_stage directly, and drive_pool_stage stays in
// generate.cpp (the map's R15) - the loop now calls the serve_fn member, which main sets to &drive_pool_stage
// before start(): the same function pointer, bound at the same point of the sequence.  The bodies, the members'
// order and the comments are the moved ones, verbatim (REPORT-p4-unit-17.md lists every rewritten line).
#pragma once

#include "saguaro_qfn/core/verify.hpp"         // strata::core::Verifier (vers, working/busy, the loop's serving), PoolMultiFn (serve_fn)
#include "saguaro_qfn/kernels/cpu/pool.hpp"    // strata::kernels::cpu::ExpertPool (pool, StagePools::shared), pin_current_thread (the loop)
#include "saguaro_qfn/platform/aux_cpus.hpp"   // strata::aux_cpus::note_owned_thread (the loop)
#include "saguaro_qfn/program/stage_cores.hpp" // strata::program::StageCores (cores)

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>   // _mm_pause (spin_pause - generate.cpp's own guard, verbatim)
#endif

#include <atomic>             // std::atomic (stop/serving/waiting, StagePools' counters)
#include <chrono>             // std::chrono (kSpin, Clock, the 50 ms wait)
#include <condition_variable> // std::condition_variable (cv)
#include <cstddef>            // size_t (the loop's index)
#include <cstdint>            // int64_t (StagePools' counters)
#include <exception>          // std::exception (the loop's pool-build catch)
#include <memory>             // std::unique_ptr (pool, drives)
#include <mutex>              // std::mutex (mu)
#include <string>             // std::string (pool_err)
#include <thread>             // std::thread (th, this_thread)
#include <vector>             // std::vector (vers, drives, stages)

namespace strata::exec {

// StageServe's clock.  generate.cpp keeps its own `using Clock` for the rest of the file (the timer helpers at
// its cpu_ms accumulators); this is the moved type's, so the struct body stays verbatim.
using Clock = std::chrono::steady_clock;

/// SAGUARO_STAGE_SERVE=1: a layer-split stage's expert pool, a Drive per verifier of the stage (the plan sink, cache and
/// PCIe share set once), and a thread pinned on the stage GPU's NUMA node that builds the pool there and serves the
/// stage's windows: the pipelined batch windows (`serving`) and the run() and pipelined windows handed to it
/// (Verifier::set_external_server).  Between windows it spins for kSpin, then sleeps until `wake` (a launch).
inline void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

template <class Drive> struct StagePools;
template <class Drive>
struct StageServe {
    static constexpr std::chrono::milliseconds kSpin{20};
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::core::Verifier*> vers;    ///< [0]: the stage's verifier (batch windows); [1]: --pipeline-windows' odd
    std::vector<std::unique_ptr<Drive>> drives;   ///< one per verifier
    strata::core::PoolMultiFn serve_fn = nullptr;   ///< the doorbell server: generate.cpp's drive_pool_stage (the map's R15 stays), set by main before start()
    strata::program::StageCores cores;
    bool host_works = true;
    int tasks = 0;
    std::atomic<bool> stop{false}, serving{false}, waiting{false};
    bool ready = false;
    std::string pool_err;
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;

    void start() {
        th = std::thread([this] { loop(); });
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready; });
    }
    void wake() {
        std::atomic_thread_fence(std::memory_order_seq_cst);   // pairs with loop()'s: one side sees the other
        if (waiting.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
    }
    StagePools<Drive>* group = nullptr;   ///< the stages that share the engine's pool (null: =split, each its own)
    /// A window of this stage is in flight (served by its thread or not).
    bool working() const {
        for (const strata::core::Verifier* v : vers)
            if (v->batch_busy() || v->external_busy()) return true;
        return false;
    }
    bool busy() const {
        for (const strata::core::Verifier* v : vers)
            if ((serving.load(std::memory_order_acquire) && v->batch_busy()) || v->external_busy()) return true;
        return false;
    }
    void loop() {
        strata::aux_cpus::note_owned_thread();   // --aux-cpus never moves it
        if (cores.service >= 0) (void) strata::kernels::cpu::pin_current_thread(cores.service);
        try {   // built here, so its scratch is first touched on this node
            pool = std::make_unique<strata::kernels::cpu::ExpertPool>(cores.workers, host_works, tasks);
            for (auto& d : drives) d->d.pool = pool.get();
        } catch (const std::exception& x) {
            pool_err = x.what();
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            ready = true;
        }
        cv.notify_all();
        Clock::time_point busy_at = Clock::now();
        while (!stop.load(std::memory_order_acquire)) {
            bool any = false, waits = true;
            for (size_t i = 0; i < vers.size(); ++i) {
                strata::core::Verifier& v = *vers[i];
                if (serving.load(std::memory_order_acquire) && v.batch_busy()) {
                    waits = v.batch_serve(serve_fn, drives[i].get()) == 0 && waits;
                    any = true;
                }
                if (v.external_busy()) {
                    waits = v.serve_external(serve_fn, drives[i].get()) == 0 && waits;
                    any = true;
                }
            }
            if (any) {
                // waiting for a ring: pause, so a worker on the other hardware thread of this core keeps its cycles
                if (waits) spin_pause();
                busy_at = Clock::now();
                continue;
            }
            if (Clock::now() - busy_at < kSpin) {
                std::this_thread::yield();
                continue;
            }
            std::unique_lock<std::mutex> lk(mu);
            waiting.store(true, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return stop.load(std::memory_order_acquire) || busy(); });
            waiting.store(false, std::memory_order_relaxed);
        }
        pool.reset();
    }
    ~StageServe() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

/// SAGUARO_STAGE_SERVE=1: the CPU workers follow the work.  The expert kernels are compute-bound on an AVX-only CPU
/// (~1.2 GB/s a thread; local memory buys nothing), so a stage working alone - one conversation, its stages one after
/// another - takes the engine's whole pool; with another stage's window in flight each stage keeps its own pool.
template <class Drive>
struct StagePools {
    std::vector<StageServe<Drive>*> stages;
    strata::kernels::cpu::ExpertPool* shared = nullptr;
    std::atomic<int64_t> shared_layers{0}, own_layers{0};
    /// when a stage last saw another one working (steady ns): the engine's pool waits until the stage pools' workers
    /// have stopped spinning (ExpertPool::kSpinBeforeSleep), so the two never spin on one core
    std::atomic<int64_t> together_ns{0};
    std::atomic<int64_t> shared_ns{0};   ///< when the engine's pool last ran a stage's layer
};

}  // namespace strata::exec
