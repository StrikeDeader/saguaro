// models/nemochonk/moe/moe_lane_split.hpp - the row-split CPU lane's dispatch (QFN's run_split shape,
// nc_model.cpp's moe_start split arm): nw workers claim up chunks, arrive at a barrier, then claim
// down chunks.  This file is the failure shape the split arm must keep (nc-lane-fix-142 step 3):
// the per-worker buffers are allocated inside the try, before the up phase, and the barrier is
// arrived at on every path - a bad_alloc there records werr and still arrives, so the other
// workers never wait forever at sync.arrive_and_wait() (the pool would count the failed worker
// as returned and hang; a spawned thread escaping would terminate).  The spawn arm joins every
// thread it made; a thread that cannot start is taken off the barrier and the others do its chunks.  nc_model.cpp's phases use SplitWorkerState's
// host_rows stage; the tests (tests/lane_split_test.cpp) drive this dispatch directly with
// phases that count, and an allocation that fails in one worker, pooled and spawned.
#pragma once

#include "saguaro/experts/source.hpp"

#include <atomic>
#include <barrier>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace nemochonk::moe {

// One worker's split state: host_rows' stage (worker-local: one expert's bytes stay valid
// across its up and down phases), the last expert loaded, and its rows.
struct SplitWorkerState {
    std::vector<uint8_t> stage;
    int cached_e = -1;
    const uint8_t *up = nullptr, *dn = nullptr;
    saguaro::experts::Batch hold;   // the expert stays in runtime/experts' tiers while its rows are read
};

// Run up(), then the barrier, then down() once per worker (nw workers).  With pool non-null
// the workers are the pool's (LanePool::dispatch runs the callable once per worker and
// rethrows an escaping one - this callable never escapes: every phase is caught into werr,
// the first exception, under emu).  Without a pool, nw-1 threads are spawned and the caller
// runs the callable, then every spawned thread is joined, even on a throw.  werr is the
// caller's (shared with the rest of moe_start's work()); this function does not rethrow it.
// alloc_fails(worker_id) is a test hook that makes the per-worker allocation fail for that
// worker (a real bad_alloc from the resize follows the same catch / barrier path); spawn_fails(w) makes the
// start of spawned thread w (1 .. nw - 1) fail.
template <typename Up, typename Down>
void split_dispatch(int nw, LanePool* pool, std::mutex& emu, std::exception_ptr& werr, size_t ac_n,
                    size_t ad_n, Up&& up, Down&& down, const std::function<bool(int)>& alloc_fails = nullptr,
                    const std::function<bool(int)>& spawn_fails = nullptr) {
    if (nw < 1) nw = 1;
    std::barrier sync{nw};   // every invocation runs both phases, so all reach this
    std::atomic<int> next_id{0};
    auto record = [&] {
        std::lock_guard<std::mutex> g(emu);
        if (!werr) werr = std::current_exception();
    };
    auto worker = [&] {
        const int id = next_id.fetch_add(1);
        SplitWorkerState st;
        std::vector<int8_t> ac;
        std::vector<float> ad;
        bool ready = false;
        try {
            if (alloc_fails && alloc_fails(id)) throw std::bad_alloc();
            ac.resize(ac_n);
            ad.resize(ad_n);
            ready = true;
            up(st, ac, ad);
        } catch (...) {
            record();
        }
        sync.arrive_and_wait();
        if (ready) {
            try {
                down(st, ac, ad);
            } catch (...) {
                record();
            }
        }
    };
    if (pool) {
        pool->dispatch(worker);
        return;
    }
    std::vector<std::thread> spawned;
    try {
        spawned.reserve((size_t) nw - 1);
        for (int w = 1; w < nw; ++w) {
            if (spawn_fails && spawn_fails(w)) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            spawned.emplace_back(worker);
        }
    } catch (...) {   // (fewer workers: the phases hand out chunks, so nothing is left undone and no error is due)
        for (int w = (int) spawned.size() + 1; w < nw; ++w) sync.arrive_and_drop();
    }
    worker();   // (never throws: every phase is caught)
    for (auto& t : spawned)
        if (t.joinable()) t.join();
}

}  // namespace nemochonk::moe
