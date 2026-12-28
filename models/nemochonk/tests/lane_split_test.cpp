// models/nemochonk/tests/lane_split_test.cpp - the row-split dispatch's failure shape off card
// (nc-lane-fix-142 step 3, moe_lane_split.hpp): nw workers claim up chunks, arrive at a barrier,
// then claim down chunks.  An allocation that fails in one worker before the barrier must reach
// the caller as werr - no hang, no terminate - with the pool and spawned, and the pool must
// serve the dispatch after it.  Every dispatch runs under a watchdog: a hang fails the test
// (and exits at once) instead of waiting out the suite.  No card, no GPU.
#include "nemochonk/moe/moe_lane_pool.hpp"
#include "nemochonk/moe/moe_lane_split.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
int fails = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

const int kN = 100;   // chunks per phase

// Run f under a 10 s watchdog: returns true if it finished, and sets done; a hang prints and
// _Exits (joining the hung threads would hang too).
template <typename F>
bool watched(F&& f, const char* what) {
    std::atomic<bool> done{false};
    std::thread t([&] {
        f();
        done.store(true);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!done.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!done.load()) {
        std::fprintf(stderr, "FAIL: %s hung (10 s watchdog)\n", what);
        std::fflush(stderr);
        std::_Exit(1);
    }
    t.join();
    return true;
}

// Claim all kN items of a phase, exactly once each (the lane's fetch_add shape), and count the
// phase's worker invocations.
struct Claim {
    std::atomic<size_t> next{0};
    std::atomic<int> calls{0};
    std::atomic<int> seen_sum{0};
    void run() {
        calls.fetch_add(1);
        for (size_t i; (i = next.fetch_add(1)) < (size_t) kN;) seen_sum.fetch_add((int) i);
    }
    bool complete() const { return seen_sum.load() == kN * (kN - 1) / 2; }
};

template <typename Phases>
void run_case(const char* what, int nw, nemochonk::moe::LanePool* pool, Phases phases,
              const std::function<bool(int)>& alloc_fails, size_t ac_n, std::exception_ptr& werr,
              std::mutex& emu) {
    watched(
        [&] {
            nemochonk::moe::split_dispatch(nw, pool, emu, werr, ac_n, 64, phases.first, phases.second, alloc_fails);
        },
        what);
}

bool is_bad_alloc(std::exception_ptr e) {
    if (!e) return false;
    try {
        std::rethrow_exception(e);
    } catch (const std::bad_alloc&) {
        return true;
    } catch (...) {
        return false;
    }
}
bool is_runtime(std::exception_ptr e) {
    if (!e) return false;
    try {
        std::rethrow_exception(e);
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

int main() {
    using namespace nemochonk::moe;
    // ---- no failure, spawned and pooled: every chunk claimed once per phase, every worker runs
    for (int arm = 0; arm < 2; ++arm) {
        LanePool pool(4);
        Claim up, down;
        std::mutex emu;
        std::exception_ptr werr;
        run_case(arm ? "pooled, no failure" : "spawned, no failure", 4, arm ? &pool : nullptr,
                 std::pair{ [&up](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                            [&down](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down.run(); } },
                 nullptr, 32, werr, emu);
        check(!werr, arm ? "pooled, no failure: no error" : "spawned, no failure: no error");
        check(up.complete() && down.complete(), arm ? "pooled, no failure: every chunk once per phase"
                                                    : "spawned, no failure: every chunk once per phase");
        check(up.calls.load() == 4 && down.calls.load() == 4, "no failure: every worker runs both phases");
    }
    // ---- one worker's allocation fails before the barrier, pooled and spawned: werr reaches
    // the caller, the other workers still claim everything and the dispatch returns
    for (int arm = 0; arm < 2; ++arm) {
        LanePool pool(4);
        Claim up, down;
        std::mutex emu;
        std::exception_ptr werr;
        run_case(arm ? "pooled, one allocation fails" : "spawned, one allocation fails", 4, arm ? &pool : nullptr,
                 std::pair{ [&up](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                            [&down](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down.run(); } },
                 [](int id) { return id == 0; }, 32, werr, emu);
        check(is_bad_alloc(werr), arm ? "pooled, one allocation fails: bad_alloc reaches the caller"
                                      : "spawned, one allocation fails: bad_alloc reaches the caller");
        check(up.complete() && down.complete(), "one allocation fails: the other workers claim everything");
        check(up.calls.load() == 3 && down.calls.load() == 3, "one allocation fails: the failed worker runs neither phase");
        if (arm) {   // the pool serves the dispatch after the failing one
            Claim up2, down2;
            std::mutex emu2;
            std::exception_ptr werr2;
            run_case("pooled, dispatch after an allocation failure", 4, &pool,
                     std::pair{ [&up2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up2.run(); },
                                [&down2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down2.run(); } },
                     nullptr, 32, werr2, emu2);
            check(!werr2 && up2.complete() && down2.complete(), "pooled: the dispatch after a failure is clean");
        }
    }
    // ---- a real bad_alloc in every worker (a resize that cannot succeed), pooled and spawned
    for (int arm = 0; arm < 2; ++arm) {
        LanePool pool(4);
        Claim up, down;
        std::mutex emu;
        std::exception_ptr werr;
        run_case(arm ? "pooled, real bad_alloc" : "spawned, real bad_alloc", 4, arm ? &pool : nullptr,
                 std::pair{ [&up](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                            [&down](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down.run(); } },
                 nullptr, (size_t)-1 / 8, werr, emu);
        check(werr != nullptr, arm ? "pooled, real bad_alloc: an error reaches the caller"
                                   : "spawned, real bad_alloc: an error reaches the caller");
        check(up.calls.load() == 0 && down.calls.load() == 0, "real bad_alloc: no phase runs");
        if (arm) {
            Claim up2, down2;
            std::mutex emu2;
            std::exception_ptr werr2;
            run_case("pooled, dispatch after a real bad_alloc", 4, &pool,
                     std::pair{ [&up2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up2.run(); },
                                [&down2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down2.run(); } },
                     nullptr, 32, werr2, emu2);
            check(!werr2 && up2.complete() && down2.complete(), "pooled: the dispatch after a real bad_alloc is clean");
        }
    }
    // ---- an exception in the down phase reaches the caller, pooled and spawned
    for (int arm = 0; arm < 2; ++arm) {
        LanePool pool(4);
        Claim up;
        std::mutex emu;
        std::exception_ptr werr;
        run_case(arm ? "pooled, down phase throws" : "spawned, down phase throws", 4, arm ? &pool : nullptr,
                 std::pair{ [&up](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                            [](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) {
                                throw std::runtime_error("down");
                            } },
                 nullptr, 32, werr, emu);
        check(is_runtime(werr), arm ? "pooled, down phase throws: error reaches the caller"
                                    : "spawned, down phase throws: error reaches the caller");
        check(up.complete(), "down phase throws: the up phase completed");
    }
    // ---- a thread that cannot start: the others do all of the work, nobody waits at the barrier for it
    for (int bad = 1; bad < 4; ++bad) {
        Claim up, down;
        std::mutex emu;
        std::exception_ptr werr;
        watched(
            [&] {
                nemochonk::moe::split_dispatch(
                    4, nullptr, emu, werr, 32, 32,
                    [&](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                    [&](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) {
                        check(up.complete(), "a failed start: the up phase is over before the down phase");
                        down.run();
                    },
                    nullptr, [&](int w) { return w == bad; });
            },
            "spawned, a thread that cannot start");
        check(!werr && up.complete() && down.complete(), "a failed start: all chunks done, no error");
        check(up.calls.load() == bad && down.calls.load() == bad, "a failed start: the threads before it and the caller ran");
    }
    // ---- one worker, spawned and pooled
    {
        Claim up, down;
        std::mutex emu;
        std::exception_ptr werr;
        run_case("spawned, one worker", 1, nullptr,
                 std::pair{ [&up](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up.run(); },
                            [&down](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down.run(); } },
                 nullptr, 32, werr, emu);
        check(!werr && up.complete() && down.complete(), "spawned, one worker: clean");
        LanePool pool(1);
        Claim up2, down2;
        std::mutex emu2;
        std::exception_ptr werr2;
        run_case("pooled, one worker", 1, &pool,
                 std::pair{ [&up2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { up2.run(); },
                            [&down2](SplitWorkerState&, std::vector<int8_t>&, std::vector<float>&) { down2.run(); } },
                 nullptr, 32, werr2, emu2);
        check(!werr2 && up2.complete() && down2.complete(), "pooled, one worker: clean");
    }
    if (fails != 0) {
        std::fprintf(stderr, "lane_split_test: %d of %d checks failed\n", fails, checks);
        return 1;
    }
    std::printf("lane_split_test: %d checks ok\n", checks);
    return 0;
}
