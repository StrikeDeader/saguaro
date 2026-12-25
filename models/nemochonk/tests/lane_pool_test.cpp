// models/nemochonk/tests/lane_pool_test.cpp - the lane's persistent workers off card (job 141,
// PLAN-speed-single-card-141 step 3): moe_lane_pool.hpp's dispatch protocol on its own - every worker runs
// the callable once per dispatch and dispatch returns when all are back; the callable's own fetch_add claim
// loop (the lane's shape in moe_start) sees every item exactly once and the sums are the serial ones; an
// exception escaping the callable rethrows from dispatch and the pool serves the next dispatch; the sleep
// arm (spin_ms 0) wakes every worker without losing or double-running a dispatch; and the model's lifecycle
// (made at the first lane dispatch, destroyed between steps) runs clean.  No card, no GPU.
#include "nemochonk/moe/moe_lane_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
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
}  // namespace

int main() {
    // the worker count is what was asked for (and at least one)
    {
        nemochonk::moe::LanePool p(4);
        check(p.workers() == 4, "the pool reports its workers");
        nemochonk::moe::LanePool q(0);
        check(q.workers() == 1, "a zero-worker pool still runs one");
    }
    // every worker runs the dispatch once, and dispatch returns when all are back
    {
        nemochonk::moe::LanePool p(4);
        std::atomic<int> runs{0};
        p.dispatch([&] { runs.fetch_add(1); });
        check(runs.load() == 4, "every worker ran the dispatch once");
    }
    // the lane's claim shape: N items over the workers, each claimed exactly once per dispatch, 50 dispatches
    {
        nemochonk::moe::LanePool p(8);
        const int N = 1000;
        std::atomic<size_t> next{0};
        std::vector<int> seen((size_t) N, 0);
        std::atomic<long long> sum{0};
        const long long per = (long long) N * (N - 1) / 2;
        for (int d = 1; d <= 50; ++d) {
            next.store(0);
            p.dispatch([&] {
                for (size_t i; (i = next.fetch_add(1)) < (size_t) N;) {
                    seen[i] += 1;
                    sum.fetch_add((long long) (int) i);
                }
            });
            check(sum.load() == (long long) d * per, "the claim loop's sum is the serial one");
        }
        bool all = true;
        for (int i = 0; i < N; ++i) all &= seen[(size_t) i] == 50;
        check(all, "every item was claimed exactly once per dispatch");
    }
    // an escaping exception rethrows from dispatch, and the pool serves the dispatch after it
    {
        nemochonk::moe::LanePool p(4);
        bool threw = false;
        try {
            p.dispatch([] { throw std::runtime_error("lane"); });
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "an escaping exception rethrows from dispatch");
        std::atomic<int> runs{0};
        p.dispatch([&] { runs.fetch_add(1); });
        check(runs.load() == 4, "the pool serves the dispatch after a throwing one");
    }
    // the sleep arm: spin_ms 0, the workers park between dispatches and wake for every one of them
    {
        nemochonk::moe::LanePool p(6, 0);
        std::atomic<int> runs{0};
        for (int d = 1; d <= 20; ++d) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));   // long enough for the workers to park
            p.dispatch([&] { runs.fetch_add(1); });
            check(runs.load() == d * 6, "the sleep arm wakes every worker");
        }
    }
    // the model's lifecycle: made at the first lane dispatch, a dispatch per layer, destroyed between steps
    {
        std::unique_ptr<nemochonk::moe::LanePool> pool;
        for (int step = 0; step < 5; ++step) {
            if (!pool) pool = std::make_unique<nemochonk::moe::LanePool>(4);
            std::atomic<int> runs{0};
            pool->dispatch([&] { runs.fetch_add(1); });
            check(runs.load() == 4, "the per-step dispatch");
            pool.reset();
        }
    }
    if (fails != 0) {
        std::fprintf(stderr, "lane_pool_test: %d of %d checks failed\n", fails, checks);
        return 1;
    }
    std::printf("lane_pool_test: %d checks ok\n", checks);
    return 0;
}