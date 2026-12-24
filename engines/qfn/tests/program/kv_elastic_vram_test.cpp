// PLAN-kv-elastic-vram: the resident K/V as the lowest-priority borrower of the elastic pool
// (include/saguaro_qfn/core/kv_elastic_vram.hpp) - the grow / shrink bounds, the longest-active-first order and
// its greedy split, and the rate-limit gate.  Header-only rule, no GPU.
#include "saguaro_qfn/core/kv_elastic_vram.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core::kv_elastic;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}  // namespace

int main() {
    // ---- grow_target: the window grows into the spare, in whole steps, never past the cap ----
    // the shape of the run: --kv-resident 32768 cells resident, a 100K context's spare, a 262144 cap, an 8192 step
    check(grow_target(32768, 100000, 262144, 8192) == 131072, "the spare grows the window by whole steps (100000 -> 12*8192)");
    check(grow_target(32768, 0, 262144, 8192) == 32768, "no spare: the window stays --kv-resident");
    check(grow_target(32768, -1, 262144, 8192) == 32768, "a negative spare (the pool is short) grows nothing");
    check(grow_target(262144, 100000, 262144, 8192) == 262144, "at the cap: no further growth however much is spare");
    check(grow_target(300000, 100000, 262144, 8192) == 300000, "in_use past the cap: the cap clamps, never un-grows");
    check(grow_target(32768, 5000, 262144, 8192) == 32768, "a sub-step spare borrows nothing (whole steps only)");
    check(grow_target(32768, 8192, 262144, 8192) == 40960, "exactly one step of spare grows exactly one step");
    check(grow_target(32768, 1000000, 262144, 8192) == 262144, "a spare past the cap stops at the cap");
    check(grow_target(100, 50, 200, 0) == 150, "step 0 grows by exactly the spare (no stepping)");
    check(grow_target(100, 50, 150, 0) == 150, "the spare exactly reaches the cap");

    // ---- shrink_target: a borrower takes its room back, the window never below --kv-resident ----
    check(shrink_target(100, 50, 30) == 70, "a 30-cell demand shrinks the window by 30");
    check(shrink_target(100, 50, 60) == 50, "a demand past the window's borrow stops at the base (no write-back, no floor breach)");
    check(shrink_target(100, 50, 500) == 50, "a demand past everything stops at the base");
    check(shrink_target(100, 50, 0) == 100, "no demand: the window is untouched");
    check(shrink_target(100, 50, -5) == 100, "a negative demand is no demand");
    check(shrink_target(50, 50, 10) == 50, "at the base already: a demand finds nothing to give");

    // ---- order: the longest ACTIVE conversation first, then the longest idle, id breaking a tie ----
    {
        const std::vector<Conv> convs = {
            {1, 10, 10, false}, {2, 20, 10, true}, {3, 30, 10, true}, {4, 30, 10, false},
        };
        const std::vector<int64_t> o = order(convs);
        check(o.size() == 4 && o[0] == 3 && o[1] == 2 && o[2] == 4 && o[3] == 1,
              "active before idle, longest first, idle longest next");
    }
    {   // a tie on (active, cells) is broken by id, so the order never depends on the slot numbering
        const std::vector<Conv> convs = {{7, 30, 10, true}, {3, 30, 10, true}, {5, 30, 10, false}};
        const std::vector<int64_t> o = order(convs);
        check(o.size() == 3 && o[0] == 3 && o[1] == 7 && o[2] == 5, "the id breaks the tie (3 before 7); the idle one is last");
    }
    {   // an idle conversation longer than every active one still waits behind them
        const std::vector<Conv> convs = {{1, 1000, 10, false}, {2, 5, 5, true}};
        const std::vector<int64_t> o = order(convs);
        check(o.size() == 2 && o[0] == 2 && o[1] == 1, "active beats a longer idle context");
    }
    check(order({}).empty(), "no conversations: no order");

    // ---- distribute: the greedy split of a borrow, longest active first ----
    {
        const std::vector<Conv> convs = {
            {1, 100, 10, false}, {2, 100, 10, true}, {3, 50, 5, true},
        };
        const std::vector<int64_t> d = distribute(convs, 60);
        // order 2, 3, 1: the longest active (2) takes the whole 60 (room 90); 3 and 1 keep what they hold
        check(d.size() == 3 && d[0] == 10 && d[1] == 70 && d[2] == 5, "the longest active conversation is grown first");
    }
    {   // a budget past the total demand: everyone reaches their context, the rest of the budget is unspent
        const std::vector<Conv> convs = {{1, 20, 10, true}, {2, 30, 10, true}};
        const std::vector<int64_t> d = distribute(convs, 100);
        check(d.size() == 2 && d[0] == 20 && d[1] == 30, "a generous budget fills every conversation to its context");
    }
    {   // a conversation already at its context costs nothing; the budget goes to the next
        const std::vector<Conv> convs = {{1, 10, 10, true}, {2, 20, 5, true}};
        const std::vector<int64_t> d = distribute(convs, 10);
        check(d.size() == 2 && d[0] == 10 && d[1] == 15, "a full conversation costs nothing; the borrow goes on");
    }
    {   // the budget runs out mid-way: the rest keep what they hold, longest active first
        const std::vector<Conv> convs = {{1, 100, 10, true}, {2, 100, 10, true}, {3, 100, 10, true}};
        const std::vector<int64_t> d = distribute(convs, 50);
        // order 1, 2, 3 (all active, equal cells, id tie-break): 1 takes 50, 2 and 3 keep 10
        check(d.size() == 3 && d[0] == 60 && d[1] == 10 && d[2] == 10, "the budget spends front-to-back, the tail keeps its hold");
    }
    check(distribute({}, 100).empty(), "no conversations: no split");
    {   // a zero budget changes nothing
        const std::vector<Conv> convs = {{1, 100, 10, true}};
        const std::vector<int64_t> d = distribute(convs, 0);
        check(d.size() == 1 && d[0] == 10, "a zero budget leaves every window as it is");
    }

    // ---- the grow/shrink pair is consistent: a borrow given back lands where it came from ----
    {
        const int64_t in_use = grow_target(32768, 100000, 262144, 8192);   // 131072
        check(shrink_target(in_use, 32768, in_use - 32768) == 32768, "giving the whole borrow back lands on the base");
        check(shrink_target(in_use, 32768, 1) == in_use - 1, "giving one cell back shrinks by one");
    }

    // ---- log_due: the rate-limit gate ----
    {
        const auto t0 = std::chrono::steady_clock::now();
        check(!log_due(t0 + std::chrono::seconds(3), t0, 5), "a change 3 s after the last line is inside the 5 s window");
        check(log_due(t0 + std::chrono::seconds(5), t0, 5), "a change 5 s after the last line prints");
        check(log_due(t0 + std::chrono::seconds(9), t0, 5), "a change 9 s after the last line prints");
        check(!log_due(t0 - std::chrono::seconds(1), t0, 5), "a clock before the last line does not print");
        check(log_due(t0 + std::chrono::seconds(1), t0, 0), "interval 0 logs every change");
        check(log_due(t0 + std::chrono::seconds(1), t0, -1), "a negative interval logs every change");
    }

    std::printf("kv_elastic_vram_test: %d checks passed\n", checks);
    return 0;
}