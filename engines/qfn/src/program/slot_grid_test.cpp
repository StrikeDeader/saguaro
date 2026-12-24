#include "saguaro_qfn/program/slot_grid.hpp"

#include <cstdio>
#include <vector>

// Expected values computed with an independent Python model of the same rule (bucket by distance, oldest + newest).
int main() {
    using namespace strata::program;
    int checks = 0, bad = 0;
    auto eq = [&](const std::vector<int64_t>& a, const std::vector<int64_t>& b, const char* what) {
        ++checks;
        if (a != b) {
            ++bad;
            std::printf("FAIL %s:", what);
            for (int64_t x : a) std::printf(" %lld", (long long) x);
            std::printf("\n");
        }
    };
    constexpr int64_t E = 16384;
    {   // buckets: last `every` tokens = -1, then one per doubling, the last one takes everything further
        const int64_t d[] = {0, 16383, 16384, 32767, 32768, 65536, 600000};
        const int want[] = {-1, -1, 0, 0, 1, 2, 4};
        for (int i = 0; i < 7; ++i) {
            ++checks;
            if (slot_grid_bucket(d[i], E, 6) != want[i]) { ++bad; std::printf("FAIL bucket %lld\n", (long long) d[i]); }
        }
    }
    // a fresh read of a 424K conversation saves 10 points, not one every 16K
    const std::vector<int64_t> fresh = slot_grid_new(0, 424000, E, 6);
    eq(fresh, {16384, 147456, 163840, 278528, 294912, 344064, 360448, 376832, 393216, 409600}, "fresh 424K");
    // the next turn (+23K) reads [424000, 447000): two new points beside the held ones
    const std::vector<int64_t> inc = slot_grid_new(424000, 447000, E, 6, fresh);
    eq(inc, {425984, 442368}, "incremental turn");
    // and at 447000 the slot keeps these (360448 has aged into a bucket whose oldest and newest are others)
    std::vector<int64_t> held = fresh;
    held.insert(held.end(), inc.begin(), inc.end());
    std::vector<int64_t> kept;
    for (size_t i : slot_grid_keep(held, 447000, E, 6)) kept.push_back(held[i]);
    eq(kept, {16384, 163840, 278528, 294912, 344064, 376832, 393216, 409600, 425984, 442368}, "kept at 447K");
    eq(slot_grid_new(0, 16000, E, 6), {}, "shorter than one step: none");
    eq(slot_grid_new(0, 40000, E, 6), {16384, 32768}, "40K");
    // never at or past the end, never non-positive; buckets < 2 or every <= 0: none
    ++checks;
    if (!slot_grid_keep({500000, -1, 0}, 424000, E, 6).empty()) { ++bad; std::printf("FAIL past end\n"); }
    ++checks;
    if (!slot_grid_keep({1, 2}, 100, E, 1).empty() || !slot_grid_keep({1, 2}, 100, 0, 6).empty()) {
        ++bad;
        std::printf("FAIL disabled\n");
    }
    // equal lengths in one bucket keep one of them
    ++checks;
    if (slot_grid_keep({163840, 163840}, 424000, E, 6).size() != 1) { ++bad; std::printf("FAIL duplicates\n"); }
    {   // Q11 (SAGUARO_CKPT_SPREAD): the spread rule's saves - the multiples of `every` that hold a target.
        // With the default 32,768 = 2 steps every second grid point is a target point; a fresh read saves them.
        const std::vector<int64_t> fresh = spread_grid_new(0, 200000, E, 32768);
        eq(fresh, {32768, 65536, 98304, 131072, 163840, 196608}, "spread saves: one every 32,768, none past the end");
        // a turn that crosses no target point adds nothing; one that reaches the next target point saves it
        const std::vector<int64_t> inc = spread_grid_new(200000, 223000, E, 32768, fresh);
        eq(inc, {}, "spread saves: a short turn between two target points adds none");
        const std::vector<int64_t> inc2 = spread_grid_new(200000, 240000, E, 32768, fresh);
        eq(inc2, {229376}, "spread saves: the turn that reaches the next target point saves it");
        // a spacing that is not a multiple of `every` still puts one point in every spacing window: the window
        // [p, p + every) holding a multiple of 40,000 is saved
        const std::vector<int64_t> odd = spread_grid_new(0, 170000, E, 40000);
        for (int64_t t = 40000; t < 170000; t += 40000) {
            ++checks;
            bool holds = false;
            for (const int64_t p : odd)
                if (p <= t && t < p + E) holds = true;
            if (!holds) { ++bad; std::printf("FAIL spread: target %lld falls between saves\n", (long long) t); }
        }
        eq(spread_grid_new(0, 40000, E, 0), {}, "spacing 0 (the rule off): none");
        eq(spread_grid_new(0, 16000, E, 32768), {}, "shorter than the first target: none");
        eq(spread_grid_new(32768, 100000, E, 32768, {65536}), {98304}, "a held point is not offered twice");
    }
    {   // PLAN-turn3-reasoning-prefix: both knobs off - the fresh ones and the single deepest old candidate.
        // The 3-turn case: the slot holds t1's end-of-prompt checkpoint (144), the admission reads t2 and saves
        // its own (253): both are kept, so t3 can resume at 144 when its re-render diverges below 253.
        auto i64 = [](const std::vector<size_t>& v) { return std::vector<int64_t>(v.begin(), v.end()); };
        eq(i64(slot_grid_settle_off({144, 253}, 1)), {0, 1}, "settle off: the old point and the new one");
        // three old candidates and one fresh: the deepest old (200) is kept beside the fresh one (300)
        eq(i64(slot_grid_settle_off({100, 144, 200, 300}, 3)), {2, 3}, "settle off: the deepest old, the fresh");
        // no old candidates: only the fresh ones; no fresh ones: only the deepest old; nothing: nothing
        eq(i64(slot_grid_settle_off({300}, 0)), {0}, "settle off: fresh only");
        eq(i64(slot_grid_settle_off({144}, 1)), {0}, "settle off: old only");
        eq(i64(slot_grid_settle_off({}, 0)), {}, "settle off: empty");
        // an old candidate at the same depth as a shallower one keeps the first seen (ties do not duplicate)
        eq(i64(slot_grid_settle_off({144, 144, 253}, 2)), {0, 2}, "settle off: equal lengths keep one");
    }
    {   // the same rule at the solo path's hand-off (both knobs off): beside this turn's checkpoint (best) the slot
        // gets the deepest of the conversation's points at or below where the read began, shallower than best.
        // The 3-turn case restored from disk: the file held t1's point (13162), t2's read saved 13573 - both go in.
        auto one = [&](ptrdiff_t got, ptrdiff_t want, const char* what) {
            ++checks;
            if (got != want) { ++bad; std::printf("FAIL %s: %td, want %td\n", what, got, want); }
        };
        one(handoff_old_point({13162}, 13573), 0, "hand-off: t1's point beside t2's");
        one(handoff_old_point({100, 13162, 9000}, 13573), 1, "hand-off: the deepest old point");
        one(handoff_old_point({13573}, 13573), -1, "hand-off: best itself is not copied twice");
        one(handoff_old_point({}, 13573), -1, "hand-off: nothing below the read: none");
        one(handoff_old_point({0, 500}, 400), -1, "hand-off: empty or deeper than best: none");
    }
    if (bad) return 1;
    std::printf("slot_grid_test OK (%d checks)\n", checks);
}
