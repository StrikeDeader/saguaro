// idle_reclaim.hpp: qe1 - when an idle --batch slot gives its VRAM back under pressure (SAGUARO_ELASTIC_IDLE_FAST_S).
// The last section is the qe1 x qe4 shape: the VRAM give-way's park bar (SAGUARO_VRAM_GIVEWAY_PARK_S) at 0.
#include "saguaro_qfn/program/idle_reclaim.hpp"
#include "saguaro_qfn/program/slot_idle.hpp"

#include <cstdio>

using strata::program::IdleVerdict;
using strata::program::SlotIdleSeen;
using strata::program::cache_short;
using strata::program::idle_reclaim;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the cache's hold level: short under 90% of its slots (QEngine's bar)
    CHECK(cache_short(899, 1000));             // 89.9%: short
    CHECK(!cache_short(900, 1000));            // 90%: not short
    CHECK(cache_short(0, 1000));               // every slot given: short
    CHECK(!cache_short(1000, 1000));           // whole: not short
    CHECK(!cache_short(1200, 1000));           // past full (a lending cache): not short
    CHECK(!cache_short(10, 0));                // no cache: nothing to be short of
    CHECK(!cache_short(-1, 1000));             // a negative hold counts as nothing, not as pressure
    CHECK(cache_short(94, 100, 95));           // the bar moves with its argument
    CHECK(!cache_short(95, 100, 95));

    // the decision, the live shapes: the timer 300 s (the T4 setups run 300), the fast wait 2 s
    const double timer = 300.0, fast = 2.0;
    // the moving conversation never gives way - pressure, decoding beside it, a long stretch: nothing
    CHECK(idle_reclaim(1000.0, true, true, true, fast, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(1000.0, true, false, false, fast, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(301.0, true, true, true, fast, timer) == IdleVerdict::None);
    // pressure + another conversation decoding: the fast wait, at and past it
    CHECK(idle_reclaim(2.0, false, true, true, fast, timer) == IdleVerdict::Fast);
    CHECK(idle_reclaim(5.0, false, true, true, fast, timer) == IdleVerdict::Fast);
    CHECK(idle_reclaim(1.9, false, true, true, fast, timer) == IdleVerdict::None);   // not yet
    // no pressure (the cache whole): the fast wait never fires, however long the stretch
    CHECK(idle_reclaim(299.0, false, true, false, fast, timer) == IdleVerdict::None);
    // nobody else decoding: the fast wait never fires either
    CHECK(idle_reclaim(10.0, false, false, true, fast, timer) == IdleVerdict::None);
    // the timer, as before the policy: at and past it, with or without pressure
    CHECK(idle_reclaim(300.0, false, false, false, fast, timer) == IdleVerdict::Timer);
    CHECK(idle_reclaim(300.0, false, true, true, fast, timer) == IdleVerdict::Timer);
    CHECK(idle_reclaim(299.9, false, true, true, fast, timer) == IdleVerdict::Fast);
    // the fast wait off (SAGUARO_ELASTIC_IDLE_FAST_S=0, or below): the timer alone
    CHECK(idle_reclaim(10.0, false, true, true, 0.0, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(-1.0, false, true, true, 0.0, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(301.0, false, true, true, -2.0, timer) == IdleVerdict::Timer);
    // the default timer's shape (120 s, the engine's default)
    CHECK(idle_reclaim(119.0, false, true, true, fast, 120.0) == IdleVerdict::Fast);
    CHECK(idle_reclaim(120.0, false, false, false, fast, 120.0) == IdleVerdict::Timer);

    // qe1 x qe4: the VRAM give-way's park bar (SAGUARO_VRAM_GIVEWAY_PARK_S, the bar eidle_tick drops to while a
    // card is under its trigger with its cache at its floor).  At 0 the bar passes at idle 0 - so the engine skips
    // the first tick of a kept stretch (generate.cpp's eidle_tick: `if (!cont) continue;`) and a kept slot parks
    // on the tick after one more 500 ms of continuity, never on its first sighting
    CHECK(idle_reclaim(0.0, false, false, false, 0.0, 0.0) == IdleVerdict::Timer);   // (a 0 bar passes at idle 0: why the first tick is skipped)
    {
        SlotIdleSeen<int> seen;   // one kept slot, the loop's own shape tick by tick
        auto tick = [&](int now) -> IdleVerdict {
            if (!seen.see(now, true, 7, 10)) return IdleVerdict::None;   // (the first tick of a kept stretch: not idle yet)
            const double idle_s = (now - seen.since) / 1000.0;
            return idle_reclaim(idle_s, false, false, false, 0.0, 0.0);   // (the bar: 0 under the give-way's pressure)
        };
        CHECK(tick(1000) == IdleVerdict::None);    // the first sighting: skipped, however low the bar
        CHECK(seen.since == 1000);
        CHECK(tick(1500) == IdleVerdict::Timer);   // one 500 ms tick on: the stretch goes on, 0.5 s >= the 0 bar
        CHECK(!seen.see(2000, false, 7, 10));      // the slot stops being kept (dropped, reading, queued): no stretch
        CHECK(tick(2500) == IdleVerdict::None);    // kept again: a new stretch, its first tick skipped
        CHECK(tick(3000) == IdleVerdict::Timer);   // and one 500 ms tick on: parked
    }
    if (fails == 0) std::printf("idle_reclaim_test: all passed\n");
    return fails == 0 ? 0 : 1;
}