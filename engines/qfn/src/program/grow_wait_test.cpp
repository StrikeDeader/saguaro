// grow_wait_test.cpp - what a decoding slot does while memory for its next window is short
// (include/saguaro_qfn/program/grow_wait.hpp; generate.cpp's slot_grow_or_end, slot_yarn, hold_slots_vram and pump) on
// the CPU: the hold's pace, the group rule, the one bound (D-053 / D-054) and who ends at it.
#include "saguaro_qfn/program/grow_wait.hpp"

#include <cstdio>

using namespace strata::program::grow_wait;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    {   // the hold: said once, then every kSayMs; retried every kRetryMs, never in between
        Hold h;
        CHECK(!h.sits_out(0));
        CHECK(h.hold(true, 1000) == Hold::Say::First);
        CHECK(h.waiting && h.ram);
        CHECK(h.sits_out(1000) && h.sits_out(1000 + kRetryMs - 1) && !h.sits_out(1000 + kRetryMs));
        int said = 0;
        for (int64_t t = 1000 + kRetryMs; t <= 1000 + 2 * kSayMs; t += kRetryMs) said += h.hold(true, t) == Hold::Say::Still;
        CHECK(said == 2);
        h.clear();
        CHECK(!h.waiting && !h.sits_out(1000));
        CHECK(h.hold(false, 200000) == Hold::Say::First && !h.ram);   // the next wait says so anew
    }
    {   // two active slots in one group, one held for memory: the other goes on, window after window, and the held
        // one is retried at its pace
        Hold held;
        held.hold(true, 0);
        int windows = 0, retries = 0;
        for (int64_t now = 0; now < 10000; now += 40) {
            int ready = 1, card_busy = 0;   // slot 0 is backed
            if (!held.sits_out(now)) { ++retries; held.hold(true, now); }   // refused again: kHeld
            if (!group_skips(ready, card_busy, true)) ++windows;
        }
        CHECK(windows == 250);
        CHECK(retries >= 18 && retries <= 20);
        CHECK(group_skips(0, 0, true) && group_skips(0, 0, false));   // nobody can run
        CHECK(group_skips(1, 1, true));                               // a card comes to rest only when the group holds
        CHECK(!group_skips(1, 1, false));                             // beside a read it never does
    }
    {   // the bound: only with nothing to give, no other answer, and RAM that does not move
        const uint64_t MI = 1ull << 20;
        auto run = [&](auto give, auto runs, auto avail, int64_t until) -> int64_t {
            StuckClock c;
            for (int64_t t = 0; t <= until; t += kRetryMs) if (c.stuck(give(t), runs(t), avail(t), t)) return t;
            return -1;
        };
        const auto no = [](int64_t) { return false; };
        const auto yes = [](int64_t) { return true; };
        const auto flat = [&](int64_t) { return 3900 * MI; };
        CHECK(run(no, no, flat, 600000) == kStuckMs);
        CHECK(run(yes, no, flat, 600000) == -1);     // an idle conversation or a cache can still give
        CHECK(run(no, yes, flat, 600000) == -1);     // another answer will finish
        CHECK(run(no, no, [&](int64_t t) { return (1000 + (uint64_t) t / 1000 * 2) * MI; }, 600000) == -1);   // freeing up
        // a figure that swings but does not rise is no movement; a falling one neither
        CHECK(run(no, no, [&](int64_t t) { return (t / 500 % 2 ? 3900 : 3700) * MI; }, 600000) <= kStuckMs + kRetryMs);
        CHECK(run(no, no, [&](int64_t t) { return (3900 - (uint64_t) t / 1000) * MI; }, 600000) == kStuckMs);
        // the other answer ends at 60 s: the clock starts there
        CHECK(run(no, [](int64_t t) { return t < 60000; }, flat, 600000) == 60000 + kStuckMs);
    }
    {   // one of the held answers ends, the newest; the rest go on
        CHECK(stuck_victim({}) == -1);
        CHECK(stuck_victim({{3, 10}}) == 3);
        CHECK(stuck_victim({{0, 10}, {1, 30}, {2, 20}}) == 1);
        CHECK(stuck_victim({{0, 10}, {2, 10}}) == 2);
    }
    {   // the beat: the holds alone beat; a window, a draft round or a read in flight does it itself
        CHECK(hold_beats(false, false));
        CHECK(!hold_beats(true, false) && !hold_beats(false, true));
    }
    if (fails == 0) { std::printf("grow_wait_test: all passed\n"); return 0; }
    std::printf("grow_wait_test: %d check(s) FAILED\n", fails);
    return 1;
}
