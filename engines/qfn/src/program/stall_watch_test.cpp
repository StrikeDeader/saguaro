// stall_watch.hpp: PLAN-no-hard-stalls step 2 - the batch stall detector's policy (the bar's parsing, the
// one-line-per-stall decision, and the idle-gap anchor rule of PLAN gate-read-stall (a)).  Header-only, CPU.
#include "saguaro_qfn/program/stall_watch.hpp"

#include <cstdio>

using strata::program::gap_anchor_after_admit;
using strata::program::kStallWarnMsDefault;
using strata::program::stall_due;
using strata::program::stall_warn_ms;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the bar's parsing: unset is the 1500 ms default
    CHECK(stall_warn_ms(nullptr) == 1500);
    CHECK(kStallWarnMsDefault == 1500);
    // a value over 0 is that many ms
    CHECK(stall_warn_ms("2000") == 2000);
    CHECK(stall_warn_ms("1") == 1);
    CHECK(stall_warn_ms("60000") == 60000);
    // 0 or below turns the detector off; garbage parses as 0 (atoll of a non-number is 0) -> off
    CHECK(stall_warn_ms("0") == 0);
    CHECK(stall_warn_ms("-1") == 0);
    CHECK(stall_warn_ms("-5000") == 0);
    CHECK(stall_warn_ms("") == 0);
    CHECK(stall_warn_ms("abc") == 0);
    CHECK(stall_warn_ms("1500ms") == 1500);   // (atoll stops at the 'm': 1500)

    // the decision, the bar at the 1500 ms default
    const int64_t bar = stall_warn_ms(nullptr);
    // decoding, not yet said, gap over the bar: due
    CHECK(stall_due(1501.0, true, false, bar));
    CHECK(stall_due(6200.0, true, false, bar));
    // gap at or under the bar: not yet
    CHECK(!stall_due(1500.0, true, false, bar));
    CHECK(!stall_due(1499.0, true, false, bar));
    CHECK(!stall_due(0.0, true, false, bar));
    // nothing decoding: never due (a quiet engine stalling holds nothing)
    CHECK(!stall_due(60000.0, false, false, bar));
    // already said this stall: quiet until the next window resets it
    CHECK(!stall_due(60000.0, true, true, bar));
    // the detector off (bar <= 0): never due, however long the gap
    CHECK(!stall_due(60000.0, true, false, 0));
    CHECK(!stall_due(60000.0, true, false, -1));
    // a lower bar fires sooner (the release gate runs the detector at a tight bar to see every stall)
    CHECK(stall_due(1600.0, true, false, stall_warn_ms("1500")));
    CHECK(!stall_due(1400.0, true, false, stall_warn_ms("1500")));
    CHECK(stall_due(1400.0, true, false, stall_warn_ms("1000")));

    // (a) idle gaps are not stalls (PLAN gate-read-stall, CORRECTION 12-08 13:10): the three gaps that failed the
    // 1.3.5 gate were the workload's pause between one answer's end and the next request's admission - idle time
    // the old detector counted against the first wrapped operation to exit after it (its slot already active).
    // An answer admitted while the engine was idle restarts the gap from the admission; the pause is not counted.
    CHECK(gap_anchor_after_admit(0.0, 113306.0, true) == 113306.0);   // Paul :681: the 113,306 ms pause ends
    CHECK(gap_anchor_after_admit(0.0, 55871.0, true) == 55871.0);     // Paul :646: the 55,871 ms pause ends
    CHECK(gap_anchor_after_admit(0.0, 10051.0, true) == 10051.0);     // mortar :291: the 10,051 ms pause ends
    CHECK(gap_anchor_after_admit(113000.0, 113306.0, true) == 113306.0);  // a window 306 ms before: the later wins
    // a slot was answering at the admission (or a group was in flight): the engine was not idle, the gap keeps
    // the last window's anchor - a real gap beside live slots is still counted in full
    CHECK(gap_anchor_after_admit(500.0, 600.0, false) == 500.0);
    CHECK(gap_anchor_after_admit(600.0, 500.0, true) == 600.0);       // (defensive: never before the last window)
    // and the restarted gap still catches a real stall: the first operation 200 ms after the admission sees a
    // 200 ms gap, not the pause; a 60 s hold after it is over the bar and due
    CHECK(!stall_due(200.0, true, false, bar));
    CHECK(stall_due(60000.0, true, false, bar));

    if (fails == 0) { std::printf("stall_watch_test: all passed\n"); return 0; }
    std::printf("stall_watch_test: %d check(s) FAILED\n", fails);
    return 1;
}