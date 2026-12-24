// The serve watchdog's decision (include/saguaro_qfn/core/progress.hpp's WatchdogState - issues #29, #31, #1407):
// what the --serve thread runs once a second over the request's heartbeat, the file tier's activity and a
// blocking step's allowance.  Header-only, CPU, no device, no threads: the clock is fed in.
// PLAN-metal-slot-watchdog: the last two blocks run a fake Metal slot decode loop over the engine's real
// progress() - the shape generate.cpp's pump gives a Metal stage - with its beats only where verify.cpp's
// Metal branches now beat.
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/program/grow_wait.hpp"
#include "saguaro_qfn/obs/batch_stall.hpp"   // hang-2111: BatchStallPhase names its stage

#include <cstring>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using strata::core::WatchdogSample;
using strata::core::WatchdogState;
using strata::core::WatchdogVerdict;

WatchdogSample samp(int64_t now_ms, uint64_t beats, bool busy = true, uint64_t activity = 0, uint64_t ticks = 0,
                    int64_t allow_until_ms = 0, uint64_t d_threads = 0) {
    return WatchdogSample{now_ms, beats, busy, activity, ticks, allow_until_ms, d_threads};
}

// PLAN-metal-slot-watchdog: one second of the serve loop's readings, taken from the engine's real progress()
// exactly as generate.cpp's watchdog thread samples it (its sample lambda): the beats the loop's call sites
// gave, the busy flag, no file tier, no allowance, no state-D threads.
WatchdogSample live(int64_t now_ms) {
    strata::core::Progress& p = strata::core::progress();
    return WatchdogSample{now_ms, p.beats.load(), p.busy.load(), 0, p.ticks.load(), p.allow_until_ms.load(), 0};
}

constexpr int64_t kSec = 1000;
constexpr int64_t kLimit = 60 * kSec;      // the default SAGUARO_WATCHDOG_S
constexpr int64_t kIoLimit = 600 * kSec;   // its default: 10 x the limit
}  // namespace

int main() {
    // a request that is not in flight never fires, however long it is quiet
    {
        WatchdogState st;
        st.tick(samp(0, 0, false), kLimit, kIoLimit);
        for (int64_t t = kSec; t <= 1000 * kSec; t += kSec)
            check(st.tick(samp(t, 0, false), kLimit, kIoLimit) == WatchdogVerdict::Keep, "idle never fires");
    }
    // a moving heartbeat never fires, however slow the steps
    {
        WatchdogState st;
        st.tick(samp(0, 1), kLimit, kIoLimit);
        uint64_t beats = 1;
        for (int64_t t = kSec; t <= 1000 * kSec; t += kSec)
            check(st.tick(samp(t, ++beats), kLimit, kIoLimit) == WatchdogVerdict::Keep, "beats keep it alive");
    }
    // quiet past the limit with a file tier that is not reading: the engine ends
    {
        WatchdogState st;
        st.tick(samp(0, 5), kLimit, kIoLimit);
        check(st.tick(samp(kLimit - kSec, 5), kLimit, kIoLimit) == WatchdogVerdict::Keep, "one second under the limit");
        check(st.tick(samp(kLimit, 5), kLimit, kIoLimit) == WatchdogVerdict::Fire, "at the limit, quiet: Fire");
    }
    // #1407: the file tier still being read is "slow, not stuck" - NoteSlow once, then Keep to the allowance's end
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 100), kLimit, kIoLimit);
        uint64_t act = 100;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;   // faults + MiB read in the second: busy
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit the tier's reading changes nothing");
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "the first second past the limit with the tier reading: NoteSlow");
        for (int64_t t = kLimit + kSec; t < kIoLimit; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "the allowance holds, said once");
        }
        act += 20;
        check(st.tick(samp(kIoLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the allowance's end fires even with the tier reading");
    }
    // stall-disk-wait: a disk wait that is moving bytes - threads in state D - is "slow, not stuck" even when the
    // tier's counters are below the busy threshold (a drive reading at ~4 MiB/s): NoteSlow once, then Keep to the
    // allowance's end.  The D threads are what hold it; a real hang (no D threads, tier quiet) fires at the limit.
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 0, 0, 8), kLimit, kIoLimit);   // 8 threads in D from the start
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 4;   // ~4 MiB/s: below the 16/s busy threshold
            check(st.tick(samp(t, 5, true, act, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit the D threads change nothing");
        }
        act += 4;
        check(st.tick(samp(kLimit, 5, true, act, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "the first second past the limit with threads in D: NoteSlow (not Fire)");
        for (int64_t t = kLimit + kSec; t < kIoLimit; t += kSec) {
            act += 4;
            check(st.tick(samp(t, 5, true, act, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "the D threads hold the allowance, said once");
        }
        act += 4;
        check(st.tick(samp(kIoLimit, 5, true, act, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the allowance's end fires even with threads in D");
    }
    // stall-disk-wait review fix: threads in D with no bytes moving at all is a hang, not a slow drive - the IO
    // allowance does not hold it and the engine ends at the limit (the block above is the slow drive: bytes moving)
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 0, 0, 8), kLimit, kIoLimit);   // 8 threads in D from the start, nothing read
        for (int64_t t = kSec; t < kLimit; t += kSec)
            check(st.tick(samp(t, 5, true, 0, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit the D threads change nothing");
        check(st.tick(samp(kLimit, 5, true, 0, 0, 0, 8), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "past the limit with threads in D and no bytes moving: Fire, not the IO allowance");
    }
    // a beat inside the allowance starts a new window (and the note may come again)
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "under the limit");
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "the first note of the window");
        act += 20;
        check(st.tick(samp(kLimit + kSec, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "the note is said once");
        act += 20;
        check(st.tick(samp(100 * kSec, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "a beat inside the allowance resets the window");
        for (int64_t t = 101 * kSec; t < 160 * kSec; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "the new window holds");
        }
        act += 20;
        check(st.tick(samp(160 * kSec, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "and the new window's own note comes");
    }
    // the tier quiet for over 10 s inside the allowance: the allowance no longer holds
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t <= 20 * kSec; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "reading: alive");
        }
        for (int64_t t = 21 * kSec; t < kLimit; t += kSec)
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit: nothing to decide yet");
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the tier idle 10 s: the allowance is over");
    }
    // a blocking step's explicit allowance (progress_allow) holds the Fire past it
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 0, 200 * kSec), kLimit, 0);
        for (int64_t t = kSec; t < 200 * kSec; t += kSec)
            check(st.tick(samp(t, 5, true, 0, 0, 200 * kSec), kLimit, 0) == WatchdogVerdict::Keep,
                  "within the allowance: Keep");
        check(st.tick(samp(200 * kSec, 5, true, 0, 0, 200 * kSec), kLimit, 0) == WatchdogVerdict::Fire,
              "the allowance's end: Fire");
    }
    // io_limit no larger than the limit (0 = no allowance): the tier's reading buys nothing
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, 0);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;
            st.tick(samp(t, 5, true, act), kLimit, 0);
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, 0) == WatchdogVerdict::Fire,
              "no allowance: the limit alone fires");
    }
    // the tier's "busy" threshold is 16 a second: 15 is not reading
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 15;
            st.tick(samp(t, 5, true, act), kLimit, kIoLimit);
        }
        act += 15;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "15 a second is not the tier being read");
    }
    // the quiet clock runs from the last beat (or the last idle second), not from the request's start
    {
        WatchdogState st;
        st.tick(samp(0, 5), kLimit, kIoLimit);
        for (int64_t t = kSec; t <= 30 * kSec; t += kSec)
            check(st.tick(samp(t, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep, "the beats hold it");
        check(st.tick(samp(31 * kSec, 6, false), kLimit, kIoLimit) == WatchdogVerdict::Keep, "an idle second resets");
        check(st.tick(samp(32 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep, "busy again");
        check(st.tick(samp(90 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "59 s since the idle second: still under");
        check(st.tick(samp(91 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "60 s since the idle second: Fire");
    }
    // stall_report's figure: the layers served since the last finished step
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 100), kLimit, kIoLimit);
        check(st.ticks_since(samp(kLimit, 5, true, 0, 137)) == 37, "the layers since the last reset");
        st.tick(samp(kLimit + kSec, 6, true, 0, 140), kLimit, kIoLimit);   // a beat: ticks_at moves to 140
        check(st.ticks_since(samp(kLimit + 2 * kSec, 6, true, 0, 145)) == 5, "and from the new reset");
    }
    // PLAN-metal-slot-watchdog: a fake Metal slot decode loop - the shape generate.cpp's pump runs over a Metal
    // stage, one window at a time (launch the window, the Metal engine runs it, batch_poll reports it finished,
    // the verdict, the next window).  The loop's only beats are the ones the fix adds to verify.cpp's Metal
    // branches, reached through the same progress_beat()/progress_at() they call: batch_poll's completion beat,
    // one a finished window.  The slot's draft rounds and the lane catch-up run between those beats without
    // any, as CUDA's do between theirs.  120 windows a second of simulated decoding - past twice the 60 s
    // watchdog - the request stays alive.
    {
        strata::core::progress().busy.store(true);
        strata::core::progress_at("request");
        WatchdogState st;
        int64_t now = 0;
        st.tick(live(now), kLimit, kIoLimit);
        for (int w = 0; w < 120; ++w) {   // one window a second: 120 s of decoding
            now += kSec;
            // pump launches the window (busy true; the launch is not a finished step: no beat), the window runs,
            // and batch_poll's Metal branch reports it finished - the fix's beat:
            strata::core::progress_beat();
            check(st.tick(live(now), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "the per-finished-window beat keeps the Metal slot loop alive");
        }
        check(st.tick(live(now += kSec), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "120 s of decoding: twice the limit, still alive");
        // the request ends the way the serve loop ends it (BusyScope): busy off, the stage "idle"
        strata::core::progress().busy.store(false);
        strata::core::progress_at("idle");
        check(st.tick(live(now += kSec), kLimit, kIoLimit) == WatchdogVerdict::Keep, "the request's end");
    }
    // the same loop without the per-window beat - the pre-fix Metal (batch_poll's Metal branch returned after
    // batch_ended() with nothing beating, and Verifier::run's Metal branch returned before run()'s CUDA tail's
    // beat): the watchdog fires at the limit.  This is the 1.3.7-rc5 Mac failure: a lone chat decoding fine at
    // 52 tok/s, killed 4 times, every answer longer than the limit dying with it.
    {
        strata::core::progress().busy.store(true);
        strata::core::progress_at("request");
        WatchdogState st;
        st.tick(live(0), kLimit, kIoLimit);
        for (int64_t t = kSec; t < kLimit; t += kSec)
            check(st.tick(live(t), kLimit, kIoLimit) == WatchdogVerdict::Keep, "under the limit: Keep");
        check(st.tick(live(kLimit), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the pre-fix Metal loop: no beat at all, Fire at the limit");
        strata::core::progress().busy.store(false);
    }

    // hang-2111 (mangonel 12-19 21:10:43-21:11:45, v1.3.12): the serve loop ran no window for 62 s - the elastic idle
    // give-back of a 258K conversation's host K/V (15.1 s), then slot 1's fast-lane grow (11 steps, 5.6 s), then the
    // same 258K conversation coming back into slot 12 the queued way, its host copy pinned from zero (11 steps,
    // 41.9 s).  No step beat, so the watchdog ended the engine at 21:11:43.2 although the grow was moving and the
    // first window ran 16 ms after its last step.  The replay: the steps' end times from the production log
    // ("the host copy backs ... cells now" lines), in ms after the last window's beat (21:10:43.2).
    {
        const int64_t steps[] = {
            14240,                                                         // the give-back's end (21:10:57.44)
            15695, 16344, 17014, 17917, 18191, 18747, 19076, 19342, 19660, 19866, 19961,   // slot 1 (21:10:58.9-21:11:03.2)
            25924, 30419, 34475, 38105, 43694, 48115, 52102, 55122, 57279, 60175, 61968,   // slot 12 (21:11:09.1-21:11:45.2)
        };
        auto replay = [&](bool step_beats) {
            WatchdogState st;
            uint64_t beats = 1;
            st.tick(samp(0, beats), kLimit, kIoLimit);
            size_t next = 0;
            for (int64_t t = kSec; t <= 61 * kSec; t += kSec) {   // the watchdog's 1 s samples up to the last step
                for (; next < sizeof steps / sizeof steps[0] && steps[next] <= t; ++next)
                    if (step_beats) ++beats;
                if (st.tick(samp(t, beats), kLimit, kIoLimit) == WatchdogVerdict::Fire) return t;
            }
            return (int64_t) -1;
        };
        check(replay(false) == kLimit, "hang-2111 before the fix: no step beats, Fire at 60 s (21:11:43.2, as in production)");
        check(replay(true) == -1, "hang-2111 with a beat per finished host step: the 62 s of grows keep the engine");
    }
    // hang-2111: a BatchStallPhase names its stage for the stall report while it holds the loop, nested phases
    // name the innermost, and each exit puts the previous stage back (where, detail, chunk and since)
    {
        strata::core::progress_at("request");
        strata::core::Progress& p = strata::core::progress();
        const int64_t since0 = p.since_ms.load();
        strata::obs::BatchStallWatch watch;
        {
            strata::obs::BatchStallPhase outer(watch, "admission prepare");
            check(std::strcmp(p.where.load(), "admission prepare") == 0, "the phase is the stage");
            {
                strata::obs::BatchStallPhase inner(watch, "elastic slot grow");
                check(std::strcmp(p.where.load(), "elastic slot grow") == 0, "the inner phase is the stage");
                strata::core::progress_at("prompt chunk", 7, 4096);   // (a stage set inside: the scope's end restores)
            }
            check(std::strcmp(p.where.load(), "admission prepare") == 0, "the inner exit restores the outer");
            check(p.detail.load() == -1 && p.chunk.load() == -1, "with its detail and chunk");
        }
        check(std::strcmp(p.where.load(), "request") == 0, "the outer exit restores the stage before it");
        check(p.since_ms.load() == since0, "and its start: the stage's own duration goes on");
    }

    // q1-host-grow-fix2: a slot held for memory is retried every kRetryMs and the retry beats (generate.cpp's mem_hold),
    // so a hold outlives the limit; a window that hangs beside a held slot still ends the engine
    {
        namespace gw = strata::program::grow_wait;
        const auto hold_for = [&](bool window_hangs, bool beats_wired) {
            WatchdogState st;
            uint64_t beats = 1;
            st.tick(samp(0, beats), kLimit, kIoLimit);
            gw::Hold h;
            for (int64_t t = 0; t <= gw::kStuckMs; t += 50) {
                if (!h.sits_out(t)) {
                    h.hold(true, t);
                    if (beats_wired && gw::hold_beats(window_hangs, false)) ++beats;
                }
                if (t % kSec == 0 && st.tick(samp(t, beats), kLimit, kIoLimit) == WatchdogVerdict::Fire) return t;
            }
            return (int64_t) -1;
        };
        check(hold_for(false, false) == kLimit, "a silent hold: Fire at the limit (the bug)");
        check(hold_for(false, true) == -1, "a hold's retries beat: 120 s of waiting keep the engine");
        check(hold_for(true, true) >= kLimit, "a hung window beside a held slot still fires");
    }

    if (failures != 0) return EXIT_FAILURE;
    std::printf("watchdog_test: ok\n");
    return EXIT_SUCCESS;
}