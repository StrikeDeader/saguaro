// grow_wait_test.cpp - 1.3.11 (grow-or-wait-1311): the grow-short decision (include/saguaro_qfn/program/grow_wait.hpp,
// generate.cpp's slot_grow_or_end / slot_yarn) on the CPU - no GPU, no engine.
//
// Ken's binding rule the decision carries: a conversation within --max-context is never ended for memory.  A
// RAM or VRAM short is a WAIT (the slot stays, the give-way runs, the window retries); `length` (the slot
// budget) keeps its end; and the one case the wait can never answer - the RAM give-way exhausted, no other
// conversation holding or running memory, nothing produced yet - ends with the clear error before any output.
#include "saguaro_qfn/program/grow_wait.hpp"

#include <cstdio>
#include <initializer_list>

using strata::program::grow_wait::decide;
using strata::program::grow_wait::Fit;
using strata::program::grow_wait::Reclaim;
using strata::program::grow_wait::Verdict;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the fit's own answers come first: a slot that fits runs, a busy card waits - whatever the memory flags say
    CHECK(decide(Fit::Ready, true, true, Reclaim::Exhausted, false, 0) == Verdict::Run);
    CHECK(decide(Fit::Ready, false, false, Reclaim::NotRun, false, 0) == Verdict::Run);
    CHECK(decide(Fit::Busy, false, false, Reclaim::NotRun, false, 0) == Verdict::Wait);
    CHECK(decide(Fit::Busy, true, false, Reclaim::Exhausted, true, 9) == Verdict::Wait);

    // the slot budget's short (neither RAM nor VRAM): `length` keeps its end, as 1.3.10 - the plan's step 2
    CHECK(decide(Fit::NoRoom, false, false, Reclaim::NotRun, false, 0) == Verdict::EndLength);
    CHECK(decide(Fit::NoRoom, false, false, Reclaim::Exhausted, true, 100) == Verdict::EndLength);

    // a VRAM short is never provably impossible - the card's free VRAM can come back from outside the engine
    // (another process leaving, the giveway band mapping chunks back, a settle trimming an idle slot) - so it
    // always waits, however the give-way answered and however much the slot has produced
    for (Reclaim rc : {Reclaim::NotRun, Reclaim::Gave, Reclaim::Exhausted, Reclaim::Busy})
        for (bool others : {false, true})
            for (int64_t produced : {(int64_t) 0, (int64_t) 1, (int64_t) 500})
                CHECK(decide(Fit::NoRoom, false, true, rc, others, produced) == Verdict::Wait);

    // a RAM short waits while the give-way ran or is running - the window retries (the plan's step 1)
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::NotRun, false, 0) == Verdict::Wait);
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Gave, false, 0) == Verdict::Wait);
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Busy, false, 0) == Verdict::Wait);
    // ... and while another conversation holds or runs memory whose end could give room back (step 3's guard)
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Exhausted, true, 0) == Verdict::Wait);
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Exhausted, true, 500) == Verdict::Wait);
    // mid-answer (tokens already streamed): never ended for memory - the wait goes on, logged (step 3)
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Exhausted, false, 1) == Verdict::Wait);
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Exhausted, false, 500) == Verdict::Wait);
    // the one end: the give-way exhausted, nothing else holding or running memory, nothing produced yet -
    // the clear error before any output (step 3)
    CHECK(decide(Fit::NoRoom, true, false, Reclaim::Exhausted, false, 0) == Verdict::EndMemory);

    // the engine's own flags are exclusive (vram = !ram && qsa_dev_pin_failed(), generate.cpp), so RAM and
    // VRAM are never both short; a VRAM short waits even when the RAM give-way would have been exhausted
    CHECK(decide(Fit::NoRoom, false, true, Reclaim::Exhausted, false, 0) == Verdict::Wait);

    // the wait's pace: a positive number of ms (the pump ticks far faster than device work is worth repeating)
    CHECK(strata::program::grow_wait::kRetryMs > 0);

    if (fails == 0) { std::printf("grow_wait_test: all passed\n"); return 0; }
    std::printf("grow_wait_test: %d check(s) FAILED\n", fails);
    return 1;
}