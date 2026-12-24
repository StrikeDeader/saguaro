// @rule MEM-7
// @rule LIFE-11
// The order of give-way under RAM pressure (include/saguaro_qfn/core/ram_giveback_policy.hpp, PLAN-p125y): the expert
// RAM tier gives back its coldest experts FIRST (in steps, down to its floor), only the shortfall can take parked
// conversations (and with a session folder, never unsaved), and the tier grows back only while the RAM is calm.
// Pure policy, like park_policy_test: the serve tick (generate.cpp, park_tick) does the sampling and the calls.
#include "saguaro_qfn/core/ram_giveback_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::core;
using giveback::Limits;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t G = 1ull << 30;
park::Entry entry(uint64_t serial, uint64_t gib, bool on_disk) {
    return {serial, gib * G, gib * 80000, 100.0, on_disk, false};
}
std::string said(const std::vector<park::Action>& a) {
    std::string s;
    for (const park::Action& x : a)
        s += std::to_string(x.serial) +
             (x.what == park::Do::drop ? "d"
              : x.what == park::Do::write_drop ? "w"
              : x.what == park::Do::write ? "q" : "u") +
             ":" + park::why_name(x.why) + " ";
    return s;
}
}  // namespace

int main() {
    Limits gl;   // defaults: floor 0 (give until the pressure clears), 8 GiB steps, 4 GiB of take-back a round
    park::Limits lim;
    lim.pool_bytes = 100 * G;
    // the same four parks as park_policy_test: 1 (4 GiB, on disk), 2 (12 GiB, not), 3 (5 GiB, on disk), 4 (3 GiB, not)
    const std::vector<park::Entry> four{entry(1, 4, true), entry(2, 12, false), entry(3, 5, true), entry(4, 3, false)};
    const uint64_t parked = 24 * G;

    // 1): what the tier hands back: the ask, capped by what it holds above its floor
    check(giveback::tier_give_bytes(68 * G, 9 * G, 8 * G) == 9 * G, "a tier with room answers the whole ask");
    check(giveback::tier_give_bytes(12 * G, 20 * G, 8 * G) == 4 * G, "a tier close to its floor gives only the difference");
    check(giveback::tier_give_bytes(8 * G, 20 * G, 8 * G) == 0 && giveback::tier_give_bytes(5 * G, 20 * G, 8 * G) == 0,
          "a tier AT or under its floor (it started small) gives nothing");
    check(giveback::tier_give_bytes(68 * G, 0, 8 * G) == 0, "no pressure asks nothing");
    check(giveback::need_after_tier(9 * G, 9 * G) == 0 && giveback::need_after_tier(20 * G, 4 * G) == 16 * G,
          "the conversations answer only what the tier could not");
    {
        // THE ORDER, mortar's storm (the card of 2026-11-28): 6.8 GiB free behind 68 GiB of pinned experts, swap
        // over the bar so the raw reading decides: 16 - 6.8 + a fifth = 10 GiB asked of a tier with 60 above its
        // floor.  The tier answers all of it; with its bytes counted like a write in flight (the tick's
        // pending_bytes), pk::plan frees NO conversation: the 100K park stays.
        park::Memory storm{7 * G, 0.0};
        storm.swap_used = 2 * G;
        storm.own_pinned = 68 * G;   // the tier's live bytes; swap_high voids the credit anyway (P124x)
        const uint64_t need = park::pressure_need(storm, lim);
        const uint64_t gave = giveback::tier_give_bytes(68 * G, need, 8 * G);
        check(need == 11 * G, "the storm asks 16 GiB less the 7 free, plus an eighth");
        check(gave == need, "the expert RAM tier answers the storm entirely: 60 GiB sit above the floor");
        check(park::plan(four, parked, 90 * G, gave, storm, lim, true, true).empty(),
              "and the conversations keep their room: a tier that gave the whole ask leaves every park in place");
        // the same storm with a small tier: the tier exhausts and the shortfall takes on-disk parks, oldest first
        const uint64_t gave_5g = giveback::tier_give_bytes(5 * G, need, 0);
        check(gave_5g == 5 * G && said(park::plan(four, parked, 90 * G, gave_5g, storm, lim, true, true)) ==
                                 "1d:pressure 3d:pressure ",
              "a tier without room gives all of it and only the rest may take parks (on disk, oldest first)");
    }
    // 2): a conversation leaves RAM only with its session file complete: with a folder to write to an unwritten
    // entry is written at once even under the hard floor - never the card's "on disk: no - dropped unsaved".
    // PLAN-p125y c3 made it literal: the write is queued (Do::write) and the entry KEEPS its RAM until a later
    // tick sees the file complete - the c3 card released five parks while "its session file is written now".
    {
        park::Memory dire{1 * G, 0.0};
        park::Limits keep = lim;
        keep.keep_unsaved = true;   // the tick sets it whenever there is a session folder
        check(said(park::plan(four, parked, 90 * G, 0, dire, keep, true, true)) == "1d:pressure 3d:pressure 2q:pressure ",
              "hard floor with keep_unsaved: on disk first, the unwritten one WRITTEN (q) - never dropped, never "
              "released before its file is complete");
        check(said(park::plan(four, parked, 90 * G, 0, dire, lim, true, true)) == "1d:pressure 3d:pressure 2u:unsaved ",
              "without the flag the old P124 rule stands (no folder: nothing can write it)");
        check(said(park::plan(four, parked, 90 * G, 0, dire, keep, false, true)) == "1d:pressure 3d:pressure ",
              "with the flag and no folder an unwritten entry stays rather than leave unsaved (the tick sets the "
              "flag only when there IS a folder; this is its meaning, not its setting)");
        check(said(park::plan(four, parked, 14 * G, 0, park::Memory{64 * G, 0.0}, keep, true, true)) ==
                  "1d:budget 3d:budget 2q:budget ",
              "a shrinking budget with the flag: the unwritten one is queued, not written-and-dropped");
        {   // the later tick, with the file complete: the drop goes through as an ordinary on-disk release
            std::vector<park::Entry> done = four;
            for (park::Entry& x : done) x.on_disk = true;
            check(said(park::plan(done, parked, 90 * G, 0, dire, keep, true, true)) ==
                      "1d:pressure 2d:pressure 3d:pressure ",
                  "the file complete: the same shortfall now releases it, on disk: yes, oldest first to cover it");
        }
        {   // the idle rule keeps the same order with the flag
            park::Limits idle_keep = lim;
            idle_keep.idle_s = 1800;
            idle_keep.keep_unsaved = true;
            const std::vector<park::Entry> aged{park::Entry{1, 4 * G, 320000, 1830.0, true, false},
                                                park::Entry{2, 12 * G, 960000, 2000.0, false, false}};
            check(said(park::plan(aged, 16 * G, 90 * G, 0, park::Memory{64 * G, 0.0}, idle_keep, true, true)) ==
                      "1d:idle 2q:idle ",
                  "idle with the flag: written now, released by a later tick once the file is complete");
        }
    }
    // 3): the tier grows back HOTTEST-first, rate-limited, and never while the host is under pressure
    const park::Memory calm{64 * G, 0.0};
    check(giveback::tier_take_back_bytes(56 * G, 68 * G, calm, lim, gl) == 4 * G,
          "calm: one round re-reads the rate limit and never more than the tier is missing");
    gl.regrow_bytes = 20 * G;
    check(giveback::tier_take_back_bytes(67 * G, 68 * G, calm, lim, gl) == 1 * G, "near full: only the last GiB");
    check(giveback::tier_take_back_bytes(68 * G, 68 * G, calm, lim, gl) == 0, "a full tier takes back nothing");
    gl.regrow_bytes = 4 * G;
    check(giveback::tier_take_back_bytes(56 * G, 68 * G, park::Memory{9 * G, 0.0}, lim, gl) == 0,
          "under pressure the tier never grows back");
    {   // rocm-pressure-swap: while the kernel pushes pages out the tier takes nothing back, however free the RAM reads
        park::Memory swapping = calm;
        swapping.swapping_out = true;
        check(giveback::tier_take_back_bytes(56 * G, 68 * G, swapping, lim, gl) == 0,
              "swapping out (mortar CB2: MemAvailable ROSE while the desktop went to swap): no take-back");
    }
    {
        park::Memory swapping = calm;
        swapping.swap_used = 1 * G;
        check(giveback::tier_take_back_bytes(56 * G, 68 * G, swapping, lim, gl) == 0,
              "with swap over the bar the RAM is not free yet, however big the reading");
    }
    {
        park::Memory stalled{40 * G, 23.5};
        check(giveback::tier_take_back_bytes(56 * G, 68 * G, stalled, lim, gl) == 0, "memory stalls: no growth back");
    }
    check(giveback::tier_take_back_bytes(56 * G, 68 * G, park::Memory{}, lim, gl) == 0,
          "unknown telemetry: the tier holds what it holds");
    check(giveback::tier_take_back_bytes(56 * G, 68 * G, park::Memory{19 * G, 0.0}, lim, gl) == 0 &&
              giveback::tier_take_back_bytes(56 * G, 68 * G, park::Memory{21 * G, 0.0}, lim, gl) == 4 * G,
          "a take-back that would leave available RAM at the park's free floor does not run (19 < 16+4; 21 does)");
    {
        Limits off = gl;
        off.regrow_bytes = 0;   // SAGUARO_EXPERT_TIER_TAKE_GIB=0: the growth back is off
        check(giveback::tier_take_back_bytes(56 * G, 68 * G, calm, lim, off) == 0, "the rate limit can turn the rule off");
    }
    // the free floor off: any calm RAM lets the round run
    {
        park::Limits nofloor = lim;
        nofloor.free_bytes = 0;
        check(giveback::tier_take_back_bytes(56 * G, 68 * G, park::Memory{6 * G, 0.0}, nofloor, gl) == 4 * G,
              "SAGUARO_PARK_FREE_MIB=0: no margin to guard, the step still runs (pressure_need is off too)");
    }
    // THE c3 CARD (mortar, 2026-11-29): the resident mode's own 68 GiB load parked 1.3 GiB in swap and the
    // kernel keeps it there for hours (it even DRAINED, 1.4 -> 1.3 GiB, between test rounds).  The P124x level
    // bar voided the credit from then on: the raw 12 GiB under the 16 GiB floor asked ~5 GiB every tick, the
    // tier gave back all its 68 GiB over 15 rounds, `available` never moved - and the parks went anyway.
    // Swap that only SITS is a past storm's memory: the credit holds, nothing is asked, nothing is given -
    // and swap in real motion still reads as the storm P124x meant.
    {
        check(lim.swap_io_bytes == 128ull << 20, "the swap io bar defaults to 128 MiB of movement a sample");
        park::Memory c3{13 * G, 0.0};
        c3.own_pinned = 70 * G;        // the tier's live bytes + the live K/V pool: the P124a credit
        c3.swap_used = 1400ull << 20;  // above the 256 MiB level bar...
        c3.swap_recent = 30ull << 20;  // ...and moving at a file-thrashing leak's pace, not a storm's
        check(!park::swap_high(c3, lim) && park::pressure_need(c3, lim) == 0 &&
              giveback::tier_give_bytes(68 * G, park::pressure_need(c3, lim), 0) == 0 &&
              park::plan(four, parked, 90 * G, 0, c3, lim, true, true).empty(),
              "residual swap that barely moves keeps the credit: no pressure, no give-way, no release");
        c3.swap_recent = 0;
        check(!park::swap_high(c3, lim), "swap that does not move at all is the memory of a past storm");
        c3.swap_recent = lim.swap_io_bytes;
        check(!park::swap_high(c3, lim), "movement exactly at the io bar is not above it");
        c3.swap_recent = 400ull << 20;   // the P124x shape: gigabytes a minute moving to disk
        check(park::swap_high(c3, lim) && park::pressure_need(c3, lim) > 0,
              "swap in real motion over the bar is still the storm: the raw reading decides again");
        c3.swap_recent = 1;
        park::Limits strict = lim;
        strict.swap_io_bytes = 0;   // SAGUARO_PARK_SWAP_IO_MIB=0: any movement is a storm
        check(park::swap_high(c3, strict), "the io bar can be set to treat any movement as a storm");
    }
    // 1b) the give-way measured against the HOST (giveback::give_was_answered): the c3 tick believed 5 GiB a
    // round had come back for 15 rounds while `available` never left 12-15 GiB.  A quarter of the claim has to
    // show up on the next sample: the tier stops being asked before a lie strips it to its floor.
    check(giveback::give_was_answered(0, 5 * G, 5 * G), "nothing claimed, nothing to verify");
    check(giveback::give_was_answered(5 * G, 13 * G, 13 * G + 2 * G), "a round whose RAM came back is answered");
    check(giveback::give_was_answered(5 * G, 13 * G, 13 * G + 3 * G / 2),
          "RAM that came back and was largely consumed by others still counts (a GiB and a half of 5 shown)");
    check(!giveback::give_was_answered(5 * G, 124ull << 27, 127ull << 27),
          "mortar c3's shape: 12.4 -> 12.7 GiB free answers a 5 GiB round with 0.3 - never answered");
    check(!giveback::give_was_answered(5 * G, 13 * G, 12 * G),
          "free RAM that FELL over the round answers nothing: another hand ate it or nothing came back");
    check(giveback::give_was_answered(4 * G, 13 * G, 14 * G) && !giveback::give_was_answered(4 * G, 13 * G, 13 * G + G / 4),
          "the bar is a quarter of the claim: 1 GiB answers a 4 GiB round, 256 MiB does not");
    std::printf("giveback_policy_test: %d checks passed\n", checks);
    return 0;
}
