// @rule MEM-9
// The VRAM give-way when another process takes the card (include/saguaro_qfn/core/vram_giveway.hpp, PLAN-qe4-vram-giveway,
// idea 5 of the k5 survey): free VRAM under the trigger -> the expert cache gives chunks to the driver in steps;
// free VRAM back above the band top -> the cache maps them back and refills; a give-way whose bytes never show up
// stops being asked after two rounds.  Pure policy, like giveback_policy_test: the serve settle (generate.cpp,
// elastic_idle -> giveway_step) does the sampling and the calls.
#include "saguaro_qfn/core/vram_giveway.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;
using vram_giveway::Limits;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t M = 1ull << 20;
constexpr uint64_t G = 1ull << 30;
}  // namespace

int main() {
    const Limits l;   // defaults: 512 MiB under, a 512 MiB band, 256 MiB a step
    check(l.below_bytes == 512 * M && l.band_bytes == 512 * M && l.step_bytes == 256 * M,
          "the defaults are the documented ones");
    check(vram_giveway::band_top(l) == 1024 * M, "the band top is the trigger plus the band");

    // 1): the give-way's ask - under the trigger, top the card up toward the band top, capped by the step and the
    //    room; at or above the trigger, nothing (the level-triggered shape: a card above the trigger is not taken)
    check(vram_giveway::shrink_ask(2 * G, l, 8 * G) == 0, "a card at or above its trigger gives nothing");
    check(vram_giveway::shrink_ask(1024 * M, l, 8 * G) == 0, "free exactly at the band top: nothing left to ask");
    check(vram_giveway::shrink_ask(511 * M, l, 8 * G) == 256 * M,
          "under the trigger: the ask tops up toward the band top (513 MiB), capped by the 256 MiB step");
    check(vram_giveway::shrink_ask(900 * M, l, 8 * G) == 0, "above the trigger but under the band top: no give-way");
    check(vram_giveway::shrink_ask(100 * M, l, 128 * M) == 128 * M,
          "with less to give than the step, the ask is what the card can give");
    check(vram_giveway::shrink_ask(100 * M, l, 0) == 0,
          "a cache at its floor with no spare budget gives nothing, however full the card");
    {
        // the storm, level-triggered: the game takes what the give-way just freed, so every round samples under the
        // trigger and asks the step - until the cache is at its floor and the asks stop
        uint64_t free_b = 500 * M, given = 0;
        int rounds = 0;
        while (free_b < l.below_bytes && rounds < 20) {
            const uint64_t ask = vram_giveway::shrink_ask(free_b, l, 8 * G - given);
            check(ask == 256 * M, "under the trigger with room to give: the step a round");
            free_b += ask;
            given += ask;
            ++rounds;
            free_b = 0;   // (the game takes what was just freed: the storm goes on)
        }
        check(rounds == 20 && given == 20 * 256 * M,
              "twenty rounds of storm: twenty steps, the cache 5 GiB lighter - and no more asks once it is at its "
              "floor (the loop ended on giveable, not on the card)");
        check(vram_giveway::shrink_ask(0, l, 8 * G - given) == 256 * M,
              "with room left a deep theft still asks the step");
    }
    {   // a small band: the ask is the top-up, not the step (band_top - free under the step)
        Limits narrow = l;
        narrow.band_bytes = 128 * M;   // band top 640 MiB
        check(vram_giveway::shrink_ask(500 * M, narrow, 8 * G) == 140 * M,
              "a 128 MiB band tops a 500 MiB card up to its 640 MiB top: 140 MiB, under the step");
    }

    // 2): the growth back - only above the band top, only the excess, capped by the step and the holes
    check(vram_giveway::grow_ask(512 * M, l, 4 * G) == 0,
          "under the band top - a card at the trigger holds what it holds");
    check(vram_giveway::grow_ask(1024 * M, l, 4 * G) == 0,
          "free exactly at the band top grows nothing back (the hysteresis: the give-way's own level)");
    check(vram_giveway::grow_ask(1025 * M, l, 4 * G) == 1 * M, "one MiB over the band top: one MiB back");
    check(vram_giveway::grow_ask(3 * G, l, 4 * G) == 256 * M,
          "2 GiB over the band top: the step caps the round (the rest waits for the next one)");
    check(vram_giveway::grow_ask(3 * G, l, 100 * M) == 100 * M,
          "a cache that gave 100 MiB maps 100 MiB back however free the card is");
    check(vram_giveway::grow_ask(3 * G, l, 0) == 0, "a cache that gave nothing has no holes to fill");
    {
        // the card comes back: free jumps to 6 GiB when the game exits; the cache maps back in steps until full
        uint64_t free_b = 6 * G, room = 5 * G, mapped = 0;
        for (int round = 0; round < 40 && room > 0; ++round) {
            const uint64_t ask = vram_giveway::grow_ask(free_b, l, room);
            if (ask == 0) break;
            const uint64_t m = std::min(ask, room);
            free_b -= m;
            room -= m;
            mapped += m;
        }
        check(mapped == 5 * G && free_b == G,
              "the growth back maps the whole given region and leaves the card a GiB over the band top");
    }

    // 3): no thrash across the band: the resting place above the trigger and under the band top moves nothing, and
    //    a growth back that lands ON the band top is neither given nor grown again by the next sample
    {
        uint64_t free_b = 300 * M;   // deep theft
        for (int round = 0; round < 10; ++round) {
            const uint64_t ask = vram_giveway::shrink_ask(free_b, l, 8 * G);
            if (ask == 0) break;
            free_b += ask;
        }
        check(free_b == 556 * M, "one round of the step: 300 -> 556, out of the trigger");
        check(vram_giveway::shrink_ask(free_b, l, 8 * G) == 0 && vram_giveway::grow_ask(free_b, l, 8 * G) == 0,
              "the resting place above the trigger and under the band top moves nothing");
        // the game frees its 3 GiB: the cache maps the excess over the band top back, and lands on it
        free_b += 3 * G;   // 556 + 3072 = 3628 MiB free
        uint64_t grown = 0;
        while (true) {
            const uint64_t ask = vram_giveway::grow_ask(free_b, l, 8 * G - grown);
            if (ask == 0) break;
            free_b -= ask;
            grown += ask;
        }
        check(grown == 2604 * M && free_b == vram_giveway::band_top(l),
              "the growth back maps the 2604 MiB over the band top, lands on it and stops: free there is "
              "neither given nor grown again");
    }

    // 4): the answered check (giveback::give_was_answered's rule, on the card)
    check(vram_giveway::give_was_answered(0, G, G), "nothing claimed, nothing to verify");
    check(vram_giveway::give_was_answered(256 * M, 300 * M, 300 * M + 256 * M), "a round whose VRAM came back");
    check(vram_giveway::give_was_answered(256 * M, 300 * M, 300 * M + 64 * M),
          "a quarter of the claim showing up answers it (the engine's own growth may have taken the rest)");
    check(!vram_giveway::give_was_answered(256 * M, 300 * M, 300 * M + 63 * M),
          "63 of 256 MiB: the other hand took them straight back - not answered");
    check(!vram_giveway::give_was_answered(256 * M, 300 * M, 200 * M),
          "free VRAM that FELL over the round answers nothing");
    check(vram_giveway::give_was_answered(4 * G, 300 * M, 300 * M + 1 * G) &&
              !vram_giveway::give_was_answered(4 * G, 300 * M, 300 * M + 256 * M),
          "the bar is a quarter of the claim: 1 GiB answers a 4 GiB round, 256 MiB does not");

    // 5): the shape the engine runs (generate.cpp defaults the trigger to the #2065 paging line, the band to
    //    512 MiB and the step to QEngine's 256 MiB; the live Q8 reserve is 689 MiB)
    {
        Limits live;
        live.below_bytes = 512 * M;   // vram::safe_floor_mib() on Linux
        live.band_bytes = 512 * M;
        live.step_bytes = 256 * M;
        check(vram_giveway::shrink_ask(689 * M, live, 6 * G) == 0,
              "a card sitting at the 689 MiB reserve is not 'taken': the trigger is the #2065 line, not the reserve");
        check(vram_giveway::grow_ask(1200 * M, live, 6 * G) == 176 * M,
              "1200 MiB free (the reserve plus what a game let go): the cache maps the excess over the band back");
    }
    std::printf("vram_giveway_test: %d checks passed\n", checks);
    return 0;
}