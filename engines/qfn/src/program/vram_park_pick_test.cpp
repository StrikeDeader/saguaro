// vram_park_pick.hpp: q1-rc3-fixes - which idle conversation's VRAM gives way before a VRAM refusal, the
// admission's own slot included (Paul's 1.3.10-rc3 shape: one conversation, slot 0 keeps turn N, turn N+1 is
// admitted back into slot 0 and the solo fit needs the room slot 0 holds).
#include "saguaro_qfn/program/vram_park_pick.hpp"

#include <cstdio>
#include <vector>

using strata::program::AdmitGive;
using strata::program::ParkCand;
using strata::program::starts_prompt;
using strata::program::vram_park_pick;

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // Paul's rig: --batch 1, slot 0 keeps the conversation, the request is admitted into slot 0
    const std::vector<ParkCand> paul = {{true, false, 1.0}};
    CHECK(vram_park_pick(paul, -1, 0, AdmitGive::Never) == -1);   // rc3: skipped as admit_slot - the refusal
    CHECK(vram_park_pick(paul, -1, 0, AdmitGive::First) == 0);    // the fix: its copy gives way
    CHECK(vram_park_pick(paul, -1, 0, AdmitGive::Last) == 0);     // ... also when it may be the source (last)
    CHECK(vram_park_pick(paul, -1, -1, AdmitGive::First) == 0);   // no admission: an ordinary idle slot

    // a resting / busy admission slot never parks
    CHECK(vram_park_pick({{false, false, 1.0}}, -1, 0, AdmitGive::First) == -1);
    CHECK(vram_park_pick({{true, true, 1.0}}, -1, 0, AdmitGive::First) == -1);
    // the slot asking never parks, whatever the mode
    CHECK(vram_park_pick(paul, 0, 0, AdmitGive::First) == -1);

    // several slots: 0 idle (used at t=5), 1 the admission (t=9), 2 idle (t=2), 3 busy
    const std::vector<ParkCand> four = {{true, false, 5.0}, {true, false, 9.0}, {true, false, 2.0}, {true, true, 0.5}};
    CHECK(vram_park_pick(four, -1, 1, AdmitGive::First) == 1);   // not the source: the admission's copy first
    CHECK(vram_park_pick(four, -1, 1, AdmitGive::Last) == 2);    // may be the source: D-002 oldest idle first
    CHECK(vram_park_pick(four, -1, 1, AdmitGive::Never) == 2);
    CHECK(vram_park_pick(four, 2, 1, AdmitGive::Last) == 0);     // keep excluded
    // the others parked (resting): Last reaches the admission's slot
    const std::vector<ParkCand> rest = {{false, false, 5.0}, {true, false, 9.0}, {false, false, 2.0}, {true, true, 0.5}};
    CHECK(vram_park_pick(rest, -1, 1, AdmitGive::Last) == 1);
    CHECK(vram_park_pick(rest, -1, 1, AdmitGive::Never) == -1);
    CHECK(vram_park_pick(rest, -1, 7, AdmitGive::First) == 1);   // an out-of-range admission: the others as usual

    // Only: the admission's dead copy alone, before the expert cache gives - never another conversation
    CHECK(vram_park_pick(four, -1, 1, AdmitGive::Only) == 1);
    CHECK(vram_park_pick(rest, -1, 0, AdmitGive::Only) == -1);   // (its slot rests: nothing, not slot 1)
    CHECK(vram_park_pick(paul, -1, 0, AdmitGive::Only) == 0);
    CHECK(vram_park_pick(paul, -1, -1, AdmitGive::Only) == -1);

    // the source test: the slot's tokens (or a checkpoint) start the prompt, 1..n-1 of them
    const std::vector<long long> prompt = {1, 2, 3, 4, 5};
    CHECK(starts_prompt(prompt, std::vector<int>{1, 2, 3}));
    CHECK(starts_prompt(prompt, std::vector<int>{1, 2, 3, 4}));
    CHECK(!starts_prompt(prompt, std::vector<int>{1, 2, 3, 4, 5}));   // the last token is always read
    CHECK(!starts_prompt(prompt, std::vector<int>{}));
    CHECK(!starts_prompt(prompt, std::vector<int>{1, 2, 9}));
    // Paul's turn: the kept slot ends in the turn's thinking, the next prompt carries only the answer's content
    const std::vector<int> kept = {1, 2, 3, 77, 78};
    CHECK(!starts_prompt(prompt, kept));   // not the source: AdmitGive::First

    if (fails) return 1;
    std::printf("vram_park_pick_test: %d checks OK\n", checks);
    return 0;
}
