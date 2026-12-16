// tests/ds4_sfx_skip_test.cpp - SAGUARO_DS4_SFX_SKIP's round decision (src/ds4/ds4_sfx_skip.hpp): which rounds
// skip the DSpark block draft launch, the match floor, the window's own room and the policy's trust gate.  CPU
// only, no GPU and no CUDA toolkit: the gate is the port's own arithmetic - Basalt #2403's replaces_launch over
// DraftPolicy::trust (the same QFN's SAGUARO_SFX_SKIP gates on) - checked here against the cases QFN's
// suffix_drafter_test names, DS4's trust's own (draft_policy_test's), and a round sequence over a real
// SuffixDrafter's proposals.
#include "../src/ds4/ds4_sfx_skip.hpp"

#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, the measured shape (draft_policy_test)

using maya::ds4::sfx_skip_env;
using maya::ds4::sfx_skip_round;
using maya::spec::DraftPolicy;
using maya::spec::SuffixDrafter;

// the switch's reading: SAGUARO_DS4_SFX_SKIP=1 on, any other value or unset off (QFN's SAGUARO_SFX_SKIP's)
void the_switch() {
    check(sfx_skip_env("1"), "=1: on");
    check(!sfx_skip_env("0") && !sfx_skip_env("2") && !sfx_skip_env("") && !sfx_skip_env(nullptr),
          "any other value or unset: off (default)");
}

// Basalt #2403's predicate: the match floor and the window's own room (QFN's suffix_drafter_test's cases, less
// the grammar gate this tree has no use for)
void the_floor_and_the_room() {
    check(SuffixDrafter::fill_tokens(8) == 7 && SuffixDrafter::fill_tokens(9) == 8 &&
              SuffixDrafter::fill_tokens(16) == 8,
          "the window's own room: window - 1, capped at LONG_ORDER");
    check(SuffixDrafter::fill_tokens(2) == 1 && SuffixDrafter::fill_tokens(1) == 0, "a one-row window's room");
    check(SuffixDrafter::replaces_launch(16, 7, 8, true), "a window of 8 with 7 proposals skips the launch");
    check(SuffixDrafter::replaces_launch(16, 8, 9, true), "a window of 9 with 8 proposals also skips");
    check(!SuffixDrafter::replaces_launch(16, 6, 8, true), "one proposal short of the window's fill does not skip");
    check(!SuffixDrafter::replaces_launch(16, 7, 16, true), "a wider window asks for LONG_ORDER proposals, not its room");
    check(SuffixDrafter::replaces_launch(16, 8, 16, true), "a wider window with LONG_ORDER proposals skips");
    check(!SuffixDrafter::replaces_launch(15, 7, 8, true), "a match under twice LONG_ORDER does not skip");
    check(!SuffixDrafter::replaces_launch(16, 7, 8, false), "a policy that distrusts the lookup does not skip");
    check(!SuffixDrafter::replaces_launch(16, 0, 1, true) && !SuffixDrafter::replaces_launch(16, 0, 0, true),
          "no proposals, or a window under two rows: never");
}

// a policy that has priced the drafter's sizes and measured long-match lookup windows that held: trust()'s own
// conditions (measured windows, lookup_rate >= kTrustQ) and choose() taking the lookup
DraftPolicy trusted_policy(int n_held, int match) {
    DraftPolicy pol(16);
    for (int t = 2; t <= 16; ++t)
        for (int i = 0; i < 3; ++i) pol.observe(false, t, 2, 0, cost(t));   // the drafter: every size measured
    for (int i = 0; i < n_held; ++i) pol.observe(true, 9, 8, match, cost(9));   // long matches, all held
    return pol;
}

// the trust gate through the round decision
void the_trust_gate() {
    const DraftPolicy pol = trusted_policy(8, 30);
    check(pol.trust(4, 9, 30), "the policy itself: measured long matches that hold are trusted");
    // the round: window 16, 9 proposals (>= fill_tokens(16) = 8), match 30 (>= the floor), a drafter window of 4
    maya::ds4::SfxSkip sk = sfx_skip_round(30, 9, 16, 4, false, pol);
    check(sk.skip && sk.drafts >= 2 && sk.drafts <= 9, "trusted: the round skips, its window the policy's pick");
    // drawn drafts keep their launch (the lookup-beside path's own gate)
    check(!sfx_skip_round(30, 9, 16, 4, true, pol).skip, "drawn drafts (DS4_DSPARK_SAMPLE): the launch runs");
    // no proposal: nothing to carry
    check(!sfx_skip_round(30, 0, 16, 4, false, pol).skip, "no proposal: the launch runs");
    // the window's own room binds: 7 proposals in a 16-row window (fill_tokens: 8) is one short
    check(!sfx_skip_round(30, 7, 16, 4, false, pol).skip, "one proposal short of the room: the launch runs");
    // the match floor binds where trust()'s own does not: 14 clears trust()'s kTrustMatch (12) but not the
    // port's 2 x LONG_ORDER (16)
    const DraftPolicy p14 = trusted_policy(8, 14);
    check(p14.trust(4, 9, 14), "trust()'s own floor: a 14-token match with held windows is trusted by it");
    check(!sfx_skip_round(14, 9, 16, 4, false, p14).skip, "the port's floor: 14 under 2 x LONG_ORDER does not skip");
    // withdrawn once the drafts stop holding
    DraftPolicy bad = pol;
    for (int i = 0; i < 30; ++i) bad.observe(true, 9, 0, 30, cost(9));
    check(!sfx_skip_round(30, 9, 16, 4, false, bad).skip, "withdrawn once its drafts stop holding");
    // the drafter's window is weighed: a drafter committing its whole window keeps its launch against a lookup
    // whose drafts hold at ~0.93 (trust()'s own bar is 0.90, so the lookup is trusted by rate), where the same
    // lookup skips a drafter whose last window committed a single token (the gate's choose() over t_mtp rows)
    DraftPolicy strong(16);
    for (int t = 2; t <= 16; ++t)
        for (int i = 0; i < 4; ++i) strong.observe(false, t, 4, 0, cost(t));   // every draft of every window held
    for (int i = 0; i < 8; ++i) strong.observe(true, 9, 8, 30, cost(9));       // long matches, all held
    for (int i = 0; i < 6; ++i) strong.observe(true, 9, 4, 30, cost(9));       // then partly held: q ~ 0.93
    check(strong.lookup_rate(30) >= 0.9, "the lookup is still trusted by rate (q >= kTrustQ)");
    check(!sfx_skip_round(30, 9, 16, 5, false, strong).skip,
          "a drafter committing its window keeps its launch against the 0.93 lookup");
    check(sfx_skip_round(30, 9, 16, 1, false, strong).skip,
          "the same lookup skips where the drafter's last window committed one token");
}

// a context that repeats itself - a 20-token block twice: the tail matches the earlier block at 20 tokens (the
// floor) and its continuation fills the window (the room) - and the rounds that skip over it
void which_rounds_skip() {
    std::vector<int32_t> hist;
    for (int copy = 0; copy < 2; ++copy)
        for (int i = 0; i < 20; ++i) hist.push_back(100 + i);
    SuffixDrafter sfx(3, 64, 4096);
    sfx.append(hist.data(), hist.size());
    int32_t buf[16] = {};
    const int k = sfx.propose(15, buf);
    check(k == 15, "the repeating text proposes the window's room (15 of 15)");
    check(sfx.last_match() == 20, "the match is the whole block (20)");
    check(buf[0] == 100 && buf[14] == 114, "the proposals are the block's tokens");

    DraftPolicy pol(16);
    for (int t = 2; t <= 16; ++t)
        for (int i = 0; i < 3; ++i) pol.observe(false, t, 2, 0, cost(t));   // the drafter: every size measured
    // before the policy has measured lookup windows of its own, the prior alone does not skip: the launch runs
    for (int i = 0; i < 4; ++i) {
        check(!sfx_skip_round(sfx.last_match(), k, 16, 4, false, pol).skip, "unmeasured lookup: the launch runs");
        pol.observe(true, 9, 8, 20, cost(9));   // (the lookup's own earlier rounds, held: the trust warms)
    }
    for (int i = 0; i < 4; ++i) pol.observe(true, 9, 8, 20, cost(9));   // (kTrustN measured windows: trust's own bar)
    maya::ds4::SfxSkip sk = sfx_skip_round(sfx.last_match(), k, 16, 4, false, pol);
    check(sk.skip && sk.drafts >= 2 && sk.drafts <= k, "trusted: the round skips, its window the policy's pick");
    // the round's lesson at the verdict: a skipped round's verify feeds the policy like any lookup window
    pol.observe(true, sk.drafts + 1, sk.drafts, 20, cost(sk.drafts + 1));
    check(sfx_skip_round(sfx.last_match(), k, 16, 4, false, pol).skip, "the verdict observed: the next round skips");
}
}  // namespace

int main() {
    the_switch();
    the_floor_and_the_room();
    the_trust_gate();
    which_rounds_skip();
    std::printf("ds4_sfx_skip_test: %s\n", fails == 0 ? "all passed" : "FAILED");
    return fails == 0 ? 0 : 1;
}