// src/ds4/ds4_sfx_skip.hpp - SAGUARO_DS4_SFX_SKIP's round decision: may this round's DSpark block draft launch
// be skipped for the prompt lookup's proposal?  (Basalt #2403's port - QFN's SAGUARO_SFX_SKIP; the plan:
// PLAN-ds4-lookup-skip.md brief 4.)  Pure: no GPU, no environment read - the switch, the drafter's mode and the
// round's numbers are the caller's (round(), ds4_main.cpp).
//
// The skip replaces a round's DSpark block draft launch with the lookup's proposal: the gate is Basalt #2403's
// (SuffixDrafter::replaces_launch - the match floor, the window's own room) over DS4's own trust
// (DraftPolicy::trust: its measured lookup windows at lookup_rate >= kTrustQ = 0.90, and choose() taking the
// lookup over the drafter's window of t_mtp rows), and the window the skipped round verifies is the policy's
// with no MTP window to weigh it against - QFN's window_plan's lookup_alone shape (its choose(1 + w, ...) with
// w = 0, the skipped slot having no neural drafts to disagree with).  Verification is exact for any window: the
// tokens verify keeps do not change, so the greedy answers are byte-equal on vs off - the switch moves speed
// only.  Drawn drafts (DS4_DSPARK_SAMPLE=1) keep their launch, as the lookup-beside path keeps its choice off
// them.
#pragma once

#include "saguaro/spec/draft_policy.hpp"
#include "saguaro/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdlib>

namespace maya::ds4 {

/// The switch's reading: SAGUARO_DS4_SFX_SKIP=1 on, any other value or unset off (QFN's SAGUARO_SFX_SKIP's).
inline bool sfx_skip_env(const char* value) { return value != nullptr && std::atoi(value) == 1; }

/// One round's verdict: skip false - the DSpark draft launch runs as it would without the switch; skip true -
/// the round verifies `drafts` of the lookup's proposals alone (the window's own room, the policy's pick).
struct SfxSkip {
    bool skip = false;
    int drafts = 0;
};

/// `match`: the lookup's match length; `proposals`: its proposal count (0: none); `window`: the round's rows
/// (the room its verify window has); `t_mtp`: the drafter's window the last round offered (the gate's MTP side;
/// 0 before any); `sampled`: whether this round's drafts would be drawn from the drafter's distribution.
inline SfxSkip sfx_skip_round(int match, int proposals, int window, int t_mtp, bool sampled,
                              const maya::spec::DraftPolicy& policy) {
    SfxSkip r;
    if (sampled || proposals <= 0) return r;
    // Basalt #2403's gate over DS4's trust: the match floor, the window's own room, and a policy that trusts
    // the lookup (its measured windows at lookup_rate >= kTrustQ, choose() taking the lookup over the drafter's)
    if (!maya::spec::SuffixDrafter::replaces_launch(match, proposals, window,
                                                    policy.trust(t_mtp, proposals, match)))
        return r;
    // the skipped window: the policy's, with no MTP window to weigh it against (window_plan's lookup_alone)
    const maya::spec::DraftPolicy::Pick pick = policy.choose(1, proposals, match);
    if (!pick.lookup || pick.t <= 1) return r;
    r.skip = true;
    r.drafts = std::min(pick.t - 1, proposals);
    return r;
}

}  // namespace maya::ds4