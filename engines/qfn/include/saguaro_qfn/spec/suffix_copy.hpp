// include/saguaro_qfn/spec/suffix_copy.hpp - the copy-ahead gate for the DFlash2 drafter (Strata's 7afbfa4, PR #9326).
//
// When the suffix drafter already proposes the next round's window from history - a match of at least the gate -
// the DFlash2 neural drafter's forward pass would be thrown away: the round's draft is DEFERRED to the round's
// start, where decide_deferred_suffix_window() resolves it - the copied continuation takes the window (up to the
// DFlash2 cap, without letting DraftPolicy veto the saved pass), or the policy's own lookup width is honored, or
// the draft is made then from the same taps.  100% lossless: the target verify accepts/rejects identically, and
// the deferred rows reach the drafter's ring through context() when the copy is taken.  The gate's concept is
// inspired by GPTware TensorFold (Copyright 2026 GPTware / TensorFold contributors, Apache-2.0).
//
// The engine's one switch is SAGUARO_DF2_FASTDRAFT (default off); the gate is the build default's 8 tokens
// (Strata's).  Strata's shadow-skip / last_source machinery has no counterpart here (this tree's suffix
// drafter has no match sources), so the decision takes no source.  Pure: no device types, no environment read
// beyond the one string the caller passes.
#pragma once

#include <algorithm>
#include <cstdlib>

namespace strata::spec {

/// The copy-ahead gate: the match must be at least `min_match` tokens and the lookup must propose something
/// (Strata's skip_draft_for_lookup, without the shadow-source branch this tree has no use for).
inline bool skip_draft_for_copy_ahead(int min_match, int lookup_k, int match) {
    return min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// The engine's one switch (SAGUARO_DF2_FASTDRAFT): on with "1", off unset or anything else - the house
/// idiom the other SAGUARO_DF2_* switches read with (pure for the unit test).
inline bool df2_fastdraft_from_str(const char* e) {
    return e != nullptr && e[0] == '1';
}

/// The copy-ahead gate's build default: 8 tokens of match (Strata's STRATA_SUFFIX_GATE default).
inline constexpr int kSuffixCopyGate = 8;

struct SuffixCopyDecision {
    bool take_copy = false;
    int window_t = 1;
};

/// Resolve a deferred DFlash2 round when a suffix match triggered skip_draft_for_copy_ahead:
/// - If DraftPolicy already chose a lookup window (`policy_lookup`), honor its width (up to `max(cap_df2, cap_lookup)`).
/// - Otherwise, if copy-ahead (`copy_ahead_on`) is enabled and the match meets `copy_gate`, take the copied
///   continuation directly up to `cap_df2` without letting DraftPolicy veto the saved DFlash2 pass.
/// An empty decision (take_copy false) means the deferred draft is made now, from the same taps.
inline SuffixCopyDecision decide_deferred_suffix_window(bool copy_ahead_on, int copy_gate, int cap_df2, int cap_lookup,
                                                        int lookup_k, int match, bool policy_lookup, int policy_t) {
    if (lookup_k <= 0) return {};
    const int wide_cap = std::max(1, std::max(cap_df2, cap_lookup));
    if (policy_lookup && policy_t > 1) {
        return {true, std::clamp(policy_t, 2, wide_cap)};
    }
    if (copy_ahead_on && skip_draft_for_copy_ahead(copy_gate, lookup_k, match)) {
        const int t = std::min(std::max(1, cap_df2), lookup_k + 1);
        if (t > 1) return {true, t};
    }
    return {};
}

}  // namespace strata::spec