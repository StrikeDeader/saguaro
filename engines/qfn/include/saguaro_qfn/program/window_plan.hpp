// include/saguaro_qfn/program/window_plan.hpp - the decode windows' one decision: which rows each slot puts in a window.
//
// A window carries, for every decoding slot in it, the slot's token and the drafts it verifies with it.  plan() decides
// them from the window's conditions (how many conversations decode, the rows free, the context left) and each slot's own
// state (its MTP drafts with their gate, its text for copy drafts, a short prompt still to feed).  The limits are measured
// settings; no caller has a rule of its own.  Verification keeps the output the target's whatever is planned here.
//
// Pure: no GPU, no environment read.
#pragma once

#include "saguaro_qfn/spec/controller.hpp"
#include "saguaro_qfn/spec/draft_policy.hpp"
#include "saguaro_qfn/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::program::window_plan {

inline constexpr int kMaxRows = 8;   // kVerifyMaxT

// rank-share-141 step 4: a slot is never starved - every running answer moves at least every kStarveEvery steps.
// The bound reads the member's since_row (the windows the group took without its row, the caller's bookkeeping):
// a member at the gap is not held (the SCHED-8 pause breaks) and, with more members than the window holds, the
// ones longest without a row are placed first.
inline constexpr int64_t kStarveEvery = 8;

struct Limits {
    int rows = kMaxRows;        ///< rows of a window
    int64_t max_context = 0;
    int mtp_alone = 0;          ///< MTP drafts of a conversation that decodes alone (those that clear --spec-min-p)
    int mtp_shared = 0;         ///< ... of each one beside others
    int mtp_active_max = 0;     ///< with more conversations than this no slot drafts
    int copy_drafts = 0;        ///< drafts of a window that copies earlier text (--suffix-draft); 0: never
    int copy_active_max = 0;    ///< with more conversations than this no slot copies
    int sfx_skip = 0;           ///< Basalt #2403's port (SAGUARO_SFX_SKIP): a slot whose drafter launch the lookup
                                ///< skipped carries a lookup-only window (no neural drafts); 0: never
    int rank_share = 0;         ///< rank-share-141 (SAGUARO_RANK_SHARE, the switch): the decode share's lever on -
                                ///< the draft depth follows the rank weight (plan's stretch) and the starvation
                                ///< guard stands (kStarveEvery); 0 (the default): the windows' steps are today's,
                                ///< whatever the ranks
};

/// Whether the slots draft while `active` conversations decode.
inline bool drafting(const Limits& lim, int active) { return active > 0 && active <= lim.mtp_active_max; }

/// The cells past its position a slot's next window and the drafts after it may write.
inline int64_t cells_ahead(const Limits& lim, int active) {
    if (!drafting(lim, active)) return 2;
    int drafts = active == 1 ? lim.mtp_alone : lim.mtp_shared;
    if (active <= lim.copy_active_max) drafts = std::max(drafts, lim.copy_drafts);
    return std::max(2, 1 + std::min(drafts, lim.rows - 1) + std::max(lim.mtp_alone, lim.mtp_shared));
}

/// The end cell a launch may ask for: the row at `pos` plus the widest window it can be kept from.
/// verify.cpp's host_grow_rows asks this of EVERY row of a batch window (`max_t` = the verifier's max
/// window, max_t()) - the row's K/V is read by any window that starts at it or below, so the copy must
/// back the row plus that window's whole span.  A slot's need is sized from the last row its window may
/// give it (`p + rows - 1`, rows = the window plan's row ceiling), capped at the context, so the grow
/// before the window backs what the launch will ask: a host copy short of it grows, gives way (the idle
/// conversations park) or the slot WAITS (slot_grow_or_end's BWAIT) - it never launches into a refused
/// grow.  fix-host-grow-need (ref/paul-0421.log): the base sized the need from cells_ahead, smaller than
/// this for every window the planner fills - at a page edge under the host reserve the slot looked
/// "backed", the window launched, the verifier's ask (one cell past the backed edge) was refused and the
/// engine ended (ERR: the host copy is not backed).  cells_ahead sizes the DRAFTS a window carries; this
/// sizes what the launch asks - the two are not the same figure and must not be confused.
inline int64_t launch_end_cell(int64_t pos, int max_t) { return pos + max_t + 1; }

/// ... and the end cell the draft round after it may ask of the drafter's copy, from the window's last kept row
/// (mtp.cpp's stage_round and chain_launch ask this very figure).
inline int64_t drafter_end_cell(int64_t pos, int max_t) { return pos + max_t + 2; }

/// The one cap every host-grow ASK uses: `min(end_cell, max_cells)`, the conversation's own limit - the
/// state's max_cells, which session_init sizes to --max-context (generate.cpp's every call passes
/// o.max_context), not a pool or slot figure.  qfn-ask-cap-142 (B6, B7): both asks go through this - the
/// verifier's (verify.cpp's host_grow_rows / host_grow_solo) and the drafter's (mtp.cpp's host_backed_grow).
/// The pump sizes a slot's need from slot_need below, CAPPED at the limit, so the slot is backed only to the
/// limit; an UNCAPPED ask at the very end of the context runs past that (a row's widest window reaches max_t
/// past it), and qsa_host_grow is refused by the arena's bound ("host copy is not backed") - which the pump
/// holds the slot on to its 120 s memory end instead of the verdict's `length` (CTX-2).  The cap binds only
/// at the very end of the context: an ask already <= max_cells goes on unchanged, so it never lowers a
/// legitimate ask.  Pure: no GPU, no environment read.
inline int64_t cap_host_grow_ask(int64_t end_cell, int64_t max_cells) {
    return std::min(end_cell, max_cells);
}

/// The end cell a host-grow ASK uses for a row at `pos`: launch_end_cell, capped by cap_host_grow_ask at the
/// conversation's own limit (the state's max_cells; see there).
inline int64_t host_grow_end_cell(int64_t pos, int max_t, int64_t max_context) {
    return cap_host_grow_ask(launch_end_cell(pos, max_t), max_context);
}

/// The cells a slot must have backed before its next window: what the verifier and then the drafter may ask from its
/// last possible row, `rows` - 1 past p.  `draft_max_t` 0: no drafter.  Capped at the context.
inline int64_t slot_need(int64_t p, int rows, int verify_max_t, int draft_max_t, int64_t max_context) {
    const int64_t last = p + rows - 1;
    int64_t end = launch_end_cell(last, verify_max_t);
    if (draft_max_t > 0) end = std::max(end, drafter_end_cell(last, draft_max_t));
    return std::min(end, max_context);
}

/// The cells that decide a slot's RoPE level (slot_yarn): what its window and drafts really write, not the wider span
/// the copies must back - a larger figure here moves the conversation to YaRN earlier and changes its text.
inline int64_t rope_need(const Limits& lim, int active, bool lane, int64_t p) {
    return p + (lane ? 2 + (int64_t) kMaxRows : cells_ahead(lim, active));
}

/// A slot's text, for its copy drafts: what its sessions hold, then the token its next window feeds.
class SlotText {
public:
    explicit SlotText(int min_match = 3) : drafter_(min_match, 64, 0) {}

    /// Brought up to `ids` and `next`.  `request` names the answer: within one the text only grows; a new one keeps the
    /// index when it continues the text it was made from.
    void follow(std::span<const int32_t> ids, int32_t next, int64_t request) {
        const std::vector<int32_t>& h = drafter_.history();
        const bool grows = request == request_ ? h.size() <= ids.size() + 1
                                               : h.size() <= ids.size() && std::equal(h.begin(), h.end(), ids.begin());
        if (!grows) drafter_.reset();
        request_ = request;
        const size_t have = drafter_.size();
        if (have > ids.size()) return;
        drafter_.append(ids.data() + have, ids.size() - have);
        drafter_.append(next);
    }
    spec::SuffixDrafter& drafter() { return drafter_; }

private:
    spec::SuffixDrafter drafter_;
    int64_t request_ = -1;
};

/// One slot as a window finds it.
struct Slot {
    int slot = 0;                        ///< its number
    bool active = false;
    int rank = spec::kRankDefault;       ///< its request's base rank 0-9 (P5 item 4, SCHED-6/8: the decode
                                         ///< share and the idle-time rule; the default 5 = today's behaviour)
    int64_t since_row = 0;               ///< rank-share-141 step 4: the windows the group took without this
                                         ///< member's row (0: its last window carried it) - the starvation
                                         ///< guard's figure (kStarveEvery); the caller keeps it, plan() only reads it
    int32_t x = 0;                       ///< the token it feeds, at position p
    int64_t p = 0;
    int64_t left = 0;                    ///< tokens to its max_new
    const int32_t* draft = nullptr;      ///< its MTP drafts ...
    int n_draft = 0;                     ///< ... how many there are (0: none ready)
    int n_sure = 0;                      ///< ... and how many of them clear --spec-min-p
    spec::SuffixDrafter* text = nullptr; ///< its text (SlotText, followed); null: no copy drafts
    const int32_t* prompt = nullptr;     ///< a short prompt fed as rows: its tokens from p on (x is not read)
    int64_t n_prompt = 0;
};

struct Plan {
    int S = 0;                           ///< rows
    int rows[kMaxRows] = {};             ///< row -> slot
    int32_t tok[kMaxRows] = {};
    int64_t pos[kMaxRows] = {};
    int first[kMaxRows] = {};            ///< member t's first row (-1: not in the window)
    int n[kMaxRows] = {};                ///< ... and its rows
    bool copy[kMaxRows] = {};            ///< ... its drafts copy earlier text
    int match[kMaxRows] = {};            ///< ... after a match this long
    int active = 0;                      ///< members in the window
    bool drafts = false;                 ///< some member has more than one row
};

/// The window of `count` members (at most kMaxRows) while `active` conversations decode in all.  Every live member gets
/// its token's row; prompt rows come next, in order; what is left is shared out by the rank weight (SCHED-6, P5 item 4:
/// w(r) = 2^((r-5)/2) - and the one-per-member-in-turn round-robin this has always been while every member carries
/// the same rank).  A rank-0 member's decode is paused while a rank >= 1 member decodes beside it (SCHED-8: rank 0
/// runs in idle time only - the request that arrived is paused at the next window; its prompt read is not, admission
/// having gated it already); it takes its rows back on a window where no rank >= 1 decodes beside it.
/// With the switch on (lim.rank_share, SAGUARO_RANK_SHARE) and the ranks differing, a member's shared draft depth
/// stretches by its weight's share of the mean (rank-share-141, SCHED-6's step-level share): the higher rank drafts
/// deeper into the window's slack, the lower ranks keep today's width; off, or every rank equal, the steps are
/// today's whatever the ranks.  With the switch on a slot is never starved either (rank-share-141 step 4): the
/// SCHED-8 pause breaks at kStarveEvery windows without a row, and members beyond the window's rows place
/// longest-idle first - every running answer moves at least every kStarveEvery steps.
inline Plan plan(const Limits& lim, int active, const Slot* members, int count, const spec::DraftPolicy& policy) {
    Plan P;
    const int max_rows = std::min(lim.rows, kMaxRows);
    // rank-share-141 step 4: more members than the window holds - with the switch on, the ones longest without a
    // row are placed first (a stable order: ties keep the input's), so the window rotates by need and no running
    // answer sits out past the guard; off, the truncation is today's (the first members in the input's order).
    Slot picked[kMaxRows];
    if (count > kMaxRows) {
        if (lim.rank_share != 0) {
            std::vector<int> idx((size_t) count);
            for (int t = 0; t < count; ++t) idx[(size_t) t] = t;
            std::stable_sort(idx.begin(), idx.end(),
                             [&](int a, int b) { return members[(size_t) a].since_row > members[(size_t) b].since_row; });
            for (int t = 0; t < kMaxRows; ++t) picked[(size_t) t] = members[(size_t) idx[(size_t) t]];
        } else {
            for (int t = 0; t < kMaxRows; ++t) picked[(size_t) t] = members[(size_t) t];
        }
        members = picked;
    }
    count = std::min(count, kMaxRows);
    const bool on = drafting(lim, active);
    int rank_hi = 0;                                        // SCHED-8: active members at a rank >= 1
    for (int t = 0; t < count; ++t)
        if (members[t].active && members[t].rank > spec::kRankMin) ++rank_hi;
    int32_t copied[kMaxRows][kMaxRows] = {};
    int want[kMaxRows] = {}, give[kMaxRows] = {}, live = 0;
    bool paused[kMaxRows] = {};
    // SCHED-8: a rank-0 member's decode is paused while any rank >= 1 decodes beside it - no rows, and it takes
    // no window budget (it is not decoding).  Its prompt read (n_prompt > 0) is never paused.  rank-share-141
    // step 4: with the switch on, the guard bounds the pause - a member at kStarveEvery windows without a row
    // is not paused (it goes on, slower: one window in eight, never frozen); off, the pause stands unbounded.
    for (int t = 0; t < count; ++t) {
        const Slot& s = members[t];
        if (s.active && s.rank == spec::kRankMin && s.n_prompt <= 0 && rank_hi > 0 &&
            !(lim.rank_share != 0 && s.since_row >= kStarveEvery))
            paused[t] = true;
    }
    // rank-share-141 step 3 (SCHED-6's step-level share, the SAGUARO_RANK_SHARE switch): the stretch factors -
    // each drafting member's weight over the mean weight of the members that can draft this window (active, not
    // paused, no prompt rows left, with MTP drafts).  Every weight equal (every request at one rank - the
    // feature-neutral case): no factors at all, today's caps; the switch off: no factors either.  A member's
    // shared draft cap then stretches by its factor into the window's slack - never below today's cap (the lower
    // ranks keep exactly today's width; the scarce rows still split by the weight through split_by_rank below),
    // never above the alone width (the drafter already prepares that many drafts per slot - generate.cpp's
    // set_max_drafts - and cells_ahead/slot_need span 1 + max(mtp_alone, mtp_shared), so the stretched window
    // stays inside the grow/RoPE sizing: one code path, no second sizing).
    double factor[kMaxRows] = {};
    if (lim.rank_share != 0 && on) {
        int n_el = 0;
        double w0 = 0.0, sum = 0.0;
        bool all_same = true;
        for (int t = 0; t < count; ++t) {
            const Slot& s = members[t];
            if (!s.active || paused[t] || s.n_prompt > 0 || s.n_draft <= 0) continue;
            const double w = spec::rank_share_weight(s.rank);
            if (n_el == 0) w0 = w;
            else if (w != w0) all_same = false;
            sum += w;
            ++n_el;
        }
        if (n_el > 0 && !all_same) {
            const double mean = sum / n_el;
            for (int t = 0; t < count; ++t) {
                const Slot& s = members[t];
                if (!s.active || paused[t] || s.n_prompt > 0 || s.n_draft <= 0) continue;
                factor[t] = spec::rank_share_weight(s.rank) / mean;
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const Slot& s = members[t];
        if (!s.active || paused[t]) continue;
        ++live;
        if (s.n_prompt > 0) {
            want[t] = (int) std::clamp<int64_t>(std::min(s.n_prompt - 1, lim.max_context - s.p - 1), 0, kMaxRows);
            continue;
        }
        // a window of k drafts emits up to k + 1 tokens and its last row needs p + k + 2 <= max_context
        const int64_t room = std::clamp<int64_t>(std::min(s.left - 1, lim.max_context - s.p - 2), 0, kMaxRows);
        // Basalt #2403's port (SAGUARO_SFX_SKIP): a slot whose drafter launch the lookup skipped has no neural
        // drafts, but its text still proposes - the lookup carries the window (the policy decides, with no MTP
        // window to weigh it against).  The switch off, a slot without drafts takes no rows past its token's.
        const bool lookup_alone = s.n_draft <= 0 && lim.sfx_skip > 0 && s.text != nullptr && active <= lim.copy_active_max;
        if (!on || (s.n_draft <= 0 && !lookup_alone)) continue;
        int cap = active == 1 ? lim.mtp_alone : lim.mtp_shared;
        if (factor[t] > 1.0 && lim.mtp_alone > cap)   // (rank-share-141: the stretch, into the window's slack)
            cap = std::max(cap, std::min((int) std::lround(cap * factor[t]), lim.mtp_alone));
        int w = s.n_draft > 0 ? (active == 1 ? std::min(s.n_sure, cap) : std::min(s.n_draft, cap)) : 0;
        if (s.text != nullptr && active <= lim.copy_active_max) {
            const int k = s.text->propose(std::min(lim.copy_drafts, max_rows - 1), copied[t]);
            P.match[t] = s.text->last_match();
            // the MTP's own first guess has to agree - unless there are no drafts to disagree with (a skipped launch)
            if (k > 0 && (s.n_draft <= 0 || copied[t][0] == s.draft[0])) {
                const spec::DraftPolicy::Pick pick = policy.choose(1 + w, k, P.match[t]);
                if (pick.lookup) { P.copy[t] = true; w = pick.t - 1; }
            }
        }
        want[t] = (int) std::min<int64_t>(w, room);
    }
    int budget = max_rows - live;
    for (int t = 0; t < count && budget > 0; ++t)
        if (members[t].active && members[t].n_prompt > 0) {
            give[t] = std::min(want[t], budget);
            budget -= give[t];
        }
    // SCHED-6 (P5 item 4): what is left splits by the rank weight w(r) = 2^((r-5)/2) - the split_by_rank of
    // the controller, the round-robin this has always been while every member carries the same rank.
    if (budget > 0) {
        std::vector<int> wv, rv;
        for (int t = 0; t < count; ++t)
            if (members[t].active && members[t].n_prompt <= 0 && want[t] > 0) {
                wv.push_back(want[t]);
                rv.push_back(members[t].rank);
            }
        const std::vector<int> share = spec::split_by_rank(budget, wv, rv);
        size_t i = 0;
        for (int t = 0; t < count && budget > 0; ++t)
            if (members[t].active && members[t].n_prompt <= 0 && want[t] > 0) {
                give[t] += share[i];
                budget -= share[i];
                ++i;
            }
    }
    for (int t = 0; t < count; ++t) {
        const Slot& s = members[t];
        P.first[t] = -1;
        if (!s.active || paused[t] || P.S >= max_rows) continue;
        P.first[t] = P.S;
        P.n[t] = 1 + give[t];
        ++P.active;
        for (int j = 0; j <= give[t]; ++j, ++P.S) {
            P.rows[P.S] = s.slot;
            P.tok[P.S] = s.n_prompt > 0 ? s.prompt[j] : j == 0 ? s.x : P.copy[t] ? copied[t][j - 1] : s.draft[j - 1];
            P.pos[P.S] = s.p + j;
        }
        P.drafts = P.drafts || give[t] > 0;
    }
    return P;
}

/// The rows a slot keeps of its `n_rows`: its token's, then each draft the target picked (pick[k - 1] == tok[k]), up to an
/// end-of-turn pick, its max_new and the context's end; a stopped slot keeps its token's row alone.
inline int accepted(int n_rows, const int32_t* pick, const int32_t* tok, const bool* eos, bool stop, int64_t produced,
                    int64_t max_new, int64_t p, int64_t max_context) {
    if (stop) return 1;
    int k = 1;
    while (k < n_rows && pick[k - 1] == tok[k] && !eos[k - 1] && produced + k + 1 <= max_new && p + k + 2 <= max_context)
        ++k;
    return k;
}

/// A draft round with `n` drafts landed has all the windows after it can take: `after` past the first draft below `sure`,
/// or past `most` when they all clear it.  Asked as each draft lands, so that first one is `after` places back.
template <class Prob>
inline bool round_ends(int n, int after, int most, float sure, Prob&& prob) {
    return after > 0 && n > after && (n - after > most || prob(n - 1 - after) < sure);
}

}  // namespace strata::program::window_plan
