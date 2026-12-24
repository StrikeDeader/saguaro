#pragma once
// X2 (SAGUARO_QFN_PREFETCH=1; unset = nothing here exists and the engine is unchanged): the decode-side guess
// that feeds the Foresight swap space's ring (see foresight_swap.hpp for the ring, its slots and their safety rules).
//
// **WHAT THIS IS.**  While the host plans a decode window's layer L, the PCIe link sits idle until the next window's
// misses.  This asks, for the NEXT layers (L+1 .. L+ahead), which experts the conversation is likely to route but no
// cache holds, and hands them to `ForesightSwap::predict`, which copies them into the ring on each card's own copy
// stream while the CPU computes layer L.  The router output of L+1 is not known yet, so the guess reads two things
// it can know now:
//
//   * **this conversation's recent picks of the layer itself** - an expert routed at layer M in one of the last
//     `recent_win` windows (recorded from the verify windows' ids as the layers go by) is the best guess for M in the
//     next one, and it is exactly the DS4_PREFETCH shape (src/ds4: decode's guessed CPU-lane experts of the next
//     layers staged on the idle link);
//   * **the expert profile's heat** (`--expert-profile`, ranked hottest-first by tools/make_profile.py): with no
//     routing history yet - the conversation's first tokens - the ranked file is the only prior, and after it the
//     guesses fill up from it.  Recents first: heat ranks the corpus, recents rank THIS conversation.
//
// Nothing here decides an output: a guess only moves bytes into the ring.  Whether an expert is COMPUTED from a slot
// is still the host plan's `take` (a landed slot becomes a plain GPU group like a cache hit - the same expert bytes,
// the same kernels), and a guess that is wrong, or lands too late, leaves the CPU lane to compute the expert exactly
// as before.  With the switch off - or with no ring beside it - no byte moves and the token stream is unchanged.
//
// All of it is host-side bookkeeping: no CUDA call in this file or its .cpp, so the guess rule and the ring-reuse
// rule below are testable on a CPU (tests/core/qfn_prefetch_test.cpp).  Multi-GPU layer splits dispatch from one
// thread per stage, so the state lives under one mutex.
//
// X2b (the card test, 12-03) two fixes on top of the guess:
//
//   * **the solo gate**: `decoding` counts the conversations the serve loops have decoding right now (the batch
//     loop adds and removes its group's active slots around every group window; the solo paths, which by
//     themselves run one conversation at a time, leave it 0 = open).  Above 1 the `ask` hands nothing: with two
//     chats decoding, the ring's copies compete with the second chat's own expert traffic over the same link (the
//     T4's 2-chat row lost its warm-cache jump exactly there), and a guess helps nobody while it does.  Gated
//     layer steps count (`gated_count`) so the log can say the gate was what stopped the guesses.  `record` goes
//     on regardless: the recents cost nothing and carry the conversation over a quiet spell.
//
//   * **the lane plan** (`lane_plan`, wired on for a single card): the guess stops reading the router's full picks
//     plus the profile's heat and reads the CPU lane's own plan instead.  The dispatch's `record` then stamps
//     only the experts its lane is about to compute (the misses: not resident, not the PCIe share, not skipped),
//     and the list is recents WITHOUT heat.  The 9070 XT spent ~268K copies on guesses that were "not the experts
//     the CPU lane was going to compute": heat ranks a corpus rather than this conversation, and a full router-
//     pick list hands half its copies to experts the GPU computes anyway (and to tail-skipped ones nobody
//     computes) - the lane's own misses are exactly the list whose ring hit saves CPU work.  The hits say so
//     specifically: a take is counted on the CPU lane (ForesightSwap::cpu_hits) when, without the ring, the
//     window's plan would have left that expert to the lane rather than to the PCIe share.
//
// Switches (read by the serve start-up in generate.cpp): SAGUARO_QFN_PREFETCH=1 (the master switch; it also
// allocates the ring - SAGUARO_FS_SLOTS stays the way to size a ring by itself), SAGUARO_QFN_PF_LANE (X2b's lane
// plan: default auto - on for a single card, off for a layer split, peer or helper card; =0/=1 forces),
// SAGUARO_QFN_PF_RING (ring slots per
// layer and card when SAGUARO_FS_SLOTS is unset, default 2), SAGUARO_QFN_PF_AHEAD (layers past the current one,
// default 1, max 4), SAGUARO_QFN_PF_MAX (guesses handed per layer step, default 2, like DS4's DS4_PREFETCH_MAX),
// SAGUARO_QFN_PF_RANK (candidates a layer contributes, default 6, like DS4's DS4_PREFETCH_RANK), SAGUARO_QFN_PF_RECENT
// (windows a pick stays recent, default 8), SAGUARO_QFN_PF_LOG (stderr counter line every N windows, default 256,
// 0 = off).  The copy budget stays SAGUARO_FS_BUDGET (per card and finished window).
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// **THE RING'S SLOT-REUSE RULE, AS A PURE DECISION** (ForesightSwap::request_locked runs it; the test pins it).
/// One view of a slot: `used` (an expert of this layer owns it - a never-filled slot is not), `reusable` (its copy
/// has landed AND the last window that may read it finished `depth` windows ago - so reusing it cannot tear a plan
/// in flight), and `last_ref` (the finished-window count when a plan last pointed at it: how recently it was hot).
/// The choice: a never-used slot wins (the ring grows before it recycles), else the reusable slot with the smallest
/// `last_ref` - the coldest one; -1 when every owned slot is still in use or still readable.
struct RingSlotView {
    bool used;
    bool reusable;
    uint64_t last_ref;
};

inline int ring_pick_slot(const RingSlotView* v, int n) {
    for (int s = 0; s < n; ++s)
        if (!v[s].used) return s;
    int best = -1;
    uint64_t best_ref = ~0ull;
    for (int s = 0; s < n; ++s) {
        if (!v[s].used || !v[s].reusable) continue;
        if (v[s].last_ref < best_ref) { best_ref = v[s].last_ref; best = s; }
    }
    return best;
}

/// The guess itself, per serve run.  The dispatch calls `record` with the window's ids as each layer goes by, and
/// `ask` at the same point: `ask` lists the candidates for layers L+1 .. L+ahead (recents first, then heat, both
/// capped at `rank` per layer) and hands at most `max_ask` of them to `issue`, skipping any expert the `skip` says
/// a cache already holds or the ring already has on its way.  Counters under the mutex; the strings are for the
/// log and the INFO line, never for control flow.
struct QfnPrefetch {
  public:
    QfnPrefetch(int64_t layers, int64_t experts);

    int ahead = 1, max_ask = 2, rank = 6, recent_win = 8;
    uint64_t log_windows = 256;      ///< 0: the periodic stderr line stays off
    /// X2b (the lane plan): 1 = the list is the CPU lane's own recents, no heat (the dispatch records only the
    /// experts its lane is about to compute - see the hook in expert_source.cpp).  Set once at start-up (generate.cpp
    /// wires it on for a single card, SAGUARO_QFN_PF_LANE forces), read by every list; 0 = X2's rule (recents of
    /// every pick, heat behind them).
    int lane_plan = 0;

    /// The profile's heat: `ranked` as read by read_expert_profile (hottest pair first).  Keeps the first `rank`
    /// pairs of each layer as that layer's fallback candidates.  Empty = no profile: recents only.
    void set_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked);

    /// The window just planned layer `layer` with these ids (`n` entries, the window's n_tok x k, out-of-range
    /// entries ignored): stamp them as this conversation's latest picks of this layer at window `win`.  X2b's
    /// lane-plan hook passes only the ids its CPU lane is about to compute (see `lane_plan`); the stamping is the same.
    void record(int64_t layer, const int32_t* ids, int64_t n, uint64_t win);

    /// At the same layer: `issue(layer, expert)` = return true if it queued a copy of that expert;
    /// `skip(layer, expert)` = true when the expert needs no copy (a cache holds it, or the ring has it on its way).
    /// Handed candidates count as guesses whether or not they were issued.  Returns how many were handed.
    /// The call is cheap when the layers have no recents and no heat: nothing to hand, nothing counted.
    /// X2b: with more than one conversation decoding (`decoding` > 1) the ask hands nothing and counts a gated
    /// step - the copies would compete with the other conversation's own expert traffic for no gain.
    template <class Issue, class Skip>
    int ask(int64_t layer, uint64_t win, Issue&& issue, Skip&& skip) {
        if (decoding.load(std::memory_order_relaxed) > 1) {
            std::lock_guard<std::mutex> lk(mu_);
            ++gated;
            return 0;
        }
        std::lock_guard<std::mutex> lk(mu_);
        ++layer_steps;
        int handed = 0;
        for (int a = 1; a <= ahead; ++a) {
            const int64_t m = layer + a;
            if (m < 0 || m >= n_layers) break;
            cand_.clear();
            list_locked(m, win, cand_);
            for (const int32_t e : cand_) {
                if (handed >= max_ask) break;
                if (skip(m, e)) continue;
                ++guesses;
                ++handed;
                if (issue(m, e)) ++issued;
            }
        }
        if (log_windows > 0 && win >= logged_win + log_windows) {
            logged_win = win;
            log_line_locked(win);
        }
        return handed;
    }

    /// The end-of-request line (the log's counters; the ring's own numbers, its CPU-lane hits and its wasted
    /// copies ride on `ForesightSwap::report`).  The counters are start-up totals; the serve loop pairs the line
    /// with a per-request snapshot (X2b) when it wants this request's own figures per token.
    std::string report() const;

    // counters, for the serve loop's log lines (under the mutex)
    uint64_t steps() const;          ///< layer dispatches seen (n_layers per decode window)
    uint64_t guess_count() const;    ///< candidates handed to the ring
    uint64_t issued_count() const;   ///< of those, the ones a copy was queued for
    uint64_t gated_count() const;    ///< X2b: layer steps the solo gate turned down (decoding > 1)

    /// X2b (the solo gate): conversations the serve loops have decoding right now.  The batch loop adds a group
    /// window's active slots when its first stage launches and removes them when its last stage completes (or the
    /// window dies); the solo paths run one conversation at a time and leave the count where it is (0 = open).
    /// Any thread writes it, the dispatch thread reads it: a plain relaxed atomic, a gate and never a correctness
    /// question - above 1 the ask hands nothing, nothing else changes.
    std::atomic<int> decoding{0};

private:
    void list_locked(int64_t layer, uint64_t win, std::vector<int32_t>& out);   // recents first, then heat
    void log_line_locked(uint64_t win);
    mutable std::mutex mu_;
    int64_t n_layers, n_expert;
    std::vector<uint64_t> pick_at;                    ///< (layer, expert) -> last window that routed it (+1: 0 = never)
    std::vector<std::vector<int32_t>> heat;           ///< per layer: the profile's hottest, first `rank` at most
    std::vector<int32_t> cand_;                       ///< (ask's scratch: this layer's candidates, in order)
    std::vector<std::pair<uint64_t, int32_t>> rec_;   ///< (pick_at, expert) scratch for the sort
    uint64_t layer_steps = 0, guesses = 0, issued = 0, logged_win = 0, gated = 0;
};

}  // namespace strata::core
