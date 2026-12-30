// include/saguaro_qfn/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in a
// fixed-size open-addressing table, so memory is bounded (~20 bytes per history token) and appends are O(1).
// A proposal checks those candidates, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;
    /// The widest proposal count a lookup window can carry (the verify window's cap, strata/kernels' kVerifyMaxT):
    /// a proposal never holds more than window - 1 tokens, so a test against LONG_ORDER can never pass in a window
    /// of 8 or narrower - the narrowest window that can is 9 (Basalt #2403's fix's shape).
    static constexpr int LONG_ORDER = 8;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    /// The proposals that let a lookup window replace a drafter's launch (Basalt #2403): as many as the window
    /// carries (window - 1 tokens), and no more than LONG_ORDER when the window is wider.
    static constexpr int fill_tokens(int window) { return window - 1 < LONG_ORDER ? window - 1 : LONG_ORDER; }

    /// Whether a lookup proposal may replace this round's drafter launch (Basalt #2403): a long match behind the
    /// tail, proposals that fill the window (fill_tokens), and a policy that trusts the lookup.  A request whose
    /// grammar is on never skips: the grammar may prune every lookup proposal, and the launch is what leaves the
    /// neural drafts behind them.  (This tree has no grammar-carrying requests; the gate keeps the port's shape.)
    static constexpr bool replaces_launch(int match, int proposals, int window, bool policy_trusts, bool grammar) {
        return window >= 2 && !grammar && policy_trusts && match >= 2 * LONG_ORDER && proposals >= fill_tokens(window);
    }

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }
    /// Room in the index for a history of this many tokens (append makes its own).
    void reserve(size_t tokens);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

    // burst-a (SAGUARO_BURST_EDIT, default off): burst-edit lookup - the forward cursor with a re-lock bonus
    // (DankAttn's BurstEdit idea as the plan's design A gives it; no DankAttn code is ported).  The drafter
    // remembers where its last proposal's match ended (`cursor_`); after an edit the unchanged text that
    // resumes matches just past that position, and while the streak gate is up those candidates score a
    // +`kRelockBonus` within `kRelockWindow` tokens, so the lookup re-locks onto the unchanged text instead
    // of a stale match.  A much longer match still wins (the bonus is not a veto), and a candidate that is
    // not a real match (below min_match) is never lifted by it.  Off, or with the gate down: propose() is
    // exactly as before - the switch only reorders candidates, and verify keeps the output either way.
    static constexpr int kRelockWindow = 512;
    static constexpr int kRelockBonus = 16;

    /// The switch; turning it off disarms the cursor.
    void set_burst_edit(bool on) { burst_edit_ = on; if (!on) cursor_ = -1; }
    bool burst_edit() const { return burst_edit_; }
    /// The streak gate (DraftPolicy::burst_active() - back-to-back full lookup windows): the re-lock bonus
    /// is consulted only while it is up.  The cursor keeps its place across gaps.
    void set_burst_active(bool on) { burst_active_ = on; }
    bool burst_active() const { return burst_edit_ && burst_active_; }
    /// The history end of the last locked match (-1 = none yet).
    long long cursor() const { return cursor_; }

    /// Stay with the passage being copied (off by default).  The index keeps the WAYS latest places of a trigram, so in
    /// repetitive text the passage a copy comes from is often not among them.  While its distance behind the text's
    /// end still gives a match at least as long as the index's best, the proposal continues from there.
    void set_hold(bool on) { hold_ = on; gap_ = 0; }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(uint64_t key, bool insert);
    uint64_t key_at(size_t end) const;

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
    bool burst_edit_ = false;
    bool burst_active_ = false;
    long long cursor_ = -1;   // burst-a: the history end of the last locked match
    int match_at(size_t p, size_t cur) const;   // how many tokens ending at p equal those ending at cur
    bool hold_ = false;
    size_t gap_ = 0;          // set_hold: how far behind the text's end the copied passage is (0 = none)
};

}  // namespace strata::spec
