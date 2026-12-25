#pragma once

// include/saguaro_qfn/program/conv_identity.hpp - the engine's continuation identity and placement
// (PLAN-migration P5 item 5; ref/SPEC-saguaro.md LIFE-I5, LIFE-I6, SCHED-3; ref/DECISIONS.md D-003;
// ref/ARCH-saguaro.md 1.1's ownership table: "Row choice, prefix reuse, identity" -> the engine).
//
// D-003: the engine owns placement and prefix reuse; the server sends tokens + rank + a conversation id
// hint and never picks a row; the engine reports slot, reused, tier and the mode.  serve/qfn_engine.py's
// pick_slot (and its tests) are deleted with this: the scheme below is that code's, as pure decisions over
// the engine's own state.  The conversation table is PLAN-conversation-identity's (a request continues a
// conversation iff its prompt, minus the open reply's generation tail, starts with exactly that
// conversation's history at the end of its last turn; longest match wins; none is a new conversation; the
// table is an LRU of <= 64).  The slot choice is pick_slot's order over the slots' held streams: the
// longest start of the prompt wins - the engine's turn-checkpoint rule of #2518 - then the pipelined
// groups' spreading (a hole below a busy slot of the group first, #793), then an edited chat's own slot,
// then an empty slot before evicting a held one, then the least recently used.
//
// The identity is by continuation, never by an opening: two chats that share only the system prompt match
// nothing of each other (the 11-20 fix - three agents merged into one Monitor row).  The server's
// conversation id is a lookup hint and a display key only (LIFE-I5); it is never the match.
//
// Header-only: token arithmetic and a table, no device state, no clock, no env - conv_identity_test.cpp
// walks the fixtures by hand (agent turns, a branch, a new chat with the same system prompt).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::conv_identity {

/// The mode a request runs in, decided by the match and reported on the wire (LIFE-I6).
enum Mode {
    kNew = 0,       ///< no conversation it continues: a new one (its opening may still share a prefix)
    kContinue = 1,  ///< its prompt starts with exactly a known conversation's history: that conversation
    kBranch = 2,    ///< no exact match, but it shares a deep start with a known conversation and diverges
                    ///  within its history: an edited chat, a fork - the state serves the shared part
};

inline const char* mode_name(Mode m) {
    switch (m) {
        case kContinue: return "continue";
        case kBranch: return "branch";
        default: return "new";
    }
}

/// The conversation table's bound (PLAN-conversation-identity: candidates are an LRU of <= 64).
constexpr int64_t kMaxRecords = 64;

/// The turn checkpoint's token: <|im_start|>, the engine's default --turn-token (QE's TURN_ID; its turn
/// checkpoint sits at the last one).
constexpr int32_t kTurnToken = 248045;

/// An edited chat shares at least this much of what its slot holds (QE's EDIT_KEEPS): two chats that share
/// only a long system prompt and tools stay below it and are not each other's branches.
constexpr double kEditKeeps = 0.75;

/// A held prefix shorter than this is not worth taking when several groups are asked for (QE's
/// SLOT_PREFIX_MIN).
constexpr int64_t kPrefixMin = 512;

/// The history's hash: FNV-1a 64 over the history's int32 bytes - the engine-side counterpart of
/// serve/server.py's conv_hist_hash (blake2b of the same bytes, digest_size 8).  The engine's table is its
/// own: the two hashes never meet, each is a hash of a conversation's history (LIFE-I5).
inline uint64_t hist_hash(const int32_t* ids, int64_t n) {
    uint64_t h = 1469598103934665603ull;   // FNV-64 offset basis
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t v = (uint32_t) ids[i];
        h = (h ^ (v & 0xffu)) * 1099511628211ull;
        h = (h ^ ((v >> 8) & 0xffu)) * 1099511628211ull;
        h = (h ^ ((v >> 16) & 0xffu)) * 1099511628211ull;
        h = (h ^ ((v >> 24) & 0xffu)) * 1099511628211ull;
    }
    return h;
}

/// One conversation the engine knows.  `hint` is the server's conversation id (a lookup hint and display
/// key only, LIFE-I5); `hist_len`/`hash` are the history at the end of its last turn - the turn's prompt
/// as the engine saw it (LIFE-I5: the part a client re-sends byte-for-byte); `slot` the slot holding its
/// state (-1: the engine gave it back); `turbo` its mode - exact or Turbo, and the caches never cross
/// (D-034); `stamp` the last use (the table's LRU order).
struct Record {
    int64_t hint = 0;
    int64_t hist_len = 0;
    uint64_t hash = 0;
    int slot = -1;
    bool turbo = false;
    uint64_t stamp = 0;
};

/// The conversation table: at most kMaxRecords conversations, the least recently used (the smallest stamp)
/// leaving first.  A request's conversation is found by its prompt's start alone (the hash of its first
/// hist_len tokens must equal the record's); the hint only breaks a tie between two records of the same
/// length, so a restarted server's new ids never orphan a conversation whose state the engine still holds
/// ("id survives restart": the table is per engine process - a new engine process holds nothing, as
/// TurnReuse's is - and a request whose conversation id the server reissues finds its conversation by its
/// prompt again).
struct Table {
    std::vector<Record> records;

    /// The record a request continues: the one whose history `prompt` (minus the open reply's generation
    /// tail `gen_tail`) starts with exactly, in the same mode (`turbo`).  The longest match wins; a tie the
    /// record whose hint is the request's, then the newest.  -1 when nothing matches - a new chat sharing
    /// only the opening matches nothing (the 11-20 fix), and neither does a chat of the other mode.
    int64_t find(const int32_t* prompt, int64_t n, int64_t gen_tail, int64_t hint, bool turbo) const {
        const int64_t m = n - gen_tail;                       // the prompt's history part
        int64_t best = -1, best_len = 0;
        bool best_hint = false;
        uint64_t best_stamp = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            const Record& r = records[i];
            if (r.hist_len <= 0 || r.hist_len > m || r.turbo != turbo) continue;
            if (hist_hash(prompt, r.hist_len) != r.hash) continue;
            const bool hint_match = (r.hint == hint);
            if (best < 0 || r.hist_len > best_len ||
                (r.hist_len == best_len && hint_match && !best_hint) ||
                (r.hist_len == best_len && hint_match == best_hint && r.stamp > best_stamp)) {
                best = (int64_t) i;
                best_len = r.hist_len;
                best_hint = hint_match;
                best_stamp = r.stamp;
            }
        }
        return best;
    }

    /// After a turn (or an admission - the caller's choice; the history is the prompt either way): this
    /// conversation's history becomes `hist_len` tokens of the request's prompt.  A record under the
    /// request's hint advances (a fork's first branch advances it, the second no longer matches -
    /// PLAN-conversation-identity); a new conversation is inserted.  Over the bound the least recently
    /// used leaves.  `hist_len` <= 0 records nothing (nothing to key by); an anonymous request (hint 0)
    /// is keyed by its prompt alone and inserts.
    void note(int64_t hint, int64_t hist_len, uint64_t hash, int slot, bool turbo, uint64_t stamp) {
        if (hist_len <= 0) return;
        if (hint != 0) {
            for (Record& r : records) {
                if (r.hint != hint) continue;
                r.hist_len = hist_len;
                r.hash = hash;
                r.slot = slot;
                r.turbo = turbo;
                r.stamp = stamp;
                return;
            }
        }
        records.push_back(Record{hint, hist_len, hash, slot, turbo, stamp});
        while ((int64_t) records.size() > kMaxRecords) {
            size_t v = 0;                                      // the least recently used
            for (size_t i = 1; i < records.size(); ++i)
                if (records[i].stamp < records[v].stamp) v = i;
            records.erase(records.begin() + (std::ptrdiff_t) v);
        }
    }

    /// The engine gave a slot's state back (BIDLE, an eviction, #879's flush): the conversations keyed to
    /// it leave with it - their state is gone, and a match would promise a reuse the engine cannot serve.
    void forget_slot(int slot) {
        for (size_t i = 0; i < records.size();) {
            if (records[i].slot == slot) records.erase(records.begin() + (std::ptrdiff_t) i);
            else ++i;
        }
    }
};

/// One slot's view for the placement decision - the engine's bs[] projected to what pick_slot read (the
/// slot tables): pure, so the decision is testable without a device.  `busy`: a request is in it (active,
/// reading, queued, or reserved for a next pass).  `held`: the tokens its sessions hold - the prompt and
/// every token a window fed, kept when the request ends (BSlot.ids; empty when it holds nothing).
/// `group`: its pipeline group (slot / per_group, as the driver's slot_group).  `used`: the last use (the
/// LRU's order).  The slots are given in natural order - slots[i].slot == i, as the engine's bs[] is - and
/// decided() considers them in the spreading order (0, gs, 2gs, .., 1, gs+1, ..) itself, ties taking the
/// first in that order.
struct SlotView {
    int slot = -1;
    bool busy = false;
    const std::vector<int32_t>* held = nullptr;
    int group = 0;
    uint64_t used = 0;
    bool full = false;   ///< it holds a conversation that may serve nothing here (`held` null): not an empty slot
};

/// What of `prompt` the slot's held stream serves (QE's _held_of, the engine's own rule): the whole held
/// stream when this prompt continues it, else its turn checkpoint - the engine takes one at the last
/// <|im_start|> of a prompt (the next request of the chat renders the history again, but not the reply it
/// decoded or the assistant header), so a prompt that agrees with the held tokens up to there is that
/// chat's next turn too (#2518: it was only found by the engine's own source search, after pick_slot had
/// sent it to another slot and the request in that slot had overwritten the chat whose cache the next one
/// needed).  0 when the held stream serves nothing.
inline int64_t held_prefix(const std::vector<int32_t>& held, const std::vector<int32_t>& prompt) {
    if (held.empty()) return 0;
    if ((int64_t) held.size() < (int64_t) prompt.size() &&
        std::equal(held.begin(), held.end(), prompt.begin()))
        return (int64_t) held.size();
    int64_t k = 0;
    for (int64_t i = (int64_t) held.size() - 1; i >= 0; --i)
        if (held[(size_t) i] == kTurnToken) { k = i; break; }
    if (k <= 0 || k >= (int64_t) prompt.size()) return 0;
    for (int64_t i = 0; i < k; ++i)
        if (prompt[(size_t) i] != held[(size_t) i]) return 0;
    return k;
}

/// How many tokens `prompt` shares with the held stream when it is that chat edited or asked again (QE's
/// _edited_prefix), else 0: an edited chat shares at least kEditKeeps of what the slot holds (and at least
/// kPrefixMin - two chats that share only a long system prompt and tools stay below it), then the longest
/// common prefix from there.  An edited chat goes on in this slot, from this slot's own state - elsewhere
/// the state is copied first and the slot's memory is taken a second time.
inline int64_t edited_prefix(const std::vector<int32_t>& held, const std::vector<int32_t>& prompt) {
    if (held.empty()) return 0;
    const int64_t lo = (int64_t) (kEditKeeps * (double) held.size());
    const int64_t hi = std::min((int64_t) held.size(), (int64_t) prompt.size());
    if (lo < kPrefixMin || lo > hi) return 0;
    for (int64_t i = 0; i < lo; ++i)
        if (prompt[(size_t) i] != held[(size_t) i]) return 0;
    int64_t v = lo;
    while (v < hi && prompt[(size_t) v] == held[(size_t) v]) ++v;
    return v;
}

/// The decision for one request: the mode (LIFE-I6), the record it continues (the table's index, -1:
/// none), the slot it goes to (-1: every slot busy - the request waits, SCHED-3), the tokens the slot's
/// state serves (the placement's figure; the engine's read reports the real one), and for a branch the
/// depth of the shared prefix - where the prompt diverges from the history it was matched against.
struct Decision {
    Mode mode = kNew;
    int64_t record = -1;
    int slot = -1;
    int64_t reused = 0;
    int64_t branch_at = -1;
};

/// The decision, in today's order (pick_slot's, over the engine's own state):
///   1. the conversation the table matches (the prompt's exact start, same mode): continue - the mode is
///      the identity's, the slot the placement's;
///   2. with pipelined groups running (gs > 1) and no slot kept (INFO slot_keep=1): the requests spread
///      over the groups - a hole below a busy slot of the same group first (#793: least-recently-used
///      picks left leading holes that cost a whole row each), then the spreading order; the engine keeps
///      no pipelined slot as a conversation cache, so a held prefix must not pull a request into one and
///      the held streams are not looked at.  With slot admission on (INFO slot_admit=1) the hole's group
///      would wait for the slot's whole read (its window writes the slot), so a slot above the busy ones
///      of its group is taken first instead;
///   3. the free slot whose held stream is the longest start of the prompt (the turn-checkpoint rule,
///      #2518) - taken when it reaches the threshold (kPrefixMin with several groups asked for, else any
///      start); an edited chat with no table match is a branch, its slot's own;
///   4. the group with the fewest busy slots, then an edited chat's own slot (the closest of the versions);
///   5. an empty slot before evicting a held one, then the least recently used.
/// `groups` the group count asked for (1: off - the busy counts are all zero), `gs` the slots per group
/// while the groups run (0: not running), `keep` the engine keeps its idle slots (SAGUARO_PIPED_MTP),
/// `admit` an admission's prompt is read beside the slots on its own lines (SAGUARO_SLOT_ADMIT).
inline Decision decide(const std::vector<int32_t>& prompt, int64_t hint, bool turbo,
                       Table& table, const std::vector<SlotView>& slots, int groups, int gs, bool keep,
                       bool admit) {
    Decision d;
    const size_t n = slots.size();
    // the consideration order: the spreading order (0, gs, 2gs, .., 1, gs+1, .. - the driver's
    // slot_order), so requests spread over the pipeline's groups; the natural order when the groups are
    // off (or not running).  The slots are given in natural order (slots[i].slot == i).
    std::vector<size_t> ord;
    ord.reserve(n);
    if (gs > 0 && groups > 1) {
        for (int t = 0; t < gs; ++t)
            for (int g = 0; g < groups; ++g) {
                const int b = g * gs + t;
                if (b >= 0 && b < (int) n) ord.push_back((size_t) b);
            }
    }
    if (ord.size() != n) {
        ord.clear();
        for (size_t i = 0; i < n; ++i) ord.push_back(i);
    }
    std::vector<size_t> free;
    for (size_t i : ord)
        if (!slots[i].busy) free.push_back(i);
    if (free.empty()) return d;                       // every slot busy: the request waits (SCHED-3)

    // 1. the conversation the table matches (LIFE-I5): the identity, whatever the placement below picks.
    const int64_t rec = table.find(prompt.data(), (int64_t) prompt.size(), 0, hint, turbo);
    if (rec >= 0) {
        d.record = rec;
        d.mode = kContinue;
    }

    // 2. pipelined groups running (gs > 1) and no slot kept: the requests spread over the groups - a hole
    //    below a busy slot of the same group first (#793: least-recently-used picks left leading holes that
    //    cost a whole row each), then the spreading order (the slots' given order).  The engine keeps no
    //    pipelined slot as a conversation cache (its pad row writes the slot), so a held prefix must not
    //    pull a request into a hole-making slot: the held streams are not looked at here at all.  With slot
    //    admission the hole's group would wait for the slot's whole read (its window writes the slot), so a
    //    slot above the busy ones of its group is taken first instead.
    if (gs > 1 && !keep) {
        auto fills_hole = [&](size_t i) -> bool {
            const int64_t b = slots[i].slot;
            const int64_t g0 = b - b % gs;
            for (size_t j = 0; j < n; ++j)
                if (slots[j].busy) {
                    const int64_t x = slots[j].slot;
                    if (x > b && x < g0 + gs) return true;
                }
            return false;
        };
        // the first free slot that fills a hole (or, with slot admission, does not), in the spreading order
        size_t chosen = (size_t) -1;
        for (size_t i : free)
            if (fills_hole(i) != admit) { chosen = i; break; }
        if (chosen == (size_t) -1) chosen = free.front();
        d.slot = slots[chosen].slot;
        return d;
    }

    // 3. the longest held start among the free slots (the threshold: kPrefixMin with several groups asked
    //    for, else any start - pick_slot's, as before).
    auto held_of = [&](size_t i) -> int64_t {
        return slots[i].held != nullptr ? held_prefix(*slots[i].held, prompt) : 0;
    };
    size_t best = free.front();
    for (size_t i : free)
        if (held_of(i) > held_of(best)) best = i;
    const int64_t best_held = held_of(best);
    if (best_held >= (groups > 1 ? kPrefixMin : 1)) {
        d.slot = slots[best].slot;
        d.reused = best_held;
        if (rec < 0) {
            // no conversation it continues: a chat edited or asked again is a branch of the state it
            // shares - it diverges within the held stream, so the state serves the shared part and the
            // conversation is new from here on; a prompt that runs through the whole held stream with no
            // record (a restart's first request) is a new conversation whose prefix is still served.
            const int64_t e = slots[best].held != nullptr ? edited_prefix(*slots[best].held, prompt) : 0;
            if (e > 0 && e < (int64_t) slots[best].held->size()) {
                d.mode = kBranch;
                d.branch_at = e;
                d.reused = e;
            }
        }
        return d;
    }

    // 4. the group with the fewest busy slots, then an edited chat's own slot (the closest of the
    //    versions) - pick_slot's, over the free slots of the least busy group.
    auto busy_in = [&](size_t i) -> int {
        if (groups <= 1) return 0;
        int c = 0;
        for (size_t j = 0; j < n; ++j)
            if (slots[j].busy && slots[j].group == slots[i].group) ++c;
        return c;
    };
    int least = busy_in(free.front());
    for (size_t i : free) least = std::min(least, busy_in(i));
    size_t edited = free.front();
    int64_t edited_at = -1;
    for (size_t i : free) {
        if (busy_in(i) != least) continue;
        const int64_t e = slots[i].held != nullptr ? edited_prefix(*slots[i].held, prompt) : 0;
        if (e > edited_at) { edited = i; edited_at = e; }
    }
    if (edited_at > 0) {
        // an edited chat: it goes on in its own slot, from that slot's own checkpoints.  When it diverges
        // within the held stream (and no conversation it continues - a full continuation would have matched
        // the table above, or run through the whole held stream in step 3) it is a branch of that state.
        d.slot = slots[edited].slot;
        d.reused = edited_at;
        if (rec < 0 && edited_at < (int64_t) slots[edited].held->size()) {
            d.mode = kBranch;
            d.branch_at = edited_at;
        }
        return d;
    }

    // 5. an empty slot before evicting a held one, then the least recently used.
    size_t chosen = free.front();
    for (size_t i : free) {
        const bool ha = slots[i].full || (slots[i].held != nullptr && !slots[i].held->empty());
        const bool hb = slots[chosen].full || (slots[chosen].held != nullptr && !slots[chosen].held->empty());
        const int bi = busy_in(i), bc = busy_in(chosen);
        if (bi != bc) { if (bi < bc) chosen = i; continue; }
        if (ha != hb) { if (!ha) chosen = i; continue; }
        if (slots[i].used < slots[chosen].used) chosen = i;
    }
    d.slot = slots[chosen].slot;
    return d;
}

}  // namespace strata::program::conv_identity