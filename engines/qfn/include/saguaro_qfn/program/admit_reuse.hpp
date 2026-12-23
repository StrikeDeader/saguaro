#pragma once

// P125v: which idle batch slot an admission beside the decoding slots takes its prefix from
// (header-only: token arithmetic, no device state).
//
// A BGEN read beside the decoding slots goes into the slot the server named, and the engine cannot move it
// (the request waits for that slot's BRA/BT/BDONE lines).  The solo path searches every idle slot for the one
// that holds the start of the prompt (`slot_source`, and `copy_from_slot` to bring it back); the read beside
// the slots had only its own slot, so a follow-up sent to a fresh slot read its whole history again
// ("210 prompt tokens (0 reused)" beside a slot holding 191 of them).  This is that search as a decision:
// the deepest state the prompt continues from, with the solo path's guards, so the caller can copy it over.
//
// Never a slot that is decoding (its windows write its cells), being read (a read writes it), or holding a
// read that gave way there (the same request goes on in place).  A picture conversation's cells sit at other
// positions than their index, so a state is a candidate only when the pictures below its end are the request's
// (place and key - the caller's `usable` and the checkpoints' `images`); a state was read with one control
// vector, and #879's tainted states are dead: those are the caller's guards, not inferred here.

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::yarn_plain_skips

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::admit_reuse {

/// What one of a slot's checkpoints offers (from `BSlot::checks`: its ids, whether the pictures below its end are
/// NOT the request's, whether every stage's part of it is there, and the RoPE level of the K/V it continues).
struct Checkpoint {
    const std::vector<int32_t>* ids = nullptr;
    bool images = false;
    bool complete = false;
    int rope_level = 0;
};

/// What one slot offers. `ids` is the whole conversation its sessions hold; `usable` is every guard that holds
/// before a token is compared (idle, kept, untainted, the pictures' keys below its end the request's - a slot
/// holding pictures is no source for a text request - and the request's control vector).
struct Slot {
    int slot = -1;
    bool usable = false;
    const std::vector<int32_t>* ids = nullptr;
    std::vector<Checkpoint> checks;
};

/// The state to continue from: whose (`slot`), how deep (`tokens` cells the prompt starts with), from what
/// (`checkpoint`: its index in that slot's `checks`, or SIZE_MAX for the slot's whole conversation).
struct Source {
    int slot = -1;
    int64_t tokens = 0;
    size_t checkpoint = SIZE_MAX;
};

/// `pre` is the start of `ids`?  A whole conversation or one of its checkpoints; pictures are the caller's
/// guard (`images`), not a token comparison.  The two token types differ by path (a slot's 32-bit ids, a
/// request's 64-bit ones), as they do everywhere else that compares a held prefix with an incoming prompt.
template <class A, class B>
inline bool is_prefix(const std::vector<A>& pre, const std::vector<B>& ids) {
    const size_t L = pre.size();
    if (L < 1 || L > ids.size()) return false;
    for (size_t i = 0; i < L; ++i)
        if (pre[i] != ids[i]) return false;
    return true;
}

/// The deepest state this prompt may continue from.  `ids` is the prompt (its last token is the slot's first
/// row, so a source is at most n-1 tokens); `images` whether the caller rules every slot out outright (the
/// admission passes the request's pictures' keys through the slots' `usable` / the checkpoints' `images`
/// instead, so it passes false - a picture conversation resumes on this path now); `yarn_plain` whether it stays
/// at plain RoPE, which passes over a YaRN checkpoint shallower than the deepest of that slot's checkpoints
/// (SAGUARO_YARN_ELASTIC, as the solo path applies it).  The caller's `usable` already excludes the slot being
/// admitted to (what it holds is its read's own `resume`).  The deepest source wins, a tie the lower slot index
/// (a deterministic choice); none when nothing reaches 1 token.
template <class Tok>
inline Source pick(const std::vector<Tok>& ids, bool images, bool yarn_plain, const std::vector<Slot>& slots) {
    Source best;
    const int64_t n = (int64_t) ids.size();
    if (images || n < 2) return best;
    for (const Slot& s : slots) {
        if (!s.usable || s.slot < 0 || s.ids == nullptr) continue;
        Source c;
        c.slot = s.slot;
        if ((int64_t) s.ids->size() <= n - 1 && is_prefix(*s.ids, ids)) c.tokens = (int64_t) s.ids->size();
        size_t deepest = 0;
        for (const Checkpoint& k : s.checks)
            if (k.ids != nullptr) deepest = std::max(deepest, k.ids->size());
        for (size_t i = 0; i < s.checks.size(); ++i) {
            const Checkpoint& k = s.checks[i];
            if (k.ids == nullptr) continue;
            const int64_t L = (int64_t) k.ids->size();
            if (k.images || !k.complete || L < 1 || L > n - 1 || L <= c.tokens) continue;
            if (yarn_plain && strata::core::yarn_plain_skips(k.rope_level, k.ids->size(), deepest)) continue;
            if (!is_prefix(*k.ids, ids)) continue;
            c.tokens = L;
            c.checkpoint = i;
        }
        if (c.tokens <= 0) continue;
        if (c.tokens > best.tokens || (c.tokens == best.tokens && c.slot < best.slot)) best = c;
    }
    return best;
}

}  // namespace strata::program::admit_reuse
