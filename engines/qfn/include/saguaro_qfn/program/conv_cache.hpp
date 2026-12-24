// include/saguaro_qfn/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in generate.cpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it (a 30K system prompt is ~30 s at ~1,000 tok/s);
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// The root is not always the chain's FIRST item: a system prompt that ends past the first periodic chunk
// end (16K at the defaults) leaves grid checkpoints ahead of its own checkpoint (#2228, #3090).  The
// overloads that take `root` pin that index instead of item 0; the caller names it through root_length /
// root_index below.  Without a root argument, or with root 0, item 0 is the pin, as before.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "saguaro_qfn/program/root_boundary.hpp"   // (Strata #9729: root_length's leading-run option)

namespace strata::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// --prompt-cache-tail: the extra checkpoint near the prompt's end (`tail[i]`) is the first to go - it serves
/// only a branch of the last request - unless it is the newest item (the one just saved: `n > 1` and the newest
/// stamp).  With no such item this is the plain policy.  Never the root.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail) {
    if (tail != nullptr && n >= 2 && cap >= 2) {
        size_t newest = 0;
        for (size_t i = 1; i < n; ++i)
            if (stamps[i] > stamps[newest]) newest = i;
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && i != newest) return i;
    }
    return eviction_victim(stamps, n, cap);
}

/// The pin=N shared prefixes (`pinned[i]`): they are never the victim, whatever their stamp - the queries that branch
/// from one keep coming back to it, and a least-recently-used rule would drop it while they still do.  The root and
/// the tail rule are as above.  When every other item is pinned too, the policy falls back to the oldest pinned one:
/// the cache still keeps to its `cap` (the caller limits how many pins it takes, so this is a backstop).
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned) {
    if (pinned == nullptr) return eviction_victim(stamps, n, cap, tail);
    if (cap < 2 || n < 2) return 0;
    size_t newest = 0;
    for (size_t i = 1; i < n; ++i)
        if (stamps[i] > stamps[newest]) newest = i;
    if (tail != nullptr)
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && !pinned[i] && i != newest) return i;
    size_t v = n;                    // the least recently used among the unpinned non-root items
    for (size_t i = 1; i < n; ++i)
        if (!pinned[i] && (v == n || stamps[i] < stamps[v])) v = i;
    if (v != n) return v;
    v = 1;                           // all pinned: the oldest of them (never the root, index 0)
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// The length of the system-prompt root checkpoint, read from the conversation itself: the position root_at
/// picks in generate.cpp, kept only when it lies at or past `min_root` AND a later boundary exists - root_at
/// searches below the request's last boundary, so a single-boundary conversation has no system prompt ending
/// there, and a position below `min_root` means none at all.  0 = none; the policies then pin item 0, as
/// before.  Pure, so parked, pooled and restored chains need no stored mark.
///
/// `leading_run` (Strata #9729 - generate.cpp passes its switch, so the root the read SAVES and the root the
/// retention policy PINS are the same position): off (the default), the position is the FIRST turn boundary
/// after token 0.  On, it is the end of the run of leading same-role turns (leading_run_end,
/// root_boundary.hpp): Qwen4-35B-A3B's segment encoder writes the client's system prompt as its OWN turn after
/// the header + tools turn - two leading system turns - so the root has to move past both or every new chat
/// re-reads the client's system prompt.  For a single leading turn (a template that folds its system messages
/// into the header turn, serve/chat_golden.json's shape) the two answers are identical: the fold takes the
/// same root as before.
inline int64_t root_length(const int64_t* ids, size_t n_ids, int64_t turn_token, int64_t min_root,
                           bool leading_run = false) {
    if (turn_token < 0 || min_root <= 0) return 0;
    int64_t root = -1;
    if (leading_run)
        root = strata::program::leading_run_end(ids, n_ids, turn_token, (int64_t) n_ids);
    else
        for (size_t i = 1; i < n_ids; ++i)
            if (ids[i] == turn_token) { root = (int64_t) i; break; }
    if (root < min_root) return 0;
    for (size_t j = (size_t) root + 1; j < n_ids; ++j)
        if (ids[j] == turn_token) return root;
    return 0;
}

/// The chain index holding `root_len` tokens, or 0 when none does (item 0 is then the pin, as before).
inline size_t root_index(const int64_t* lens, size_t n, int64_t root_len) {
    if (root_len > 0)
        for (size_t i = 0; i < n; ++i)
            if (lens[i] == root_len) return i;
    return 0;
}

/// The root found by the caller (`root`, an index into the chain): a system prompt that ends past the first periodic
/// chunk end leaves grid checkpoints ahead of its own checkpoint, so the root is not always item 0 (#2228, #3090).
/// The pin moves to `root`: it is never the victim, and item 0 rotates like any other item.  `root` 0 (or out of
/// range) is the policy above, unchanged.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned,
                              size_t root) {
    if (root == 0 || root >= n) return eviction_victim(stamps, n, cap, tail, pinned);
    if (cap < 2 || n < 2) return 0;
    size_t newest = 0;
    for (size_t i = 1; i < n; ++i)
        if (stamps[i] > stamps[newest]) newest = i;
    if (tail != nullptr)
        for (size_t i = 0; i < n; ++i)
            if (tail[i] && i != root && !(pinned != nullptr && pinned[i]) && i != newest) return i;
    size_t v = n;                    // the least recently used among the non-root, unpinned items (item 0 included)
    for (size_t i = 0; i < n; ++i)
        if (i != root && !(pinned != nullptr && pinned[i]) && (v == n || stamps[i] < stamps[v])) v = i;
    if (v != n) return v;
    v = 0;                           // all pinned: the oldest of them, never the root (root > 0 here)
    for (size_t i = 1; i < n; ++i)
        if (i != root && stamps[i] < stamps[v]) v = i;
    return v;
}

/// #2409: what a conversation restore can allocate on a card. It writes into session buffers that already exist; the one
/// thing it may create is the calling thread's private copy stream for that card (conversation_copy.hpp), which it takes
/// from the pool of finished threads when there is one, and the first launch of the two small residency kernels loads
/// their code. A stream and an event cost well under 2 MiB where it was measured (conversation_copy_streams_test prints
/// it); 64 MiB covers both many times over and is far below the reserves (--vram-reserve-mib 700), so the check can only
/// fire on a card that is really full.
#if defined(SAGUARO_USE_HIP)
// ROCm 7.1 on an RX 9070 XT: a card's first copy stream + event took 148 MiB (conversation_copy_streams_test; 8 MiB in a few
// runs) - so on AMD the guard is 192 MiB, still far below the reserve
constexpr uint64_t kRestoreFirstUseMib = 192;
#else
constexpr uint64_t kRestoreFirstUseMib = 64;
#endif

/// Whether a parked snapshot can be restored without a first-use allocation failing: every card for which the restore
/// would have to create its copy stream (`stream_ready[i]` false) must have `need_bytes` free. A card that already has a
/// stream needs nothing, so it never refuses - unlike a floor on `--vram-reserve-mib`, which a loaded card is always under
/// (#2409's review). A missing sample (`free_bytes` null) does not refuse.
inline bool restore_fits(const uint64_t* free_bytes, const uint8_t* stream_ready, size_t n, uint64_t need_bytes) {
    if (free_bytes == nullptr || stream_ready == nullptr || need_bytes == 0) return true;
    for (size_t i = 0; i < n; ++i)
        if (!stream_ready[i] && free_bytes[i] < need_bytes) return false;
    return true;
}

/// --prompt-cache-spread: the item whose removal leaves the smallest gap for its distance from the newest, so the kept
/// points thin out geometrically towards the root and an edit d tokens before the end reads about d again.  `lens`:
/// the chain's token counts.  Never the root, the newest or a pinned item; the tail rule first, as above.
inline size_t spread_victim(const int64_t* lens, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail,
                            const bool* pinned) {
    if (n >= 3 && cap >= 2) {
        auto candidate = [&](size_t i) { return !(pinned && pinned[i]); };
        if (tail != nullptr)
            for (size_t i = 1; i + 1 < n; ++i)
                if (tail[i] && candidate(i)) return i;
        size_t v = n;
        double best = 0;
        for (size_t i = 1; i + 1 < n; ++i) {
            if (!candidate(i)) continue;
            const double gap = double(lens[i + 1] - lens[i - 1]) / double(lens[n - 1] - lens[i - 1]);
            if (v == n || gap < best) { v = i; best = gap; }
        }
        if (v != n) return v;
    }
    return eviction_victim(stamps, n, cap, tail, pinned);
}

/// spread_victim with the caller-named root, as above: the root is never dropped, wherever it sits.  The scan still
/// leaves item 0 and the newest alone (the gap rule needs both neighbours), so a grid checkpoint at item 0 goes only
/// through the fallback; `root` 0 (or out of range) is the policy above, unchanged.
inline size_t spread_victim(const int64_t* lens, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail,
                            const bool* pinned, size_t root) {
    if (root == 0 || root >= n) return spread_victim(lens, stamps, n, cap, tail, pinned);
    if (n >= 3 && cap >= 2) {
        auto candidate = [&](size_t i) { return i != root && !(pinned != nullptr && pinned[i]); };
        if (tail != nullptr)
            for (size_t i = 1; i + 1 < n; ++i)
                if (tail[i] && candidate(i)) return i;
        size_t v = n;
        double best = 0;
        for (size_t i = 1; i + 1 < n; ++i) {
            if (!candidate(i)) continue;
            const double gap = double(lens[i + 1] - lens[i - 1]) / double(lens[n - 1] - lens[i - 1]);
            if (v == n || gap < best) { v = i; best = gap; }
        }
        if (v != n) return v;
    }
    return eviction_victim(stamps, n, cap, tail, pinned, root);
}

/// SAGUARO_REWIND_PARK (0): a request that rewinds the main session's own conversation - it resumes at one of the
/// chain's checkpoints at or past the end of the last request's prompt, less `slack` (the turn checkpoint sits at
/// the reply's header) - only rewrites the reply as its client rendered it.  Parking the outgoing state would copy
/// the whole conversation to keep that stale tail, so it is not parked.  `prev_prompt` < 0: unknown, park.
inline bool own_rewind(int64_t resume, int64_t live_tokens, int64_t prev_prompt, int64_t slack) {
    return resume > 0 && prev_prompt > 0 && resume <= live_tokens && resume + slack >= prev_prompt;
}

/// SAGUARO_SLOT_SOLO: the main session's conversation is a duplicate when a batch slot holds all of it (`slot` starts
/// with `live`): the slot is its owner and saves it when it gives way, so the main copy is not parked.
template<class A, class B>
inline bool held_by_slot(const A& live, const B& slot) {
    if (live.empty() || slot.size() < live.size()) return false;
    for (size_t i = 0; i < live.size(); ++i)
        if ((int64_t) live[i] != (int64_t) slot[i]) return false;
    return true;
}

/// P124b: a prompt read cancelled INSIDE a window or a batched/pipelined part leaves the session somewhere between
/// two reported positions (pp_exact false), so #1620's keep cannot make the tokens it read the live conversation -
/// and unless the cut read lands on something, the switch to another conversation drops every token it read and the
/// request coming back re-reads the prompt from 0.  The checkpoints the read took hold the complete running state at
/// their positions, so the deepest one at or below `reached` (the position the read last reported) whose tokens are
/// this prompt's (`on_path(i)` true for chain item i) is where the cut read lands: the session goes back to it and
/// the next request continues from it, or a switch parks it like a finished turn.  Returns the chain index, or -1
/// when the cut read has nothing to land on (no checkpoint at or below `reached`).  Pure, so conv_cache_test.cpp can
/// walk the scenarios by hand.
template<class OnPath>
inline int64_t cut_read_landing(const int64_t* lens, size_t n, int64_t reached, OnPath on_path) {
    int64_t best = -1;
    for (size_t i = 0; i < n; ++i)
        if (lens[i] > 0 && lens[i] <= reached && on_path(i) && (best < 0 || lens[i] > lens[(size_t) best]))
            best = (int64_t) i;
    return best;
}

/// Q11: the longest common prefix of two token lists, in tokens; `a_at` / `b_at` receive the two token ids at that
/// position, or -1 where one of the lists ends there.  Pure, so conv_cache_test.cpp can walk it by hand.
template<class A, class B>
inline int64_t token_lcp(const A& a, const B& b, int64_t& a_at, int64_t& b_at) {
    const int64_t n = (int64_t) a.size(), m = (int64_t) b.size();
    int64_t p = 0;
    while (p < n && p < m && (int64_t) a[(size_t) p] == (int64_t) b[(size_t) p]) ++p;
    a_at = p < n ? (int64_t) a[(size_t) p] : -1;
    b_at = p < m ? (int64_t) b[(size_t) p] : -1;
    return p;
}

/// Q11 (ref/diag-1529-1533.log): a prompt of 50K+ that reuses less than half of the deepest conversation it was
/// matched against is either a new conversation or a client that rewrote its history - and the old log only said
/// "0 reused", not where the two diverged.  Print ONE line naming the longest common prefix and the first token ids
/// that differ there.  Cheap: the prefix walk runs only when the condition holds.  `where` says which path logged it
/// ("the main session's read", "batch slot 4").  Returns whether a line was printed.
template<class A, class B>
inline bool history_rewrite_note(const char* where, const A& prompt, const B& conv, int64_t reused) {
    const int64_t n = (int64_t) prompt.size(), m = (int64_t) conv.size();
    if (n < 50000 || m <= 0 || reused * 2 >= m) return false;
    int64_t pa = -1, pb = -1;
    const int64_t p = token_lcp(prompt, conv, pa, pb);
    if (pa >= 0 && pb >= 0)
        std::fprintf(stderr, "saguaro serve: %s: a %lld-token prompt reuses %lld of the %lld-token conversation it was "
                             "matched against: longest common prefix %lld tokens; the first difference at %lld: prompt "
                             "token %lld, conversation token %lld\n", where, (long long) n, (long long) reused,
                     (long long) m, (long long) p, (long long) p, (long long) pa, (long long) pb);
    else
        std::fprintf(stderr, "saguaro serve: %s: a %lld-token prompt reuses %lld of the %lld-token conversation it was "
                             "matched against: longest common prefix %lld tokens (one of the two ends there)\n",
                     where, (long long) n, (long long) reused, (long long) m, (long long) p);
    return true;
}

}  // namespace strata::program::conv_cache
