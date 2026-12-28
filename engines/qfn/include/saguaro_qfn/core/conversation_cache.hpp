// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once
#include <cstdio>

#include "saguaro_qfn/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

namespace strata::core {

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    StateBytes gdn, ple, tails, dead, block_pos;
    int rope_level = 0;   // the RoPE level of the K/V it continues (SAGUARO_YARN_ELASTIC), restored with it
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // SAGUARO_CACHE_MESSAGE_BOUNDARY: a batch slot's message checkpoint; the main chain keeps it as its one tail
    // checkpoint once handed back (run-time mark, like `pinned`)
    bool msg_tail = false;
    // The end of the conversation's leading system turns (root_boundary.hpp): where another chat of the same agent starts
    // to differ.  A batch slot and a session file keep it (run-time mark, like `pinned`: a slot marks it again)
    bool root = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

/// A checkpoint copy's run-time marks: the LRU stamp and the three marks that are not in the session file
/// (`pinned`, `msg_tail`, `root`).  One place for every copy site (the layer split's part copy and the park
/// capture's copy_checkpoint_beating): a copy that drops one of the marks loses what it was marked for - a
/// park capture that dropped `root` (PR #48's fault, found in review 142) wrote files the folder's index
/// could never offer a root from, however the slot's chain was marked.
inline void conversation_checkpoint_copy_marks(const ConversationCheckpoint& c, ConversationCheckpoint& o) {
    o.used = c.used;
    o.pinned = c.pinned;
    o.msg_tail = c.msg_tail;
    o.root = c.root;
}

/// SAGUARO_CKPT_SPREAD (tokens, default 0 = off - Ken 12-02: no grid by default, it costs RAM/disk and evicts other
/// conversations; sized later from the divergence log line; e.g. 32768): a long conversation keeps its checkpoints SPREAD instead
/// of only its newest few: the newest two message starts AND one checkpoint roughly every N tokens back to the
/// start, in the slot, in the parked images and in the session files.  The Gated DeltaNet recurrent state cannot be
/// rewound, only restored, so a prompt that diverges from the conversation it was matched against re-reads from the
/// deepest checkpoint at or below the divergence: with the points N apart that is ~N tokens instead of the whole
/// conversation (Q11, ref/diag-1529-1533.log: a returning 208,407-token prompt whose slot held 208,038 tokens with
/// checkpoints only at 204,093 and 208,029 re-read from 0).  Memory: one checkpoint is its running state - the GDN
/// recurrence, the PLE history and every QSA layer's indexer tails/dead rows/block positions
/// (conversation_state_sizes, ~118 MB at this geometry) - plus 4 bytes per token of ids, independent of the
/// conversation's length, so a conversation of T tokens keeps about T / N of them; spread_max_checkpoints below
/// bounds one conversation's list at T / N + 12 (the targets, the newest two and room for pins).
inline int64_t checkpoint_spread_tokens() {
    static const int64_t v = [] {
        const char* e = std::getenv("SAGUARO_CKPT_SPREAD");
        return e != nullptr ? std::strtoll(e, nullptr, 10) : (int64_t) 0;
    }();
    return v > 0 ? v : 0;
}

/// The spread rule itself: `lens` the chain's token counts in ASCENDING order, `pinned` (optional) its shared-prefix
/// marks, `root` the index to pin - `~size_t(0)`: no extra pin; conv_cache.hpp's convention is that the caller names
/// the root and passes 0 when there is none, which pins item 0.  Keep the newest `tail` items (the recent message
/// starts a branch is taken from), every pinned item, the root, and the deepest item at or below
/// each k * `spacing` - one checkpoint every `spacing` tokens back to the start, anchored at the START so a point
/// that is kept stays kept as the conversation grows (points measured from the end slide away from the deep
/// history turn after turn).  Returns the kept indexes, ascending.  `spacing` <= 0: only the tail/pins/root, so
/// with tail 1 this is the session file's old "deepest checkpoint only".
inline std::vector<size_t> spread_keep(const int64_t* lens, size_t n, int64_t spacing, size_t tail,
                                       const bool* pinned = nullptr, size_t root = ~size_t(0)) {
    std::vector<size_t> out;
    if (n == 0) return out;
    std::vector<char> keep(n, 0);
    for (size_t i = n > tail ? n - tail : 0; i < n; ++i) keep[i] = 1;
    if (pinned != nullptr)
        for (size_t i = 0; i < n; ++i)
            if (pinned[i]) keep[i] = 1;
    if (root < n) keep[root] = 1;
    if (spacing > 0) {
        size_t j = n;   // items below j lie below every target examined so far
        for (int64_t t = (lens[n - 1] / spacing) * spacing; t > 0 && j > 0; t -= spacing) {
            while (j > 0 && lens[j - 1] > t) --j;
            if (j == 0) break;
            keep[j - 1] = 1;   // the deepest item at or below this target
            --j;
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (keep[i]) out.push_back(i);
    return out;
}

/// The most checkpoints one conversation can hold under the spread rule: a target point for every `spacing` tokens
/// of `max_tokens`, the newest two, and room for a handful of pins.  A session file never writes more than this, and
/// the read limits (conversation_session_read_limits' max_checkpoints) must accept what the writer writes.
/// The spread rule off: the file's two (the off rule's deepest checkpoint and its floor, session_floor_checkpoint -
/// a slot's chain holds both, whatever --prompt-cache bounds a RAM chain at) and the root.
inline uint64_t spread_max_checkpoints(uint64_t max_tokens) {
    const int64_t s = checkpoint_spread_tokens();
    return s > 0 ? max_tokens / (uint64_t) s + 2 + 2 + 8 : 3;
}

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
    // Loop execution mode compatibility key (0 when --loop-adapter is off; prevents cross-mode K/V reuse)
    uint64_t loop_key = 0;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse) +
                   ids.capacity() * sizeof(int32_t);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
        const bool complete = c.stage_parts.size() == stages;
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages) continue;
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            part.ids = c.ids; part.imgs = c.imgs;
            conversation_checkpoint_copy_marks(c, part);
            part.rope_level = c.stage_parts[k].rope_level;
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            dst.gdn = std::move(src.gdn); dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    // ckpt-usage (Ken 12-07): when this image was written, for the restore log's age figure - a session file's
    // read stamps it from the file's mtime (SessionDir::read_file); a RAM park's age comes from the cache's own
    // stamp (Match::parked_at).  0: unknown.  Wall-clock (system) seconds; the disk age is measured against
    // system_clock::now().  A run-time figure only, like `pinned`: never in the session file.
    double saved_at = 0;
    // the appending session file this image was read from and the commit it was read at (SessionDir::follow): a place
    // that takes all of it goes on saving onto that file.  Run-time only, never in the session file.
    std::string file;
    uint64_t file_commit = 0;
    // looped adapter execution mode key (0 = stock, 1 = T=1 bypass, >=2 = looped config hash); a parked
    // conversation is only ever offered to a request running the same mode (best/drop_superseded/retain)
    uint64_t loop_key = 0;
    // P125j: parked while its prompt read was PAUSED between two layers of a chunk: that chunk's first
    // token (absolute), the first layer it did not read, its token count and ids, and its residual rows
    // (pause_tokens rows of hc*n_embd FP32: the hidden states after the last layer it read), which
    // restore back into the prompt path.  A conversation without one parks and restores exactly as
    // before; one carrying a pause is never written to the session dir (the file could not hold it), so
    // a disk-restored conversation never looks complete while its K/V is only half-written.
    int64_t pause_pos = -1, pause_layer = -1, pause_tokens = 0;
    std::vector<int32_t> pause_ids;
    std::vector<float> pause_rows;
    bool paused() const { return pause_pos >= 0 && !pause_rows.empty(); }
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv) +
                   pause_ids.capacity() * sizeof(int32_t) + pause_rows.capacity() * sizeof(float);   // P125j
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

/// SAGUARO_YARN_PLAIN_REUSE (tokens, default 32768; 0 = never): a prompt under the YaRN threshold resumes a YaRN checkpoint
/// inside a longer conversation when that saves at least this much reading - a compaction summary of the conversation's
/// own history.  A shorter shared start (a system prompt) is read again at plain RoPE, as before.
inline size_t yarn_plain_reuse_min() {
    static const size_t v = [] {
        const char* t = std::getenv("SAGUARO_YARN_PLAIN_REUSE");
        return t != nullptr ? (size_t) std::strtoull(t, nullptr, 10) : (size_t) 32768;
    }();
    return v;
}
/// Whether a request that stays plain passes over a checkpoint of `tokens` at `rope_level`, `deepest` being the deepest
/// of that conversation's CHECKPOINTS (the convention every caller passes - the live/whole state is checked by the
/// caller outside this rule, never skipped; the deepest checkpoint is that conversation going on, which it always may take).
inline bool yarn_plain_skips(int rope_level, size_t tokens, size_t deepest) {
    if (rope_level == 0 || tokens >= deepest) return false;
    const size_t min = yarn_plain_reuse_min();
    return min == 0 || tokens < min;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
        double parked_at = 0;  // ckpt-usage: the entry's stamp (the caller's park clock), for the restore log's age
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), on_(budget != 0), min_tokens_(min_tokens) { budget_live_ = budget; }
    bool enabled() const { return on_ && slots_ != 0; }
    /// The budget follows what the live K/V leaves of the shared pool (park_policy.hpp).  It may fall to 0 or under
    /// what is parked: nothing more is admitted then, and the serve loop releases entries (never from here).
    void set_budget(size_t bytes) { budget_ = bytes; budget_live_ = bytes; }
    size_t budget() const { return budget_; }
    /// PLAN-bl31 (RAM pressure stage 1): hold growth - while the host is under memory pressure the cache admits
    /// no new park (put refuses) and retains no K/V (retain passes), so what is parked is what the engine holds.
    /// The entries already parked stay (stage 2 drops the oldest on-disk ones); the hold lifts with the stage.
    /// An atomic: the serve loop's pressure tick sets it from the monitor thread's published stage, and the
    /// park sites read it - the same cross-thread shape as budget_live()/size_live() above.
    void set_hold_growth(bool on) { hold_growth_ = on; }
    bool hold_growth() const { return hold_growth_.load(); }
    /// The budget and the number of parked conversations as they stand, from another thread (the VRAM lines).
    size_t budget_live() const { return budget_live_.load(); }
    size_t size_live() const { return size_live_.load(); }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_.load() + reuse_.bytes(); }
    /// (PLAN-context-panel) the parked conversations' RAM bytes as they stand right now, from another thread: the
    /// engine's beat thread re-prints its VRAM lines with this figure (the `parked=` field), so the Monitor's
    /// Context panel can show the conversations parked in RAM outside the slots.  The retained K/V waiting for the
    /// next park is not in it - what sits parked now is.
    size_t parked_bytes_live() const { return bytes_.load(); }
    /// (PLAN-context-panel-idle) the parked conversations' positions, the same cross-thread shape and the same
    /// exclusions as parked_bytes_live(): the VRAM lines' `parked_tok=` field.  The bytes over-state the positions
    /// (a parked image carries checkpoints and n-gram state beside its K/V), so the Monitor must not derive the
    /// tokens from bytes / kv_bytes_token - this is the engine's own figure.  Moved beside every bytes_ site.
    size_t parked_tokens_live() const { return tokens_live_.load(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e->live.ids.size());
        return n;
    }

    // True when any K/V part of these layers is a read-only external buffer: a session-file mapping's view, or an
    // adopted park's alias into its turn capture (PLAN-p124a2). A retained K/V is the next park's reuse prefix: a
    // later capture continues into it, so it must be uniquely owned, writable bytes. This is the invariant the whole-
    // image guard at the restore site enforces (900c6fd17); making it local here means a partly-external K/V can never
    // reach reuse_, whatever path hands it to the cache. Refusing is always safe: a park simply captures fresh.
    static bool external_kv(const std::vector<ConversationKv>& kv) {
        for (const auto& l : kv)
            for (const ConversationBuffer* b : {&l.k, &l.v, &l.k_scale, &l.v_scale, &l.pooled})
                if (b->external()) return true;
        return false;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    // An external (read-only) K/V - a file-mapping view or an adoption alias - is refused outright: it is never a
    // reuse prefix a later park can continue into, and dropping it (rather than storing it to be copied on the next
    // capture) keeps the reused bytes honestly owned end to end.
    // PLAN-bl31 stage 1 (hold growth): while the hold stands nothing new is retained - the K/V already retained
    // stays (it is what it is, and take_reuse_for still validates it against the conversation it is offered to).
    // `loop_key`: the execution mode the K/V was captured under (0: stock); take_reuse_for refuses it for another.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0) {
        if (hold_growth_) return;
        reuse_ = {};
        if (external_kv(kv)) return;
        for (const auto& k : stage_kv)
            if (external_kv(k)) return;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), loop_key};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, loop_key});
        if (enabled() && bytes_ <= budget_ && candidate.bytes() <= budget_ - bytes_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    // `loop_key`: the requesting conversation's execution mode; K/V captured under another is never reused.
    template<class Token>
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) {
        ConversationKvReuse r = std::exchange(reuse_, {});
        if (r.loop_key != loop_key) return {};
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    /// One parked entry, for the release policy (park_policy.hpp); the list is least recently active first.
    struct Info {
        uint64_t serial = 0;
        size_t bytes = 0, tokens = 0;
        double parked_at = 0.0;   // the caller's clock at put()
        bool on_disk = false;     // put() was told its session file exists (an image read back from the folder)
        bool keep = false;        // a pinned shared prefix, or the guarded donor: not released
    };
    std::vector<Info> list() const {
        std::vector<Info> out;
        out.reserve(entries_.size());
        for (size_t i = 0; i < entries_.size(); ++i)
            out.push_back({serials_[i], entries_[i]->bytes(), entries_[i]->live.ids.size(), stamps_[i], disk_[i] != 0,
                           entries_[i]->pinned() || (guarded_ != 0 && serials_[i] == guarded_)});
        return out;
    }
    std::shared_ptr<const SavedConversation> shared_serial(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : entries_[i];
    }
    /// Release one entry (the serve loop's park_tick).  False: gone already, or one that is kept.
    bool drop(uint64_t serial) {
        const size_t i = index_of(serial);
        if (i == SIZE_MAX || entries_[i]->pinned() || (guarded_ != 0 && serials_[i] == guarded_)) return false;
        bytes_ -= entries_[i]->bytes();
        tokens_live_ -= entries_[i]->live.ids.size();
        erase(i);
        ++released_;
        return true;
    }
    size_t released() const { return released_; }

    // plain (SAGUARO_YARN_ELASTIC): a request that stays at plain RoPE takes a YaRN state only where it goes on with
    // that conversation (its live state or deepest checkpoint) or where the checkpoint saves a long read
    // (yarn_plain_keeps); it then runs at YaRN, the level of the K/V it continues
    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               bool plain = false, uint64_t loop_key = 0) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = *entries_[i];
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
            size_t deepest = 0;
            for (const auto& c : e.checkpoints) deepest = std::max(deepest, c.ids.size());
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                if (plain && !live && yarn_plain_skips(c.rope_level, c.ids.size(), deepest)) {
                    if (conversation_prefix(c, prompt, images) == (int64_t) c.ids.size())   // (it did match: say so)
                        std::fprintf(stderr, "strata serve: SAGUARO_YARN_ELASTIC: a plain prompt passes over a parked YaRN "
                                             "checkpoint of %zu tokens (SAGUARO_YARN_PLAIN_REUSE)\n", c.ids.size());
                    return;
                }
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i], stamps_[i]};   // (the stamp: the restore log's age)
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    // The caller makes sure nobody else reads the entry (a session-file writer holding it is waited for first).
    SavedConversation take(size_t index) {
        std::shared_ptr<SavedConversation> e = entries_.at(index);
        bytes_ -= e->bytes();
        tokens_live_ -= e->live.ids.size();
        erase(index);
        return std::move(*e);
    }
    // Shared access for a background reader (session files): an entry evicted meanwhile stays alive while held.
    std::shared_ptr<const SavedConversation> shared(size_t index) const { return entries_.at(index); }
    std::shared_ptr<const SavedConversation> newest() const { return entries_.empty() ? nullptr : entries_.back(); }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index]->checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    /// Q11 (the rewrite note, program/conv_cache.hpp): the tokens of the deepest parked conversation of this
    /// steering mode - the conversation a prompt was compared against when `best` found no reuse in it.  The
    /// pointer is valid while the cache stands.  nullptr: nothing parked with this mode.
    const std::vector<int32_t>* longest_cvec(bool cvec) const {
        const std::vector<int32_t>* deep = nullptr;
        for (const auto& e : entries_)
            if (e->cvec == cvec && (deep == nullptr || e->live.ids.size() > deep->size())) deep = &e->live.ids;
        return deep;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : entries_[i].get();
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow() { ++borrowed_; }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        // P125x: an image parked WITH a paused prompt read stays too (like a pinned one): its read resumes
        // within seconds and evicting it would throw away everything read since the pause for some other
        // conversation's snapshot - the parking side of the release rule (park_policy.hpp)
        auto stays = [&](size_t i) {
            return entries_[i]->pinned() || entries_[i]->paused() || (guarded_ != 0 && serials_[i] == guarded_);
        };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor and any pinned
            // shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i]->bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves; with only pinned ones left the new
            // image does not fit (the caller skips parking it - the pinned prefix is what the queries come back to)
            if (!evict_oldest()) return false;
        }
        return true;
    }

    // The parked conversation that has gone unused the longest.  This is make_room()'s loop body, so
    // the parking path can also free RAM one entry at a time on demand (see the physical-RAM admission
    // gate in generate.cpp).  A ConversationBuffer is a list of 16 MiB segments and each segment is its
    // own allocation, far above glibc's mmap threshold, so dropping an entry returns the whole footprint
    // to the kernel at once - the next admission check reads it back from /proc/meminfo.
    // False when none can go (empty, or only entries that hold a pinned shared prefix are left).
    bool evict_oldest() {
        // the oldest entry that holds no pinned shared prefix and is not the guarded (borrowed) donor; since
        // P125x also never one parked WITH a paused prompt read (its read resumes within seconds: make_room's
        // loop, the park-side evict loop in generate.cpp and the physical-RAM gate all free RAM this way, and
        // dropping a paused park loses everything read since the pause - the pause never reaches a file)
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i]->pinned() || entries_[i]->paused() ||
                (guarded_ != 0 && serials_[i] == guarded_)) continue;
            bytes_ -= entries_[i]->bytes();
            tokens_live_ -= entries_[i]->live.ids.size();
            erase(i);
            ++evictions_;
            return true;
        }
        return false;
    }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        serials_.clear();
        stamps_.clear();
        disk_.clear();
        size_live_ = 0;
        bytes_ = 0;
        tokens_live_ = 0;
        reuse_ = {};
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  Also superseded: an older,
    // shorter state of this conversation with at most a tenth of its tokens not in the outgoing ones (rewritten turns
    // back, when the chain's spread checkpoints no longer hold one near its end).  An entry without checkpoints, or
    // another conversation that only shares the system prompt's root with it, is kept.  Returns how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           uint64_t loop_key = 0) {
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = *entries_[i];
            if (superseded_at(e, ids, images, checkpoints, cvec, loop_key) > 0 &&
                !(guarded_ != 0 && serials_[i] == guarded_)) {
                bytes_ -= e.bytes();
                tokens_live_ -= e.live.ids.size();
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    size_t superseded() const { return superseded_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_key = 0) const {
        size_t longest = 0;
        for (const auto& e : entries_) longest = std::max(longest, superseded_at(*e, ids, images, checkpoints, cvec, loop_key));
        return longest;
    }

    /// `now`: the caller's clock (Info::parked_at).  `on_disk`: the image came from its session file.
    /// PLAN-bl31 stage 1 (hold growth): while the hold stands a park is refused (false, as any other refusal -
    /// the caller spills the conversation to its session file or lets it go uncached).
    bool put(SavedConversation&& image, size_t held = 0, double now = 0.0, bool on_disk = false) {
        if (hold_growth_) return false;
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, image.loop_key);
        if (!make_room(n, held)) return false;
        // Published as one transaction (Strata #9486's port of #5530, aktalascloud d2fb1b9e4c), as upstream's put():
        // the serial goes first and the image last, and every push is undone when a later allocation throws - a
        // deque's push_back has no effect when its allocation throws, so the caller keeps its image - with
        // next_serial_ advancing only when all four are in.  The image moves into the entry only after the entry's
        // own push succeeded (the move assignment allocates nothing), so a bad_alloc in any push below leaves the
        // four deques as they were and the caller's image whole, and a retry parks it.  Before, a bad_alloc after
        // the first push left the deques out of step (list / index_of / find / the stamp and disk lines then read
        // the wrong entry) with the image already moved.  Same state as before on success.
        serials_.push_back(next_serial_);
        int in = 0;   // the pushes already in below: 1 stamps_, 2 also disk_, 3 also entries_
        try {
            stamps_.push_back(now);
            ++in;
            disk_.push_back(on_disk ? 1 : 0);
            ++in;
            entries_.push_back(std::make_shared<SavedConversation>());
            ++in;
            *entries_.back() = std::move(image);
        } catch (...) {
            if (in == 3) entries_.pop_back();
            if (in >= 2) disk_.pop_back();
            if (in >= 1) stamps_.pop_back();
            serials_.pop_back();
            throw;
        }
        ++next_serial_;
        size_live_ = entries_.size();
        bytes_ += n;
        tokens_live_ += entries_.back()->live.ids.size();
        return true;
    }

private:
    // How many of `e`'s tokens the outgoing conversation holds when it supersedes `e` (drop_superseded), else 0.
    static size_t superseded_at(const SavedConversation& e, const std::vector<int32_t>& ids,
                                const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_key = 0) {
        const ConversationCheckpoint* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        if (e.cvec != cvec || e.loop_key != loop_key || !deepest || deepest->ids.empty()) return 0;
        bool held = deepest->ids == ids && deepest->imgs == images;
        for (const auto& k : checkpoints)
            if (!held && k.ids == deepest->ids && k.imgs == deepest->imgs) held = true;
        if (held) return deepest->ids.size();
        const auto& own = e.live.ids;
        const size_t shared = std::mismatch(own.begin(), own.end(), ids.begin(), ids.end()).first - own.begin();
        return ids.size() > own.size() && own.size() - shared <= own.size() / 10 ? shared : 0;
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
        stamps_.erase(stamps_.begin() + (std::ptrdiff_t) index);
        disk_.erase(disk_.begin() + (std::ptrdiff_t) index);
        size_live_ = entries_.size();
    }
    size_t budget_ = 0, slots_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0, released_ = 0;
    bool on_ = false;   // a budget was given at the start (enabled() does not flip when the shared pool is full)
    std::atomic<size_t> budget_live_{0}, size_live_{0};   // read by the beat thread (the VRAM lines)
    std::atomic<bool> hold_growth_{false};   // PLAN-bl31 stage 1: the serve loop's pressure tick sets it, put()/retain() read it
    std::deque<double> stamps_;             // entries_[i]: when it was parked
    std::deque<uint8_t> disk_;              // entries_[i]: known to be on disk when it was put
    // (PLAN-context-panel) an atomic: the parked bytes leave this cache's thread only to be read by the beat
    // thread printing the engine's VRAM lines (parked_bytes_live); everything that changes it runs on its own thread
    std::atomic<size_t> bytes_{0};
    // (PLAN-context-panel-idle) the same shape for the parked positions (parked_tokens_live): moved beside every
    // bytes_ site above, read by the beat thread for the VRAM lines' `parked_tok=` field
    std::atomic<size_t> tokens_live_{0};
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<std::shared_ptr<SavedConversation>> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    uint64_t next_serial_ = 1, guarded_ = 0;
    bool guard_blocked_ = false;
    ConversationKvReuse reuse_;
};

} // namespace strata::core
