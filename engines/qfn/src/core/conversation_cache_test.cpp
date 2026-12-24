#include "saguaro_qfn/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
void test_setenv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
} // namespace

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
// PLAN-p124y2 (review MEDIUM-4): this module must COMPILE against the pre-fix header too, so the new block's
// pre-fix red is a runtime failure, not a compile error: the retain-refusal checks use only the long-standing
// API (retain/retained_bytes/take_reuse), and a direct external_kv() probe runs only where the cache has it -
// through a DEPENDENT name, so a cache without it instantiates the empty half instead of failing to build.
template<class C, class = void> struct has_external_kv : std::false_type {};
template<class C>
struct has_external_kv<C, std::void_t<decltype(C::external_kv(std::declval<const std::vector<ConversationKv>&>()))>>
    : std::true_type {};
template<class C>
std::enable_if_t<has_external_kv<C>::value>
external_kv_probes(const std::vector<ConversationKv>& alias_kv, const std::vector<ConversationKv>& view_kv,
                   const std::vector<ConversationKv>& owned_kv) {
    check(C::external_kv(alias_kv), "an adoption alias is detected as external");
    check(C::external_kv(view_kv), "a file-mapping view is detected as external");
    check(!C::external_kv(owned_kv), "owned K/V is not external");
}
template<class C>
std::enable_if_t<!has_external_kv<C>::value>
external_kv_probes(const std::vector<ConversationKv>&, const std::vector<ConversationKv>&,
                   const std::vector<ConversationKv>&) {}
SavedConversation image(std::initializer_list<int32_t> ids, bool cvec = true) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.gdn.resize(64, 7);
    s.cvec = cvec;
    return s;
}
}

int main() {
    {   // SAGUARO_YARN_ELASTIC: what a request that stays plain passes over (default: 32768 tokens saved is enough)
        check(!yarn_plain_skips(0, 100, 1000), "a plain checkpoint is never passed over");
        check(yarn_plain_skips(1, 12000, 600000), "a short YaRN start inside a conversation is read again");
        check(!yarn_plain_skips(1, 137864, 617000), "a long YaRN prefix is resumed");
        check(!yarn_plain_skips(1, 1000, 1000), "the deepest checkpoint is that conversation going on");
    }
    {
        ConversationBuffer bytes;
        const size_t first = ConversationBuffer::segment_bytes + 17;
        const size_t peak = bytes.allocation_peak(first);
        bytes.resize(first, 7);
        check(bytes.bytes() <= peak, "segmented payload and directory fit admitted bytes");
        uint8_t* original = nullptr;
        bytes.visit(0, 1, [&](uint8_t* p, size_t, size_t) { original = p; return true; });
        const size_t grown_peak = bytes.allocation_peak(first + 99);
        bytes.resize(first + 99, 9);
        bytes.visit(0, 1, [&](uint8_t* p, size_t, size_t) {
            check(p == original, "appending preserves existing payload addresses"); return true;
        });
        check(bytes.bytes() <= grown_peak, "growth including transient directory fits admission");
        std::vector<uint8_t> tail(116);
        check(bytes.read(tail.data(), ConversationBuffer::segment_bytes, tail.size()), "read spans segment boundaries");
        check(std::all_of(tail.begin(), tail.begin()+17, [](auto v){return v==7;}) &&
              std::all_of(tail.begin()+17, tail.end(), [](auto v){return v==9;}), "growth preserves prefix and initializes only suffix");
        auto copy = bytes;
        bytes.resize(ConversationBuffer::segment_bytes + 10);
        bytes.resize(first, 7); bytes.resize(first + 99, 9);
        check(bytes == copy, "equality ignores differing segmentation after rewind and regrowth");
        check(!bytes.read(tail.data(), bytes.size()-1, 2), "range check rejects a truncated payload");
        check(bytes.allocation_peak(SIZE_MAX) == SIZE_MAX, "allocation estimate rejects overflow");
    }
    {   // SAGUARO_PARK_FAST: resize_for_overwrite grows like resize (same segments and reserve), only without the fill
        ConversationBuffer a, b;
        const size_t n = 2 * ConversationBuffer::segment_bytes + 333;
        a.resize(1000, 5); b.resize(1000, 5);
        a.resize(n, 0); b.resize_for_overwrite(n);
        check(a.size() == b.size() && a.bytes() == b.bytes(), "resize_for_overwrite allocates as resize does");
        check(b.visit(1000, n - 1000, [](uint8_t* p, size_t c, size_t) { std::memset(p, 0, c); return true; }) && a == b,
              "resize_for_overwrite keeps the prefix and its new bytes are writable in place");
        a.resize(n + 70000, 0); b.resize_for_overwrite(n + 70000);
        b.visit(n, 70000, [](uint8_t* p, size_t c, size_t) { std::memset(p, 0, c); return true; });
        check(a.bytes() == b.bytes() && a == b, "a reserve extension grows alike");
        b.resize_for_overwrite(10);
        check(b.size() == 10, "resize_for_overwrite shrinks as resize does");
    }
    {
        ConversationBuffer bytes;
        for (size_t n=1;n<=4096;++n) {
            const size_t peak = bytes.allocation_peak(n*17);
            bytes.resize(n*17,7);
            check(bytes.bytes() <= peak,"small append stays within the predicted allocation peak");
        }
        size_t segments = 0;
        bytes.visit(0,bytes.size(),[&](const uint8_t*,size_t,size_t){++segments;return true;});
        check(segments <= 4,"thousands of small turns do not create thousands of restore transfers");
    }
    {
        // a parked conversation's K/V buffer (16 MiB, as captured) grows by one turn: the reserve for later turns is
        // an eighth of the buffer at most, not another 16 MiB segment
        ConversationBuffer bytes;
        bytes.resize(ConversationBuffer::segment_bytes, 3);
        const size_t captured = bytes.bytes();
        check(captured - bytes.size() < 1024, "a fresh capture reserves nothing");
        const size_t turn = 1 << 20;
        const size_t peak = bytes.allocation_peak(bytes.size() + turn);
        bytes.resize(bytes.size() + turn, 4);
        check(bytes.bytes() <= peak, "a turn's growth stays within the predicted allocation peak");
        check(bytes.bytes() - captured <= turn + ConversationBuffer::segment_bytes / 8 + 1024,
              "the reserve for later turns is at most an eighth of the buffer");
        const size_t reserved = bytes.bytes();
        bytes.resize(bytes.size() + turn / 2, 5);
        check(bytes.bytes() == reserved, "the next small turn fills the reserve instead of allocating");
        size_t segments = 0;
        bytes.visit(0, bytes.size(), [&](const uint8_t*, size_t, size_t) { ++segments; return true; });
        check(segments == 2, "the reserve extends the turn's segment");
    }
    {
        // many turns of 1 MiB onto a 16 MiB buffer: the reserve grows with the buffer, so the segments do not
        // multiply one per turn, and the reserve never exceeds an eighth of the buffer
        ConversationBuffer bytes;
        bytes.resize(ConversationBuffer::segment_bytes, 1);
        for (int k = 0; k < 256; ++k) {
            const size_t before = bytes.size();
            const size_t peak = bytes.allocation_peak(before + (1 << 20));
            bytes.resize(before + (1 << 20), 2);
            check(bytes.bytes() <= peak, "each turn stays within the predicted allocation peak");
            check(bytes.bytes() - bytes.size() <= before / 8 + 4096, "the reserve stays within an eighth");
        }
        size_t segments = 0;
        bytes.visit(0, bytes.size(), [&](const uint8_t*, size_t, size_t) { ++segments; return true; });
        check(segments <= 64, "256 turns of 1 MiB take far fewer than 256 segments");
    }
    {
        ConversationKv layer;
        layer.k.resize(400);
        std::vector<ConversationKv> layers;
        layers.push_back(std::move(layer));
        const size_t retained = layers.capacity()*sizeof(ConversationKv) + layers[0].bytes();
        const size_t parked = image({1,2,3}).bytes();
        ConversationCache cache(retained + parked, 4);
        check(cache.put(image({1,2,3})), "park before retaining active storage");
        cache.retain(std::move(layers), 16);
        check(cache.bytes() == retained + parked && cache.size() == 1, "active retained storage consumes bytes but no parked slot");
        cache.limit_reuse(9); cache.limit_reuse(12);
        auto reuse = cache.take_reuse();
        check(reuse.unchanged_tokens == 9, "a later continuation cannot undo a rewind's dirty boundary");
        check(cache.bytes() == parked, "taking retained buffers releases their budget accounting");
        cache.retain(std::move(reuse.kv), 16);
        check(!cache.can_fit(parked),"retained storage is counted when checking a capture without eviction");
        check(cache.retained_bytes() == retained && cache.size() == 1 && cache.evictions() == 0,
              "optional reuse admission does not evict or release anything");
        check(!cache.can_fit(SIZE_MAX) && !cache.can_fit(1,SIZE_MAX),"non-mutating reservation rejects overflow");
        check(cache.make_room(parked), "reservation can discard optional active buffers");
        check(cache.retained_bytes() == 0 && cache.size() == 1 && cache.evictions() == 0,
              "pressure drops retained storage before evicting parked conversations");
    }
    const std::vector<int64_t> a = {1, 2, 3, 4}, b = {9, 8, 7, 6};
    {
        ConversationCache cache(1024, 2);
        check(cache.put(image({1, 2, 3})), "park A");
        check(cache.put(image({9, 8, 7})), "park B");
        auto match = cache.best(a, {}, true);
        check(match.tokens == 3 && match.live, "A/B/A: recover A");
        auto restored = cache.take(match.index);
        check(restored.live.ids == std::vector<int32_t>({1, 2, 3}), "taking selected A preserves identity");
        check(cache.size() == 1 && cache.best(b, {}, true).tokens == 3, "B remains parked");
        check(cache.bytes() == image({9,8,7}).bytes(), "byte accounting after take");
        check(cache.put(std::move(restored)), "park returned A as newest");
        check(cache.put(image({5, 6})), "evict oldest by slot limit");
        check(cache.best(b, {}, true).tokens == 0 && cache.best(a, {}, true).tokens == 3, "B evicted before A");
        check(cache.evictions() == 1, "eviction counter");
    }
    {
        // evict_oldest(): the physical-RAM admission gate in generate.cpp frees parked conversations
        // one at a time and re-checks the host's free memory, so this has to be exactly the oldest-first
        // step make_room() takes - same accounting, same counters - and it has to stop at empty.
        ConversationCache cache(4096, 4);
        cache.put(image({1, 2, 3}));
        cache.put(image({9, 8, 7}));
        check(cache.size() == 2 && cache.slots() == 4, "slots() reports the configured limit");
        const size_t both = cache.bytes();
        check(cache.evict_oldest(), "evict_oldest reports an eviction");
        check(cache.size() == 1 && cache.evictions() == 1, "evict_oldest drops exactly one, oldest first");
        check(cache.best(a, {}, true).tokens == 0 && cache.best(b, {}, true).tokens == 3,
              "the oldest conversation went, the newest stayed");
        check(cache.bytes() == both - image({1, 2, 3}).bytes(), "evict_oldest releases the entry's bytes");
        cache.evict_oldest();
        check(cache.size() == 0 && cache.bytes() == 0, "evicting the last parked conversation empties the cache");
        check(!cache.evict_oldest(), "the gate's loop can reach an empty cache: false");
        check(cache.size() == 0 && cache.evictions() == 2, "evict_oldest on an empty cache is a no-op");
    }
    {   // the RAM gate's eviction skips a conversation that holds a pinned shared prefix, and says so (false)
        ConversationCache cache(1 << 20, 4);
        auto pinned = image({1, 2, 3});
        pinned.checkpoints.push_back(ConversationCheckpoint{});
        pinned.checkpoints.back().ids = {1, 2};
        pinned.checkpoints.back().pinned = true;
        pinned.checkpoints.back().gdn.resize(64, 1);
        cache.put(std::move(pinned));
        cache.put(image({9, 8, 7}));
        check(cache.evict_oldest() && cache.size() == 1, "the oldest unpinned conversation went (the pinned one is older)");
        check(!cache.evict_oldest() && cache.size() == 1, "only a pinned one is left: nothing more can go");
        // #879: after non-finite logits every parked conversation goes, the pinned one too
        cache.put(image({4, 5, 6}));
        std::vector<ConversationKv> kv(1);
        kv[0].cells = 3;
        kv[0].k.resize(64, 1);
        cache.retain(std::move(kv), 3);
        check(cache.retained_bytes() > 0, "a retained K/V before clear()");
        check(cache.clear() == 2, "clear() reports how many were parked");
        check(cache.size() == 0 && cache.bytes() == 0 && cache.retained_bytes() == 0, "clear() leaves nothing parked");
        check(cache.best(std::vector<int64_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a cleared cache matches nothing");
        check(cache.clear() == 0, "clear() on an empty cache");
    }
    {
        auto s = image({1, 2, 3});
        ConversationCheckpoint cp;
        cp.ids = {1, 2};
        s.checkpoints.push_back(cp);
        ConversationCache cache(4096, 4);
        cache.put(std::move(s));
        auto match = cache.best(std::vector<int64_t>{1, 2, 9, 4}, {}, true);
        check(match.tokens == 2 && !match.live, "edited suffix falls back to parked checkpoint");
        check(cache.best(a, {}, true).tokens == 3, "live prefix beats shorter checkpoint");
        check(cache.best(a, {}, false).tokens == 0, "steering mode is isolated");
        check(cache.best(std::vector<int64_t>{1, 2}, {}, true).tokens == 0, "equal-length checkpoint cannot consume last token");
        check(cache.best(std::vector<int64_t>{1}, {}, true).tokens == 0, "short prompt cannot match");
        check(cache.best(std::vector<int64_t>{}, {}, true).tokens == 0, "empty prompt cannot match");
        cache.put(image({1, 2, 3}));
        check(cache.best(a, {}, true).index == 1, "ties prefer most recently parked");
    }
    {
        auto s = image({1, 2, 3});
        s.live.imgs = {{1, 123}};
        ConversationCache cache(1024, 3);
        cache.put(std::move(s));
        check(cache.best(a, {{1,123}}, true).tokens == 3, "same image can resume");
        check(cache.best(a, {{1,124}}, true).tokens == 0, "different image pixels invalidate same pad tokens");
        check(cache.best(a, {}, true).tokens == 0, "missing image invalidates prefix");
        check(cache.best(a, {{1,123},{2,45}}, true).tokens == 0, "additional image in cached prefix invalidates");
        check(cache.best(a, {{1,123},{3,45}}, true).tokens == 3, "image after cached prefix does not invalidate");
    }
    {
        const size_t one = image({1,2,3}).bytes();
        ConversationCache cache(one*2, 8);
        cache.put(image({1,2,3})); cache.put(image({9,8,7}));
        check(cache.bytes() == one*2, "budget holds two exact-sized images");
        auto held = cache.take(cache.best(a, {}, true).index);
        check(cache.make_room(one, held.bytes()), "count in-flight image when reserving outgoing snapshot");
        check(cache.size() == 0, "in-flight reservation evicts otherwise fitting B");
        check(cache.put(image({5,6,7}), held.bytes()), "insert with in-flight accounting");
        check(cache.bytes()+held.bytes() <= one*2, "exchange obeys byte budget");
        check(!cache.make_room(one+1, one), "oversized exchange rejected");
        check(cache.size() == 1, "oversized snapshot does not evict useful entries");
        auto huge = image({1}); huge.live.gdn.resize(one*3);
        check(!cache.put(std::move(huge)), "oversized image rejected");
        check(cache.size() == 1, "oversized put leaves cache unchanged");
        check(!cache.make_room(0, one*2+1), "held larger than budget cannot underflow");
    }
    {
        // #342: MAIN -> SUB (9 turns) -> MAIN with 4 slots.  Every SUB turn parks the previous turn's live state
        // (its reply as generated, which the next request re-rendered) with a chain that holds that turn's
        // boundary checkpoint; the copy a turn back adds only that stale tail and is dropped, so MAIN survives.
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        auto with = [](std::vector<int32_t> prefix, std::initializer_list<int32_t> more) {
            prefix.insert(prefix.end(), more); return prefix;
        };
        const std::vector<int32_t> root = {1, 2, 3, 4};
        SavedConversation main = image({});
        main.live.ids = with(with(root, {10, 11, 12}), {13, 14});
        main.checkpoints = {cp(root), cp(with(root, {10, 11, 12}))};
        const size_t big = 1 << 20;
        ConversationCache cache(big, 4);
        check(cache.put(std::move(main)), "park MAIN");
        std::vector<int32_t> history = with(root, {20});         // SUB's conversation so far, re-rendered
        std::vector<ConversationCheckpoint> chain = {cp(root)};
        for (int turn = 1; turn <= 9; ++turn) {
            chain.push_back(cp(history));                        // the turn boundary the next request resumes from
            SavedConversation sub = image({});
            sub.live.ids = with(history, {900, (int32_t) turn});   // + the reply with its thinking (stale tail)
            sub.checkpoints = chain;
            check(cache.put(std::move(sub)), "park SUB turn");
            check(cache.size() <= 2, "one parked copy of SUB at a time");
            history = with(history, {30, (int32_t) turn});       // the reply as the next request renders it
        }
        check(cache.evictions() == 0 && cache.superseded() == 8, "8 superseded copies dropped, nothing evicted");
        const auto m = cache.best(with(with(root, {10, 11, 12}), {13, 14, 15}), {}, true);
        check(m.tokens == 9 && m.live, "MAIN still restores in full");
        const auto s = cache.best(with(history, {40}), {}, true);
        check(s.tokens == (int64_t) history.size() - 2, "SUB resumes from its last turn boundary");
    }
    {
        // what is NOT superseded: another conversation sharing only the root, an entry without checkpoints, the
        // other steering mode, a branch whose deepest checkpoint the new chain does not hold
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        ConversationCache cache(1 << 20, 8);
        SavedConversation other = image({1, 2, 3, 4, 50, 51, 52});
        other.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 50, 51})};
        cache.put(std::move(other));
        cache.put(image({1, 2, 3, 4, 7, 7}));                    // no checkpoints
        SavedConversation steered = image({1, 2, 3, 4, 60, 61}, false);
        steered.checkpoints = {cp({1, 2, 3, 4, 60})};
        cache.put(std::move(steered));
        SavedConversation branch = image({1, 2, 3, 4, 60, 70, 71});
        branch.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60, 70})};
        cache.put(std::move(branch));
        SavedConversation incoming = image({1, 2, 3, 4, 60, 80, 81});
        incoming.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
        check(cache.put(std::move(incoming)), "park a conversation sharing roots with all of them");
        check(cache.size() == 5 && cache.superseded() == 0, "none of them is superseded");
        SavedConversation same_state = image({1, 2, 3, 4, 60, 70});   // live equal to the branch's deepest point
        same_state.checkpoints = {cp({1, 2, 3, 4})};
        check(cache.put(std::move(same_state)) && cache.superseded() == 1 && cache.size() == 5,
              "the live state equal to an entry's deepest checkpoint supersedes it");
        SavedConversation huge = image({1, 2, 3, 4, 60, 80});
        huge.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
        huge.live.gdn.resize(2 << 20);
        check(!cache.put(std::move(huge)) && cache.size() == 5 && cache.superseded() == 1,
              "an oversized put drops nothing");
    }
    {
        // an older, shorter state of this conversation, rewritten from token 36 on; the outgoing chain holds only the
        // root (spread checkpoints thinned out).  At most a tenth of its tokens not shared: superseded; more: kept.
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        auto first = [](int32_t n) { std::vector<int32_t> v(n); std::iota(v.begin(), v.end(), 1); return v; };
        std::vector<int32_t> rewritten = first(36);   // and grown past the old state since
        rewritten.insert(rewritten.end(), {900, 901, 902, 903, 904, 905, 906, 907, 908, 909});
        const std::vector<ConversationCheckpoint> chain = {cp(first(4))};
        size_t reported = 0;
        auto superseded_after_rewrite = [&](int32_t tokens) {
            ConversationCache cache(1 << 20, 8);
            SavedConversation old = image({});
            old.live.ids = first(tokens);
            old.checkpoints = {cp(first(4)), cp(first(36)), cp(first(tokens - 1))};
            cache.put(std::move(old));
            reported = cache.parked_prefix_tokens(rewritten, {}, chain, true);
            SavedConversation now = image({});
            now.live.ids = rewritten;
            now.checkpoints = chain;
            cache.put(std::move(now));
            return cache.superseded();
        };
        check(superseded_after_rewrite(40) == 1 && reported == 36, "4 of 40 tokens not shared: dropped");
        check(superseded_after_rewrite(41) == 0 && reported == 0, "5 of 41 tokens not shared: kept");
    }
    {
        // --conversation-cache-park-gain N: parked_prefix_tokens reports what a park now would supersede, so a
        // conversation that advanced fewer than N tokens since that copy keeps it instead of writing the whole
        // snapshot again for the next turn to drop.  It must name exactly the entries drop_superseded() would remove.
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        ConversationCache cache(1 << 20, 8);
        check(cache.parked_prefix_tokens({1, 2, 3}, {}, {}, true) == 0, "an empty cache supersedes nothing");

        const std::vector<int32_t> live_ids = {1, 2, 3, 4, 60, 70};
        const std::vector<ConversationCheckpoint> chain = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
        SavedConversation same = image({1, 2, 3, 4, 60, 70});
        same.checkpoints = chain;
        check(cache.put(std::move(same)), "park a conversation with a checkpoint chain");
        check(cache.parked_prefix_tokens(live_ids, {}, chain, true) == 5,
              "the entry the outgoing chain supersedes is reported by its deepest checkpoint");

        const std::vector<ConversationCheckpoint> other_chain = {cp({1, 2, 3})};
        check(cache.parked_prefix_tokens({1, 2, 3, 40, 50}, {}, other_chain, true) == 0,
              "a conversation sharing only the root supersedes nothing");
        check(cache.parked_prefix_tokens(live_ids, {}, chain, false) == 0,
              "the other steering mode is a different entry");
        check(cache.parked_prefix_tokens({1, 2, 3, 4, 60, 70, 71}, {}, chain, true) == 5,
              "an appended tail keeps the reported depth at the parked one");
        SavedConversation no_cp = image({1, 2, 3, 9});
        check(cache.put(std::move(no_cp)) && cache.parked_prefix_tokens({1, 2, 3, 9}, {}, {}, true) == 0,
              "an entry without checkpoints is never reported");
    }
    {   // The looped adapter's execution-mode key: a parked conversation and the retained K/V are offered only to
        // a request running the same mode (loop_passes / the loop config), never across modes.
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        {
            auto s = image({1, 2, 3});
            s.loop_key = 7;
            ConversationCheckpoint c;
            c.ids = {1, 2};
            s.checkpoints.push_back(c);
            ConversationCache cache(4096, 4);
            check(cache.put(std::move(s)), "park a looped conversation");
            check(cache.best(std::vector<int64_t>{1, 2, 9, 4}, {}, true).tokens == 0,
                  "a stock request does not match a looped conversation");
            auto m = cache.best(std::vector<int64_t>{1, 2, 9, 4}, {}, true, false, 7);
            check(m.tokens == 2 && !m.live, "the same loop mode falls back to the looped checkpoint");
            check(cache.best(a, {}, true).tokens == 0, "a stock request does not match the live state either");
            check(cache.best(a, {}, true, false, 7).tokens == 3, "the same loop mode matches the live prefix");
            check(cache.best(a, {}, true, false, 8).tokens == 0, "another loop mode matches nothing");
        }
        {
            const std::vector<int32_t> live_ids = {1, 2, 3, 4, 60, 70};
            const std::vector<ConversationCheckpoint> chain = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 60})};
            SavedConversation same = image({1, 2, 3, 4, 60, 70});
            same.checkpoints = chain;
            same.loop_key = 7;
            ConversationCache cache(1 << 20, 8);
            check(cache.put(std::move(same)), "park a looped conversation with a checkpoint chain");
            check(cache.parked_tokens_live() == 6, "the parked positions count beside the bytes (PLAN-context-panel-idle)");
            check(cache.parked_prefix_tokens(live_ids, {}, chain, true) == 0,
                  "a stock outgoing state supersedes nothing looped");
            check(cache.parked_prefix_tokens(live_ids, {}, chain, true, 7) == 5,
                  "the looped outgoing state supersedes the looped entry");
            check(cache.drop_superseded(live_ids, {}, chain, true, 7) == 1,
                  "drop_superseded removes it for the same mode only");
            check(cache.size() == 0 && cache.parked_tokens_live() == 0,
                  "the entry is gone, with its positions");
        }
        {
            auto kv = [](size_t n) {
                std::vector<ConversationKv> v(1);
                v[0].k.resize(n, 1);
                return v;
            };
            const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};
            ConversationCache cache(1 << 20, 4);
            cache.retain(kv(500), 8, {}, ids, 7);
            check(cache.take_reuse_for(ids).unchanged_tokens == 0,
                  "retained looped K/V is refused for a stock park");
            cache.retain(kv(500), 8, {}, ids);
            check(cache.take_reuse_for(ids, 7).unchanged_tokens == 0,
                  "retained stock K/V is refused for a looped park");
            cache.retain(kv(500), 8, {}, ids, 7);
            check(cache.take_reuse_for(ids, 7).unchanged_tokens == 8,
                  "the matching loop mode reuses the retained K/V");
        }
    }
    {
        // borrowing: a NEW conversation that starts with a checkpoint inside a parked one (a sibling subagent with
        // the same system prompt and tools) restores from it and leaves it parked; the same conversation going on
        // (its live state, or its deepest checkpoint after the client re-rendered the last reply) is still taken
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        SavedConversation a = image({});
        a.live.ids = {1, 2, 3, 4, 10, 11, 12, 13};
        a.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 10, 11})};
        ConversationCache cache(1 << 20, 2);
        check(cache.put(std::move(a)), "park subagent A");
        const auto sib = cache.best(std::vector<int64_t>{1, 2, 3, 4, 20, 21}, {}, true);
        check(sib.tokens == 4 && !sib.live && sib.serial != 0 && cache.borrows(sib), "a sibling on A's root borrows");
        const auto again = cache.best(std::vector<int64_t>{1, 2, 3, 4, 10, 11, 30}, {}, true);
        check(again.tokens == 6 && !again.live && !cache.borrows(again),
              "A re-rendered at its deepest checkpoint is taken");
        const auto cont = cache.best(std::vector<int64_t>{1, 2, 3, 4, 10, 11, 12, 13, 14}, {}, true);
        check(cont.live && !cache.borrows(cont), "A going on is taken");
        check(!cache.borrows(cache.best(std::vector<int64_t>{5, 6, 7}, {}, true)), "no match, nothing to borrow");
        // while the outgoing conversations are parked, the guarded donor is neither evicted nor dropped
        cache.guard(sib.serial);
        check(cache.put(image({7, 7, 7})) && cache.put(image({8, 8, 8})), "two outgoing conversations park");
        check(cache.find(sib.serial) != nullptr && cache.size() == 2 && cache.evictions() == 1 && !cache.guard_blocked(),
              "the slot limit evicts the other entry, not the guarded donor");
        check(cache.best(std::vector<int64_t>{7, 7, 7, 1}, {}, true).tokens == 0, "the other one went");
        SavedConversation rewritten = image({1, 2, 3, 4, 10, 11, 40});   // holds A's deepest checkpoint: supersedes A
        rewritten.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 10, 11})};
        check(cache.put(std::move(rewritten)) && cache.find(sib.serial) != nullptr && cache.superseded() == 0,
              "a guarded donor is not dropped as superseded");
        cache.unguard();
        // identity survives index shifts: take an older entry, the donor's serial still finds it
        const auto donor_index = cache.index_of(sib.serial);
        check(donor_index != SIZE_MAX, "donor indexed by its serial");
        check(cache.best(std::vector<int64_t>{1, 2, 3, 4, 10, 11, 12, 13, 14}, {}, true).serial == sib.serial,
              "matches report the entry's serial");
    }
    {
        // the outgoing conversation fits only in the guarded donor's room: make_room refuses before evicting anything
        auto cp = [](std::vector<int32_t> ids) { ConversationCheckpoint c; c.ids = std::move(ids); return c; };
        SavedConversation a = image({1, 2, 3, 4, 10, 11});
        a.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 10})};
        const size_t a_bytes = a.bytes();
        const size_t out_bytes = image({9, 9, 9}).bytes();
        ConversationCache tight(a_bytes + out_bytes - 1, 4);
        check(tight.put(std::move(a)), "park the donor");
        const auto m = tight.best(std::vector<int64_t>{1, 2, 3, 4, 50}, {}, true);
        check(tight.borrows(m), "a sibling would borrow");
        tight.guard(m.serial);
        check(!tight.put(image({9, 9, 9})) && tight.guard_blocked(), "no room beside the guarded donor: refused");
        check(tight.size() == 1 && tight.evictions() == 0, "nothing evicted by the refusal");
        tight.unguard();
        auto taken = tight.take(tight.index_of(m.serial));   // what the caller does then: take it, as before
        check(taken.live.ids.size() == 6 && taken.checkpoints.size() == 2 && tight.size() == 0,
              "the taken donor is whole");
        ConversationCache one_slot(1 << 20, 1);
        SavedConversation b = image({1, 2, 3, 4, 10, 11});
        b.checkpoints = {cp({1, 2, 3, 4}), cp({1, 2, 3, 4, 10})};
        check(one_slot.put(std::move(b)), "park in a single slot");
        const auto mb = one_slot.best(std::vector<int64_t>{1, 2, 3, 4, 50}, {}, true);
        one_slot.guard(mb.serial);
        check(!one_slot.put(image({9, 9, 9})) && one_slot.guard_blocked() && one_slot.size() == 1,
              "one slot: the guarded donor blocks, nothing evicted");
        one_slot.unguard();
    }
    {
        // pin=N beside a borrow: the guarded donor and a conversation holding a pinned shared prefix both stay; the
        // oldest other entry is the one evicted (the case midhatn tested on #1164)
        auto cp = [](std::vector<int32_t> ids, bool pinned = false) {
            ConversationCheckpoint c; c.ids = std::move(ids); c.pinned = pinned; return c;
        };
        SavedConversation doc = image({1, 2, 3, 4, 5, 6, 30, 31});
        doc.checkpoints = {cp({1, 2, 3, 4, 5, 6}, true), cp({1, 2, 3, 4, 5, 6, 30})};
        SavedConversation donor = image({1, 2, 10, 11, 12});
        donor.checkpoints = {cp({1, 2}), cp({1, 2, 10, 11})};
        ConversationCache cache(1 << 20, 3);
        check(cache.put(std::move(doc)) && cache.put(std::move(donor)) && cache.put(image({7, 7, 7})),
              "pinned document, donor and an ordinary conversation parked");
        const auto m = cache.best(std::vector<int64_t>{1, 2, 40, 41}, {}, true);
        check(cache.borrows(m), "a sibling on the donor's root borrows");
        cache.guard(m.serial);
        check(cache.put(image({8, 8, 8})) && !cache.guard_blocked() && cache.size() == 3 && cache.evictions() == 1,
              "the outgoing conversation parks");
        check(cache.find(m.serial) != nullptr &&
              cache.best(std::vector<int64_t>{1, 2, 3, 4, 5, 6, 9}, {}, true).tokens == 6 &&
              cache.best(std::vector<int64_t>{7, 7, 7, 1}, {}, true).tokens == 0,
              "only the ordinary entry was evicted: the donor and the pinned document stay");
        check(cache.put(image({9, 9, 9})) && cache.size() == 3 && cache.evictions() == 2 &&
              cache.find(m.serial) != nullptr && cache.best(std::vector<int64_t>{8, 8, 8, 1}, {}, true).tokens == 0,
              "the next outgoing one evicts the previous outgoing one, still not the donor or the document");
        cache.unguard();
        ConversationCache two(1 << 20, 2);
        SavedConversation doc2 = image({1, 2, 3, 4, 5, 6, 30});
        doc2.checkpoints = {cp({1, 2, 3, 4, 5, 6}, true)};
        SavedConversation donor2 = image({1, 2, 10, 11, 12});
        donor2.checkpoints = {cp({1, 2}), cp({1, 2, 10, 11})};
        check(two.put(std::move(doc2)) && two.put(std::move(donor2)), "pinned document and donor fill two slots");
        const auto m2 = two.best(std::vector<int64_t>{1, 2, 40}, {}, true);
        two.guard(m2.serial);
        check(!two.put(image({9, 9, 9})) && two.guard_blocked() && two.size() == 2 && two.evictions() == 0,
              "no slot beside the donor and the pinned document: refused before evicting anything");
        two.unguard();
        // a match that reaches the pinned prefix is taken, not borrowed: one conversation keeps holding the pin
        const auto on_pin = two.best(std::vector<int64_t>{1, 2, 3, 4, 5, 6, 77}, {}, true);
        check(on_pin.tokens == 6 && !on_pin.live && !two.borrows(on_pin), "a pinned prefix is taken, not borrowed");
        ConversationCache three(1 << 20, 3);
        SavedConversation doc3 = image({1, 2, 3, 4, 5, 6, 30, 31, 32});
        doc3.checkpoints = {cp({1, 2, 3, 4, 5, 6}, true), cp({1, 2, 3, 4, 5, 6, 30}), cp({1, 2, 3, 4, 5, 6, 30, 31})};
        check(three.put(std::move(doc3)), "a conversation past its pinned prefix is parked");
        const auto past_pin = three.best(std::vector<int64_t>{1, 2, 3, 4, 5, 6, 30, 99}, {}, true);
        check(past_pin.tokens == 7 && !three.borrows(past_pin),
              "a match past the pinned prefix (the copy would carry the pin) is taken, not borrowed");
    }
    {
        ConversationCache disabled(0,4), no_slots(1024,0);
        check(!disabled.enabled() && !no_slots.enabled(), "both disable switches");
        check(!disabled.put(image({1,2,3})) && !no_slots.put(image({1,2,3})), "disabled cache stores nothing");
        check(disabled.best(a,{},true).tokens == 0, "disabled cache has no matches");
    }
    {
        // --conversation-cache-min-tokens: a conversation shorter than the minimum is not worth one of the slots.
        // Parking is a switch-time decision, so without this a client's short side requests park themselves and,
        // once the cache is full, evict the long conversation they were interleaved with (oldest first).
        ConversationCache any(1024, 4, 0), floor(1024, 4, 12288);
        check(any.enabled() && floor.enabled(), "the minimum does not disable the cache");
        check(any.wants(0) && any.wants(1) && any.wants(1 << 20), "0 parks every length, as before the flag");
        check(!floor.wants(0) && !floor.wants(1) && !floor.wants(12287), "below the minimum is not parked");
        check(floor.wants(12288) && floor.wants(12289), "the minimum itself and above are parked");
        // the CLI rejects a negative, but the predicate must not invert for one that reaches it another way
        ConversationCache negative(1024, 4, -1);
        check(negative.wants(0) && negative.wants(1), "a negative minimum parks everything, like 0");
        // wants() answers for the length alone; the gate is enabled() && wants(), so a disabled cache parks
        // nothing whatever the length - keep the two independent rather than folding one into the other
        ConversationCache disabled_min(0, 4, 12288);
        check(!disabled_min.enabled() && disabled_min.wants(1 << 20), "a disabled cache still answers for length");
    }
    {
        // layer-split parking: checkpoints moved apart into stage parts and put back, no running state copied
        auto running = [](std::initializer_list<int32_t> ids, uint8_t salt, size_t parts) {
            ConversationCheckpoint c;
            c.ids = ids;
            c.gdn.assign(256, salt);
            c.tails.assign(32, uint8_t(salt + 1));
            c.used = salt;
            for (size_t k = 0; k < parts; ++k) {
                ConversationCheckpoint p;
                p.gdn.assign(128, uint8_t(salt + 10 + k));
                c.stage_parts.push_back(std::move(p));
            }
            return c;
        };
        std::vector<ConversationCheckpoint> checks;
        checks.push_back(running({1, 2}, 3, 2));
        checks.push_back(running({1, 2, 3}, 5, 1));       // an incomplete set: kept aside, put back in place
        checks.push_back(running({1, 2, 3, 4}, 7, 2));
        const auto original = checks;
        const uint8_t* gdn0 = checks[0].gdn.data();
        const uint8_t* part1 = checks[2].stage_parts[1].gdn.data();
        checks[2].rope_level = 1;
        for (auto& p : checks[2].stage_parts) p.rope_level = 1;
        auto split = conversation_checkpoints_split(std::move(checks), 2);
        check(split.stage0[1].rope_level == 1 && split.parts[0][1].rope_level == 1 && split.parts[1][1].rope_level == 1,
              "split: every stage part keeps its RoPE level");
        check(checks.empty() && split.stage0.size() == 2 && split.rest.size() == 1 && split.parts.size() == 2 &&
              split.parts[0].size() == 2 && split.parts[1].size() == 2, "split: complete checkpoints apart, the other aside");
        check(split.stage0[0].stage_parts.empty() && split.parts[1][1].ids == original[2].ids &&
              split.parts[1][1].used == original[2].used && split.parts[0][0].gdn == original[0].stage_parts[0].gdn,
              "split: every stage part carries its checkpoint's ids and LRU stamp");
        check(split.stage0[0].gdn.data() == gdn0 && split.parts[1][1].gdn.data() == part1,
              "split moves the running state (same buffers, no copy)");
        std::vector<ConversationCheckpoint> back;
        check(conversation_checkpoints_merge(std::move(split), back) && back.size() == 3, "merge puts them back");
        bool same = true;
        for (size_t j = 0; j < back.size(); ++j) {
            same = same && back[j].ids == original[j].ids && back[j].gdn == original[j].gdn &&
                   back[j].tails == original[j].tails && back[j].used == original[j].used &&
                   back[j].stage_parts.size() == original[j].stage_parts.size();
            for (size_t k = 0; same && k < back[j].stage_parts.size(); ++k)
                same = back[j].stage_parts[k].gdn == original[j].stage_parts[k].gdn;
        }
        check(same, "merge(split(x)) == x, in the original order");
        check(back[0].gdn.data() == gdn0 && back[2].stage_parts[1].gdn.data() == part1, "merge moves them back too");

        auto torn = conversation_checkpoints_split(std::vector<ConversationCheckpoint>(original), 2);
        torn.parts[1].pop_back();
        check(!conversation_checkpoints_merge(std::move(torn), back) && back.empty(), "a stage short of a part is refused");
        auto mixed = conversation_checkpoints_split(std::vector<ConversationCheckpoint>(original), 2);
        mixed.parts[0][0].ids = {9, 9};
        check(!conversation_checkpoints_merge(std::move(mixed), back) && back.empty(), "a part of another checkpoint is refused");
        // a restored image: stage 0's checkpoints and each stage's, with no record of an incomplete one
        ConversationCheckpointSplit restored;
        restored.stage0.push_back(running({4, 5}, 11, 0));
        restored.parts.resize(2);
        for (auto& p : restored.parts) { auto c = running({4, 5}, 12, 0); p.push_back(std::move(c)); }
        check(conversation_checkpoints_merge(std::move(restored), back) && back.size() == 1 &&
              back[0].stage_parts.size() == 2, "a restored image's parts are all whole");
        auto none = conversation_checkpoints_split({}, 3);
        check(conversation_checkpoints_merge(std::move(none), back) && back.empty(), "no checkpoints: nothing to do");
    }
    {
        // #1503, the cross-conversation leak: the retained K/V of a restored conversation must never be reused to
        // park ANOTHER conversation the main session later holds (a batch slot gave its conversation back)
        auto kv = [](size_t n) {
            std::vector<ConversationKv> v(2);
            for (auto& l : v) l.k.resize(n, 1);
            return v;
        };
        ConversationCache cache(1 << 20, 4);
        const std::vector<int32_t> a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        std::vector<std::vector<ConversationKv>> st;
        st.push_back(kv(100));
        cache.retain(kv(500), 16, std::move(st), a);
        std::vector<int32_t> b(16, 99);
        auto other = cache.take_reuse_for(b);
        check(other.kv.empty() && other.stages.empty() && other.unchanged_tokens == 0,
              "another conversation never gets the retained K/V");
        check(cache.retained_bytes() == 0, "the retained K/V is dropped once refused");
        cache.retain(kv(500), 16, {}, a);
        check(cache.retained_tokens() == 16, "the retained extent is reported");
        std::vector<int32_t> cont(a.begin(), a.begin() + 10);
        cont.push_back(42);
        cont.push_back(43);
        auto partly = cache.take_reuse_for(cont);
        check(partly.unchanged_tokens == 10 && !partly.kv.empty(), "a conversation that diverges reuses only the shared prefix");
        std::vector<std::vector<ConversationKv>> st2;
        st2.push_back(kv(100));
        cache.retain(kv(500), 16, std::move(st2), a);
        cache.limit_reuse(9);
        auto same = cache.take_reuse_for(a);
        check(same.unchanged_tokens == 9 && same.stages.size() == 1 && same.stages[0].unchanged_tokens == 9,
              "the same conversation keeps the first rewrite's limit, on every stage");
        cache.retain(kv(500), 16);
        check(cache.take_reuse_for(a).kv.empty(), "retained K/V of unknown identity is never reused");

        // the sequence of the report: P restored (retained), a slot hands Q to the main session, Q is parked.  Q shares
        // only the system prompt with P (4 tokens): with the slot's drop, nothing is reused; without it (the ids check
        // alone), at most the shared system prompt
        const std::vector<int32_t> p = {7, 7, 7, 7, 100, 101, 102, 103, 104, 105};
        const std::vector<int32_t> q = {7, 7, 7, 7, 200, 201, 202, 203, 204, 205, 206, 207};
        std::vector<std::vector<ConversationKv>> stp;
        stp.push_back(kv(100));
        cache.retain(kv(500), 10, std::move(stp), p);
        (void) cache.take_reuse();   // copy_from_slot
        check(cache.take_reuse_for(q).kv.empty(), "a slot that gave its conversation back drops the retained K/V");
        std::vector<std::vector<ConversationKv>> stp2;
        stp2.push_back(kv(100));
        cache.retain(kv(500), 10, std::move(stp2), p);
        auto sys_only = cache.take_reuse_for(q);
        check(sys_only.unchanged_tokens == 4 && sys_only.stages.size() == 1 && sys_only.stages[0].unchanged_tokens == 4,
              "without the drop, only the shared system prompt is reused, on every stage");
        check(cache.retained_bytes() == 0, "taken once");
        // a conversation that is a strict extension of the retained one keeps the whole extent
        cache.retain(kv(500), 10, {}, p);
        std::vector<int32_t> p_more = p;
        p_more.push_back(300);
        check(cache.take_reuse_for(p_more).unchanged_tokens == 10, "the conversation's own continuation reuses all of it");
    }
    {
        // the later stages' retained K/V, kept with the first stage's and limited together
        auto kv = [](size_t n) {
            std::vector<ConversationKv> v(2);
            for (auto& l : v) l.k.resize(n, 1);
            return v;
        };
        ConversationCache cache(1 << 20, 4);
        std::vector<std::vector<ConversationKv>> stage_kv;
        stage_kv.push_back(kv(1000));
        stage_kv.push_back(kv(2000));
        cache.retain(kv(500), 40, std::move(stage_kv));
        check(cache.retained_bytes() >= 2 * (500 + 1000 + 2000), "retained bytes count every stage");
        cache.limit_reuse(30);
        auto r = cache.take_reuse();
        check(r.kv.size() == 2 && r.stages.size() == 2 && r.unchanged_tokens == 30 &&
              r.stages[0].unchanged_tokens == 30 && r.stages[1].unchanged_tokens == 30 &&
              r.stages[1].captured_tokens == 40, "every stage's reuse is limited to the first rewrite");
        check(cache.retained_bytes() == 0, "taken once");
        std::vector<std::vector<ConversationKv>> big;
        big.push_back(kv(1 << 20));
        cache.retain(kv(500), 40, std::move(big));
        check(cache.retained_bytes() == 0, "a stage's K/V over the budget drops the whole reuse");
        std::vector<std::vector<ConversationKv>> one;
        one.push_back(kv(100));
        cache.retain(kv(500), 40, std::move(one));
        cache.limit_reuse(0);
        check(cache.retained_bytes() == 0, "a rewrite from the start drops every stage's reuse");
        cache.retain(kv(500), 40);
        r = cache.take_reuse();
        check(r.kv.size() == 2 && r.stages.empty(), "no layer split: no stage reuse, as before");
    }
    {   // pin=N: a parked conversation that holds a pinned shared prefix is not the one evicted
        const size_t one = image({1,2,3}).bytes();
        auto pinned = image({1,2,3});
        pinned.checkpoints.push_back(ConversationCheckpoint{});
        pinned.checkpoints.back().ids = {1,2};
        pinned.checkpoints.back().pinned = true;
        pinned.checkpoints.back().gdn.resize(64, 1);
        const size_t pinned_bytes = pinned.bytes();
        ConversationCache big(pinned_bytes + one * 2 + 64, 3);
        check(pinned.pinned() && !image({1,2,3}).pinned(), "a conversation is pinned when one of its checkpoints is");
        check(big.put(std::move(pinned)), "the pinned conversation is parked first (the oldest)");
        check(big.put(image({7,8,9})) && big.put(image({4,5,6})) && big.size() == 3, "two more fill the slots");
        check(big.put(image({10,11,12})) && big.size() == 3 && big.evictions() == 1,
              "a fourth evicts the oldest unpinned one");
        check(big.best(std::vector<int32_t>{1,2,9,9}, {}, true).tokens == 2, "the pinned prefix is still found");
        ConversationCache tiny(pinned_bytes + 8, 2);
        auto p2 = image({1,2,3});
        p2.checkpoints.push_back(ConversationCheckpoint{});
        p2.checkpoints.back().ids = {1,2};
        p2.checkpoints.back().pinned = true;
        p2.checkpoints.back().gdn.resize(64, 1);
        check(tiny.put(std::move(p2)), "a pinned one fits an empty cache");
        check(!tiny.put(image({7,8,9})) && tiny.size() == 1, "nothing else fits beside it: parking is refused, the pin stays");
    }
    {   // the shared pool (park_policy.hpp): the budget moves with the live K/V; entries are released by serial
        const size_t one = image({1, 2, 3}).bytes();
        ConversationCache c(one * 4, 8);
        check(c.put(image({1, 2, 3}), 0, 10.0), "parked: a");
        check(c.put(image({4, 5, 6}), 0, 20.0, true), "parked: b, read back from its file");
        check(c.put(image({7, 8, 9}), 0, 30.0), "parked: c");
        const auto l = c.list();
        check(l.size() == 3 && l[0].tokens == 3 && l[0].parked_at == 10.0 && !l[0].on_disk && l[1].on_disk &&
                  l[2].parked_at == 30.0 && l[0].serial < l[1].serial && l[0].bytes == one, "listed oldest first, with their marks");
        check(c.size_live() == 3 && c.budget_live() == one * 4, "the beat thread's figures follow");
        c.set_budget(one);   // the live K/V grew: over budget now, but nothing leaves by itself
        check(c.size() == 3 && c.bytes() == one * 3 && c.budget() == one && c.enabled(), "a smaller budget evicts nothing by itself");
        check(!c.can_fit(one), "and admits nothing more");
        check(c.drop(l[1].serial) && c.size() == 2 && c.bytes() == one * 2 && c.released() == 1, "released by serial");
        check(!c.drop(l[1].serial), "a second release of the same entry does nothing");
        check(c.shared_serial(l[0].serial) != nullptr && c.shared_serial(l[1].serial) == nullptr, "found by serial while parked");
        check(c.list().size() == 2 && c.list()[1].parked_at == 30.0, "the marks stay with their entries");
        c.set_budget(0);     // the live K/V fills the pool
        check(c.enabled() && !c.put(image({10, 11, 12})), "a full pool refuses a park and keeps the cache on");
        check(c.size() == 2, "what is parked stays until it is released");
        c.set_budget(one * 4);
        check(c.put(image({10, 11, 12}), 0, 40.0) && c.size() == 3, "room again: parked");
        c.guard(c.list()[0].serial);
        check(!c.drop(c.list()[0].serial) && c.list()[0].keep, "the guarded donor is not released");
        c.unguard();
        SavedConversation pinned = image({20, 21, 22});
        pinned.checkpoints.emplace_back();
        pinned.checkpoints.back().ids = {20};
        pinned.checkpoints.back().pinned = true;
        c.set_budget(1u << 20);
        check(c.put(std::move(pinned), 0, 50.0) && c.list().back().keep && !c.drop(c.list().back().serial),
              "a pinned shared prefix is not released");
        check(c.clear() == 4 && c.list().empty() && c.size_live() == 0, "clear empties the marks too");
    }
    {   // PLAN-context-panel-idle: parked_tokens_live() - the parked conversations' positions beside their bytes
        // (the VRAM lines' parked_tok= field): put accumulates, eviction / drop / take / clear give them back.
        // The Monitor reads this engine figure and never derives tokens from bytes / kv_bytes_token (a parked
        // image carries checkpoints and n-gram state beside its K/V: mortar 12-10's derivation over-stated the
        // park by a third - 1,009,302 shown where the engine parked 758,306)
        const SavedConversation a = image({1}), b = image({2, 3}), d = image({4, 5, 6, 7}), e = image({8, 9});
        ConversationCache c(a.bytes() + b.bytes() + d.bytes() + e.bytes(), 3);   // the three slots: a fourth park evicts
        check(c.put(image({1}), 0, 10.0) && c.parked_tokens_live() == 1, "a park of one counts one");
        check(c.put(image({2, 3}), 0, 20.0) && c.put(image({4, 5, 6, 7}), 0, 30.0), "two more park");
        check(c.parked_tokens_live() == 7 && c.parked_bytes_live() == a.bytes() + b.bytes() + d.bytes(),
              "the positions accumulate beside the bytes");
        const auto l = c.list();
        check(c.put(image({8, 9}), 0, 40.0) && c.size() == 3 && c.evictions() == 1,
              "a fourth park evicts the oldest: the slots are full");
        check(c.parked_tokens_live() == 8, "the eviction gives one back, the park adds two: 7 - 1 + 2");
        check(c.drop(l[2].serial) && c.parked_tokens_live() == 4, "a release gives its four back");
        check(c.take(0).live.ids.size() == 2 && c.parked_tokens_live() == 2, "a take gives its two back");
        check(c.clear() == 1 && c.parked_tokens_live() == 0, "clear empties the positions too");
    }
    {   // PLAN-p124y2: a read-only external K/V (a file-mapping view, or a park's adoption alias into its turn
        // capture) must never enter the reuse pool that a later park continues into. The restore-site whole-image
        // guard (900c6fd17) already refuses it, but the cache must not trust its caller: retain() refuses it locally,
        // and a park then simply captures fresh - which is exactly the refused-adopt fallback this branch hunts.
        // (review MEDIUM-4: this module COMPILES against the pre-fix cache - the retain/retained_bytes/take_reuse
        //  checks name only the long-standing API, and the direct external_kv probes ride a dependent name through
        //  has_external_kv/enable_if, which resolves to a no-op without the new static - so the block's pre-fix red
        //  is a RUNTIME failure (pre-fix retain() kept an 8580-byte alias as the next park's reuse prefix), not a
        //  compile error: revert-tested with the old header on scratch/p124y2/conv_cache_prefix.)
        auto owned_layer = [](size_t n) {
            std::vector<ConversationKv> v(1);
            v[0].k.resize(n, 1);
            return v;
        };
        auto alias_layer = []() {
            auto owner = std::make_shared<std::vector<uint8_t>>(4096, 9);
            std::vector<ConversationKv> v(1);
            v[0].k = ConversationBuffer::alias(owner->data(), owner->size(), owner);   // read-only, charged RAM
            v[0].v = ConversationBuffer::alias(owner->data(), owner->size(), owner);
            return v;
        };
        auto view_layer = []() {
            auto owner = std::make_shared<std::vector<uint8_t>>(4096, 7);
            std::vector<ConversationKv> v(1);
            v[0].k = ConversationBuffer::view(owner->data(), owner->size(), owner);     // read-only, not charged
            return v;
        };
        ConversationCache cache(1u << 20, 4);
        const auto alias_kv = alias_layer(), view_kv = view_layer(), owned_kv = owned_layer(64);
        external_kv_probes<ConversationCache>(alias_kv, view_kv, owned_kv);

        cache.retain(alias_layer(), 16, {}, {1, 2, 3});
        check(cache.retained_bytes() == 0 && cache.retained_tokens() == 0,
              "PLAN-p124y2: an adopted (alias) K/V is never retained as the next park's reuse prefix");
        cache.retain(view_layer(), 16, {}, {1, 2, 3});
        check(cache.retained_bytes() == 0, "a file-mapped (view) K/V is never retained either");
        std::vector<std::vector<ConversationKv>> stage;
        stage.push_back(alias_layer());
        cache.retain(owned_layer(64), 16, std::move(stage), {1, 2, 3});
        check(cache.retained_bytes() == 0, "a stage image's aliased K/V refuses the whole reuse, not just its stage");
        cache.retain(owned_layer(64), 16, {}, {1, 2, 3});
        check(cache.retained_bytes() > 0 && cache.retained_tokens() == 16, "owned K/V is still retained as before");
        const auto taken = cache.take_reuse();
        check(taken.kv.size() == 1 && !taken.kv[0].k.external(), "the reused K/V handed to the park is owned");
    }
    {   // Q11 (SAGUARO_CKPT_SPREAD): the spread retention rule - the newest `tail`, one point every `spacing`
        // tokens anchored at the START (so deep points stay kept as the conversation grows), the pins and the root
        test_setenv("SAGUARO_CKPT_SPREAD", "32768");
        constexpr int64_t S = 32768;
        check(checkpoint_spread_tokens() == S, "SAGUARO_CKPT_SPREAD read (the test set it before the first use)");
        check(spread_keep(nullptr, 0, S, 2).empty(), "an empty chain keeps nothing");
        {   // the newest two, alone: below the first target there is nothing else to keep
            const int64_t lens[] = {1000, 2500};
            const auto keep = spread_keep(lens, 2, S, 2);
            check((keep == std::vector<size_t>{0, 1}), "two short checkpoints: the newest two are all");
        }
        {   // a fresh 229,376-token read: every 16,384 tokens saved; the rule thins to one every 32,768 + the newest
            std::vector<int64_t> lens;
            for (int64_t p = 16384; p <= 229376; p += 16384) lens.push_back(p);   // 14 points
            const auto keep = spread_keep(lens.data(), lens.size(), S, 2);
            std::vector<int64_t> kept;
            for (const size_t i : keep) kept.push_back(lens[i]);
            check((kept == std::vector<int64_t>{32768, 65536, 98304, 131072, 163840, 196608, 212992, 229376}),
                  "229K of 16K grid points keeps 8: one every 32,768 back to the start and the newest two");
            size_t worst = 0;
            for (size_t i = 1; i < kept.size(); ++i) worst = std::max(worst, (size_t) (kept[i] - kept[i - 1]));
            check(worst <= (size_t) S, "no gap between kept points exceeds the spacing");
            check(keep.size() <= (size_t) spread_max_checkpoints(lens.back()), "within the session files' bound");
            // the next turn adds a checkpoint: the deep points a re-read needs stay exactly where they were
            lens.push_back(245760);
            const auto keep2 = spread_keep(lens.data(), lens.size(), S, 2);
            for (const size_t i : {1u, 3u, 5u, 7u, 9u, 11u})
                check(std::find(keep2.begin(), keep2.end(), i) != keep2.end(),
                      "a kept deep point survives the next turn (anchored at the start, not the end)");
            check(std::find(keep2.begin(), keep2.end(), lens.size() - 1) != keep2.end(),
                  "the newest checkpoint is kept as one of the newest two");
        }
        {   // a conversation grown in 5K turns: candidates only where the turns ended; the kept set covers it
            std::vector<int64_t> lens;
            for (int64_t p = 5000; p <= 208407; p += 5000) lens.push_back(p);
            const auto keep = spread_keep(lens.data(), lens.size(), S, 2);
            check(keep.size() >= 2, "the newest two always stay");
            size_t worst = 0;
            for (size_t i = 1; i < keep.size(); ++i)
                worst = std::max(worst, (size_t) (lens[keep[i]] - lens[keep[i - 1]]));
            check(worst <= (size_t) S + 5000,
                  "a divergence anywhere re-reads at most the spacing (plus one turn's worth of candidates)");
            check(lens[keep.front()] > 0 && (uint64_t) lens[keep.front()] <= (uint64_t) S,
                  "the walk comes back within one spacing of the start (below it a re-read is shorter than one)");
        }
        {   // the ASCENDING precondition of the rule: a batch slot's chain is not ordered (a read appends its grid
            // points and then the message / turn checkpoint), so the settle and the hand-off copy order it first
            std::vector<int64_t> slot = {32768, 65536, 98304, 131072, 163840, 196608, 212992, 150000};
            const auto gap = [&](const std::vector<size_t>& keep) {
                std::vector<int64_t> kept;
                for (const size_t i : keep) kept.push_back(slot[i]);
                std::sort(kept.begin(), kept.end());
                int64_t worst = 0;
                for (size_t i = 1; i < kept.size(); ++i) worst = std::max(worst, kept[i] - kept[i - 1]);
                return worst;
            };
            check(gap(spread_keep(slot.data(), slot.size(), S, 2)) > S,
                  "fed as an un-ordered chain holds: the walk anchors at the shallow last item and drops the deeper points");
            std::sort(slot.begin(), slot.end());
            check(gap(spread_keep(slot.data(), slot.size(), S, 2)) <= S,
                  "ordered first, as the settle and the hand-off do: no gap above the spacing is left");
        }
        {   // a pinned prefix and the root are kept wherever the walk would drop them
            const int64_t lens[] = {2000, 4000, 70000, 90000};
            const bool pins[] = {true, false, false, false};
            const auto keep = spread_keep(lens, 4, S, 2, pins, 0);
            check(std::find(keep.begin(), keep.end(), 0) != keep.end(), "a pinned prefix below the first target stays");
            const auto keep_r = spread_keep(lens, 4, S, 2, nullptr, 1);
            check(std::find(keep_r.begin(), keep_r.end(), 1) != keep_r.end(), "the named root index is kept");
        }
        {   // the rule off: only the newest `tail` (and the pins/root) - tail 1 is the session file's old choice
            const int64_t lens[] = {1000, 40000, 80000};
            const auto off = spread_keep(lens, 3, 0, 1);
            check((off == std::vector<size_t>{2}), "spacing 0, tail 1: the newest alone (the file's old rule)");
            const bool pins[] = {true, false, false};
            const auto off_p = spread_keep(lens, 3, 0, 1, pins, 0);
            check((off_p == std::vector<size_t>{0, 2}), "spacing 0: the pin joins the newest");
        }
        check(spread_max_checkpoints(229376) >= 7 + 2, "the bound holds the targets, the newest two and pins");
    }
    std::printf("conversation_cache_test: %d checks passed\n", checks);
}
