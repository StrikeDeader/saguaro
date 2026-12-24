// Step 4 of PLAN-pr-35-37: a TEXT request takes exactly the decisions it took before GitHub #36.
//
// #36 replaced "does this state hold pictures?" with "are the pictures below this state's end the request's?".
// For a text request - no pictures, so no keys - the two must be the same rule, or a text conversation's reuse
// would change with a patch about pictures.  This is that proof as a table: every row is a state a slot may hold
// and the question the admission asks of it, evaluated twice - the old rule (the pre-#36 expressions, written out
// here) and the new one (strata::program::admit_pics, with empty picture keys) - and compared.  The rows are the
// cross product of what a slot holds and what its checkpoints hold, plus the named cases the PR's own correctness
// list names for a text request.
//
// Pure decisions on plain figures: no device, no engine, no environment.
#include "saguaro_qfn/program/admit_pics.hpp"

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey (a picture: its place, its key)
#include "saguaro_qfn/program/admit_reuse.hpp"       // the slot admission's own decision, on both rules

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::ConversationImageKey;
using strata::program::admit_pics::pre_read_eligible;
using strata::program::admit_pics::slot_candidate;
using strata::program::admit_pics::state_matches;
using strata::program::admit_reuse::pick;
using strata::program::admit_reuse::Slot;

namespace {
int checks = 0;
int fails = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}
ConversationImageKey pic(int64_t start, uint64_t hash) { return ConversationImageKey{start, hash}; }

// ---- the two rules, side by side.  `req` is the request's pictures' keys: EMPTY throughout this file.
struct Rules {
    // the slot is a candidate at all
    bool (*old_usable)(bool slot_has_pics);
    bool (*new_usable)(bool slot_has_pics, const std::vector<ConversationImageKey>& req);
    // its whole conversation may be compared
    bool (*old_ids)(bool slot_has_pics, const std::vector<ConversationImageKey>& slot_imgs, int64_t L);
    bool (*new_ids)(bool slot_has_pics, const std::vector<ConversationImageKey>& slot_imgs,
                    const std::vector<ConversationImageKey>& req, int64_t L);
    // a checkpoint's `images` flag (admit_reuse.hpp: "not this request's pictures")
    bool (*old_ck)(const std::vector<ConversationImageKey>& ck_imgs);
    bool (*new_ck)(const std::vector<ConversationImageKey>& ck_imgs,
                   const std::vector<ConversationImageKey>& req, int64_t L);
    // the saved-file path: the reader pool's pre-read is this request's
    bool (*old_pre)(const std::vector<ConversationImageKey>& req);
    bool (*new_pre)(const std::vector<ConversationImageKey>& req);
};

bool old_usable(bool slot_has_pics) { return !slot_has_pics; }
bool new_usable(bool slot_has_pics, const std::vector<ConversationImageKey>& req) {
    return slot_candidate(slot_has_pics, req);
}
bool old_ids(bool slot_has_pics, const std::vector<ConversationImageKey>&, int64_t) { return !slot_has_pics; }
bool new_ids(bool slot_has_pics, const std::vector<ConversationImageKey>& slot_imgs,
             const std::vector<ConversationImageKey>& req, int64_t L) {
    return new_usable(slot_has_pics, req) && state_matches(slot_imgs, req, L);
}
bool old_ck(const std::vector<ConversationImageKey>& ck_imgs) { return !ck_imgs.empty(); }
bool new_ck(const std::vector<ConversationImageKey>& ck_imgs, const std::vector<ConversationImageKey>& req, int64_t L) {
    return !state_matches(ck_imgs, req, L);
}
bool old_pre(const std::vector<ConversationImageKey>&) { return true; }
bool new_pre(const std::vector<ConversationImageKey>& req) { return pre_read_eligible(req); }

const Rules kRules{old_usable, new_usable, old_ids, new_ids, old_ck, new_ck, old_pre, new_pre};

// The admission's own decision, on either rule: which slot, how deep.
struct Source {
    int slot = -1;
    int64_t tokens = 0;
    size_t checkpoint = SIZE_MAX;
};
Source pick_with(const Rules& r, bool slot_has_pics, const std::vector<ConversationImageKey>& slot_imgs,
                 const std::vector<ConversationImageKey>& ck_imgs, int64_t ids_len, int64_t ck_len,
                 const std::vector<int64_t>& ids, bool new_rule) {
    const std::vector<ConversationImageKey> req;   // (a text request: no pictures)
    std::vector<int32_t> held((size_t) ids_len);
    for (size_t i = 0; i < held.size(); ++i) held[i] = (int32_t) ids[i];
    std::vector<int32_t> ckt((size_t) ck_len);
    for (size_t i = 0; i < ckt.size(); ++i) ckt[i] = (int32_t) ids[i];
    Slot s;
    s.slot = 0;
    const bool usable = new_rule ? r.new_usable(slot_has_pics, req) : r.old_usable(slot_has_pics);
    s.usable = usable;
    const bool ids_ok = new_rule ? r.new_ids(slot_has_pics, slot_imgs, req, ids_len) : r.old_ids(slot_has_pics, slot_imgs, ids_len);
    s.ids = ids_ok ? &held : nullptr;
    strata::program::admit_reuse::Checkpoint k;
    k.ids = &ckt;
    k.images = new_rule ? r.new_ck(ck_imgs, req, ck_len) : r.old_ck(ck_imgs);
    k.complete = true;
    s.checks.push_back(k);
    const auto got = pick(ids, false, false, {s});
    return Source{got.slot, got.tokens, got.checkpoint};
}
}  // namespace

int main() {
    std::vector<int64_t> p(400);
    for (size_t i = 0; i < p.size(); ++i) p[i] = (int64_t) (1000 + i);

    // the table: what a slot holds (its own pictures, its conversation's length) x what its checkpoint holds
    struct Row {
        const char* name;
        bool slot_has_pics;
        std::vector<ConversationImageKey> slot_imgs;
        std::vector<ConversationImageKey> ck_imgs;
        int64_t ids_len;
        int64_t ck_len;
    };
    const std::vector<Row> rows = {
        {"a text slot, a text checkpoint", false, {}, {}, 191, 60},
        {"a text slot, a picture checkpoint", false, {}, {pic(20, 0xA11CE)}, 191, 60},
        {"a text slot, a checkpoint above a picture", false, {}, {pic(20, 0xA11CE)}, 191, 300},
        {"a picture slot, its own picture's checkpoint", true, {pic(20, 0xA11CE)}, {pic(20, 0xA11CE)}, 191, 60},
        {"a picture slot, a text checkpoint", true, {pic(20, 0xA11CE)}, {}, 191, 60},
        {"a picture slot, another picture's checkpoint", true, {pic(20, 0xA11CE)}, {pic(20, 0xBEEF)}, 191, 60},
        {"a two-picture slot", true, {pic(20, 0xA11CE), pic(300, 0xC0DE)}, {pic(20, 0xA11CE)}, 191, 60},
        {"a picture slot at the checkpoint's end", true, {pic(20, 0xA11CE)}, {pic(20, 0xA11CE)}, 60, 60},
        {"a text slot with nothing held", false, {}, {}, 0, 0},
    };

    for (const Row& r : rows) {
        const std::string n = r.name;
        // the three questions the admission asks of a state, old rule vs new
        check(kRules.old_usable(r.slot_has_pics) == kRules.new_usable(r.slot_has_pics, {}),
              n + ": is the slot a candidate");
        check(kRules.old_ids(r.slot_has_pics, r.slot_imgs, r.ids_len) ==
                  kRules.new_ids(r.slot_has_pics, r.slot_imgs, {}, r.ids_len),
              n + ": may its whole conversation be compared");
        check(kRules.old_ck(r.ck_imgs) == kRules.new_ck(r.ck_imgs, {}, r.ck_len),
              n + ": is its checkpoint's flag the same");
        // and the decision built on them
        const Source a = pick_with(kRules, r.slot_has_pics, r.slot_imgs, r.ck_imgs, r.ids_len, r.ck_len, p, false);
        const Source b = pick_with(kRules, r.slot_has_pics, r.slot_imgs, r.ck_imgs, r.ids_len, r.ck_len, p, true);
        check(a.slot == b.slot && a.tokens == b.tokens && a.checkpoint == b.checkpoint,
              n + ": the source it picks is the same");
    }

    // the saved-file path: the reader pool's pre-read is a text request's, on both rules
    check(kRules.old_pre({}) == kRules.new_pre({}), "the saved-file path: the pre-read is taken for a text request");
    check(kRules.new_pre({}), "and it is taken (the inline fetch is no use to it)");

    // the named cases, stated on their own
    {
        check(!kRules.new_usable(true, {}), "a text request never takes a picture slot");
        check(kRules.new_usable(false, {}), "a text request takes a text slot");
        check(!kRules.new_ids(true, {pic(20, 0xA11CE)}, {}, 191), "nor its conversation, however deep");
        check(kRules.new_ck({pic(20, 0xA11CE)}, {}, 60), "a picture checkpoint is no source for a text request");
        check(!kRules.new_ck({}, {}, 60), "a text checkpoint is");
    }

    // the slot's own state (adm_prepare's own_pics) and the two settle/restore rules are the same comparison
    for (const Row& r : rows) {
        check((r.slot_imgs == std::vector<ConversationImageKey>{}) ==
                  state_matches(r.slot_imgs, {}, r.ids_len),
              std::string(r.name) + ": the slot's own state - holds no pictures, or matches an empty request");
        check((r.ck_imgs == std::vector<ConversationImageKey>{}) == state_matches(r.ck_imgs, {}, r.ck_len),
              std::string(r.name) + ": its checkpoint - the settle and the restore ask the same question");
    }

    if (fails != 0) {
        std::fprintf(stderr, "admit_text_parity_test: %d of %d checks FAILED\n", fails, checks);
        return 1;
    }
    std::printf("admit_text_parity_test: %d checks\n", checks);
    return 0;
}