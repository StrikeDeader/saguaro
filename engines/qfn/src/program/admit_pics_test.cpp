// GitHub #36: what a state a slot holds owes a picture request before the request may go on from it
// (include/saguaro_qfn/program/admit_pics.hpp), and the slot admission's own decision built on it
// (include/saguaro_qfn/program/admit_reuse.hpp).
//
// The case it was written for: with SAGUARO_SLOT_ADMIT (the default) a conversation with a picture was read again
// from the checkpoint before its first picture on every turn, even for an identical request - 15,270 tokens, 0
// reused, 10.6 s; after, 15,265 reused, 1.0 s.  Three causes, all here: the reader pool's pre-read matched without
// the pictures' keys, the slots' own states were skipped for any picture conversation, and the restore dropped the
// checkpoints that hold pictures.  A picture is its PLACE and its KEY (#2228): the placeholder tokens of two
// different pictures of the same size are the same tokens, so "same tokens" is not "same picture".
//
// Every case is a pure decision on plain figures - no device, no engine, no environment.
#include "saguaro_qfn/program/admit_pics.hpp"

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey (a picture: its place, its key)
#include "saguaro_qfn/program/admit_reuse.hpp"       // the slot admission's own decision, built on the rules below
#include "saguaro_qfn/program/conv_identity.hpp"     // the placement's decision (which slot a request is sent to)

#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::core::ConversationImageKey;
using strata::program::admit_pics::imgs_below;
using strata::program::admit_pics::pre_read_eligible;
using strata::program::admit_pics::slot_attracts;
using strata::program::admit_pics::slot_candidate;
using strata::program::admit_pics::state_matches;
using strata::program::admit_reuse::pick;
using strata::program::admit_reuse::Slot;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
ConversationImageKey pic(int64_t start, uint64_t hash) { return ConversationImageKey{start, hash}; }
std::vector<int64_t> prompt(size_t n) {   // distinct tokens, so no two prefixes match by accident
    std::vector<int64_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = (int64_t) (1000 + i);
    return p;
}
std::vector<int32_t> first(const std::vector<int64_t>& p, size_t k) {
    std::vector<int32_t> v(k < p.size() ? k : p.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) p[i];
    return v;
}
}  // namespace

int main() {
    const std::vector<int64_t> p = prompt(400);
    const std::vector<int32_t> ids191 = first(p, 191);
    const std::vector<int32_t> ids60 = first(p, 60);
    const std::vector<ConversationImageKey> none;
    // one picture at token 20 of the prompt, its key h1
    const std::vector<ConversationImageKey> one{{20, 0xA11CE}};
    const std::vector<ConversationImageKey> other{{20, 0xBEEF}};   // the same place, another picture
    const std::vector<ConversationImageKey> two{{20, 0xA11CE}, {300, 0xC0DE}};

    // ---- imgs_below: the keys a state ending at L was written with
    check(imgs_below(two, 0).empty(), "no key is below token 0");
    check(imgs_below(two, 21).size() == 1 && imgs_below(two, 21)[0].start == 20, "the key at 20 is below 21");
    check(imgs_below(two, 20).empty(), "a key AT its end is not below it (the state was written before it)");
    check(imgs_below(two, 21).size() == 1, "a key at 20 is below 21");
    check(imgs_below(two, 250).size() == 1, "the key at 300 is not below 250");
    check(imgs_below(two, 1000).size() == 2, "every key is below the end of the conversation");
    check(imgs_below(none, 1000).empty(), "a text conversation holds no keys");

    // ---- state_matches: the same picture is reused, another one is not
    check(state_matches(one, one, 400), "the same picture, the same state: reused");
    check(!state_matches(one, other, 400), "the same tokens and another picture's key: NOT reused");
    check(!state_matches(one, none, 400), "a picture state is no source for a text request");
    check(!state_matches(none, one, 400), "a text state is no source for a picture request");
    check(state_matches(none, none, 400), "a text request goes on from a text state, as before #36");
    // a picture replaced in the history: the conversation up to the replacement is still the same one
    check(!state_matches(two, {{20, 0xA11CE}, {300, 0xFACE}}, 400), "a picture replaced in the history: not reused");
    check(state_matches(imgs_below(two, 250), {{20, 0xA11CE}, {300, 0xFACE}}, 250),
          "a state ending before the replaced picture is still the same conversation");
    // a checkpoint of the picture conversation, and one above the picture
    check(state_matches(imgs_below(one, 191), one, 191), "the slot's 191-token state carries the picture at 20");
    check(!state_matches(none, one, 191), "the slot's state before its first picture is no source for the picture");

    // ---- slot_candidate: a text request never takes a picture slot
    check(!slot_candidate(true, none), "a text request never takes a picture slot");
    check(slot_candidate(true, one), "a picture request may take a picture slot");
    check(slot_candidate(false, none), "a text request takes a text slot");
    check(slot_candidate(false, one), "a picture request may take a text slot (its keys match nothing there)");

    // ---- the saved-file path: the reader pool's pre-read is a text request's
    check(pre_read_eligible(none), "a text request's file may come from the reader pool's pre-read");
    check(!pre_read_eligible(one), "a picture request's file is the inline fetch's, which matches its keys");

    // ---- the slot admission's own decision (admit_reuse.hpp), on the rules above
    {   // the reported case: slot 0 holds turn 1 of a picture conversation, its follow-up goes elsewhere
        Slot s;
        s.slot = 0;
        s.usable = slot_candidate(true, one);
        s.ids = &ids191;
        strata::program::admit_reuse::Checkpoint k;
        k.ids = &ids60;
        k.images = !state_matches(imgs_below(one, 60), one, 60);   // (not this request's pictures)
        k.complete = true;
        s.checks.push_back(k);
        const auto got = pick(p, false, false, {s});
        check(got.slot == 0 && got.tokens == 191, "a picture conversation resumes past its first picture");
        check(got.checkpoint == SIZE_MAX, "and takes the slot's whole conversation, not its shallower checkpoint");
    }
    {   // another picture of the same size: the same tokens, another key
        Slot s;
        s.slot = 0;
        s.usable = slot_candidate(true, other);
        s.ids = state_matches(one, other, (int64_t) ids191.size()) ? &ids191 : nullptr;
        const auto got = pick(p, false, false, {s});
        check(got.slot == -1 && got.tokens == 0, "another picture's key: the slot's state is no source");
    }
    {   // a text request beside a picture slot
        Slot s;
        s.slot = 0;
        s.usable = slot_candidate(true, none);
        s.ids = &ids191;
        const auto got = pick(p, false, false, {s});
        check(got.slot == -1, "a text request never takes a picture slot");
    }
    {   // a checkpoint inside the picture conversation, of the request's own picture
        Slot s;
        s.slot = 0;
        s.usable = slot_candidate(true, one);
        s.ids = &ids191;
        strata::program::admit_reuse::Checkpoint k;
        k.ids = &ids60;
        k.images = !state_matches(imgs_below(one, 60), one, 60);
        k.complete = true;
        s.checks.push_back(k);
        const auto got = pick(first(p, 100), false, false, {s});
        check(got.slot == 0 && got.tokens == 60 && got.checkpoint == 0, "the slot's checkpoint of the same picture");
    }
    {   // the same, of another picture: the checkpoint is passed over and so is the slot's whole state
        Slot s;
        s.slot = 0;
        s.usable = slot_candidate(true, other);
        s.ids = state_matches(one, other, (int64_t) ids191.size()) ? &ids191 : nullptr;
        strata::program::admit_reuse::Checkpoint k;
        k.ids = &ids60;
        k.images = !state_matches(imgs_below(one, 60), other, 60);
        k.complete = true;
        s.checks.push_back(k);
        const auto got = pick(first(p, 100), false, false, {s});
        check(got.slot == -1, "another picture's key: neither the slot nor its checkpoint is a source");
    }

    // ---- the placement (conv_place): every slot holds a picture chat, the chat of slot 0 has ended, and slot 1's chat
    //      sends its next turn while slots 2 and 3 answer.  When a picture slot looked empty here, the turn went to slot
    //      0, the next one in line took slot 1, and both conversations were read again (75K tokens: 13K reused)
    {
        namespace ci = strata::program::conv_identity;
        std::vector<std::vector<int32_t>> chat(4);
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < 6000; ++i) chat[(size_t) c].push_back(100000 * (c + 1) + i);
        std::vector<int32_t> next = chat[1];
        for (int i = 0; i < 200; ++i) next.push_back(900000 + i);
        const auto place = [&](bool picture_request) {
            std::vector<ci::SlotView> v(4);
            for (int b = 0; b < 4; ++b) {
                v[(size_t) b].slot = b;
                v[(size_t) b].busy = b >= 2;
                v[(size_t) b].group = b / 2;
                v[(size_t) b].used = (uint64_t) (10 + b);
                v[(size_t) b].held = slot_attracts(true, true, picture_request) ? &chat[(size_t) b] : nullptr;
            }
            ci::Table t;
            return ci::decide(next, 0, false, t, v, 2, 2, true, true);
        };
        const ci::Decision d = place(true);
        check(d.slot == 1 && d.reused == 6000, "a picture chat's next turn goes to the slot that holds it");
        check(place(false).reused == 0, "a text request is not drawn to a picture slot");
        check(!slot_attracts(false, false, false) && !slot_attracts(false, true, true), "a slot that holds nothing draws nothing");
        check(slot_attracts(true, false, false) && slot_attracts(true, false, true), "a text slot draws as before");
    }

    // ---- the placement, another picture of the same size in the same words (the same tokens): with a slot free, the new
    //      chat leaves the held one alone; a picture replaced late in the chat is that chat edited and keeps its slot
    {
        namespace ci = strata::program::conv_identity;
        using strata::program::admit_pics::pictures_draw;
        std::vector<int32_t> ask;
        for (int i = 0; i < 4000; ++i) ask.push_back(i);
        std::vector<int32_t> held = ask;
        held.push_back(ci::kTurnToken);   // the reply's header, then the reply
        for (int i = 0; i < 300; ++i) held.push_back(500000 + i);
        std::vector<int32_t> next = ask;
        next.push_back(ci::kTurnToken);
        next.push_back(9);
        const std::vector<ConversationImageKey> pics{{1000, 1}};
        const auto place = [&](const std::vector<uint64_t>& req_keys, bool empty_slot) {
            std::vector<ci::SlotView> v(2);
            for (int b = 0; b < 2; ++b) v[(size_t) b].slot = b;
            v[0].full = true;
            v[0].used = 7;
            if (slot_attracts(true, true, true) && pictures_draw(pics, {0xa}, req_keys, held.size(), ci::kEditKeeps)) v[0].held = &held;
            const std::vector<int32_t> other(1000, 77);
            if (!empty_slot) { v[1].held = &other; v[1].full = true; v[1].used = 3; }
            ci::Table t;
            return ci::decide(next, 0, false, t, v, 1, 0, true, true).slot;
        };
        check(place({0xa}, true) == 0, "the same picture again: the slot that holds it");
        check(place({0xb}, true) == 1, "another picture of the same size: the empty slot, not the held chat's");
        check(place({0xb}, false) == 1, "no slot empty: the least recently used one, a picture chat's is not an empty one");
        check(place({}, true) == 0, "no keys from the server: the tokens decide");
        const std::vector<ConversationImageKey> two{{1000, 1}, {3900, 2}};
        check(pictures_draw(two, {0xa, 0xb}, {0xa, 0xc}, held.size(), ci::kEditKeeps), "a picture replaced late in the chat: still its slot");
        check(!pictures_draw(two, {0xa, 0xb}, {0xc, 0xb}, held.size(), ci::kEditKeeps), "its first picture replaced: not its slot");
    }

    std::printf("admit_pics_test: %d checks\n", checks);
    return 0;
}