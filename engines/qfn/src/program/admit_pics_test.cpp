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
#include "saguaro_qfn/program/picture_keys.hpp"      // a picture request's marks

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::ConversationImageKey;
using strata::program::admit_pics::imgs_below;
using strata::program::admit_pics::pre_read_eligible;
using strata::program::admit_pics::slot_attracts;
using strata::program::admit_pics::slot_candidate;
using strata::program::admit_pics::state_matches;
using strata::program::read_picture_marks;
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
        const auto place = [&](const std::vector<std::vector<int32_t>>& chat, const std::vector<std::vector<ConversationImageKey>>& pics,
                               const std::vector<int32_t>& next, const std::vector<ConversationImageKey>& req, int busy_from) {
            std::vector<ci::SlotView> v(4);
            for (int b = 0; b < 4; ++b) {
                const auto& ids = chat[(size_t) b];
                v[(size_t) b].slot = b;
                v[(size_t) b].busy = b >= busy_from;
                v[(size_t) b].group = b / 2;
                v[(size_t) b].used = (uint64_t) (b == 0 ? 1 : 10 + b);   // slot 0 is the least recently used
                if (ids.empty()) continue;
                v[(size_t) b].full = true;
                const int64_t shared = std::max(ci::held_prefix(ids, next), ci::edited_prefix(ids, next));
                v[(size_t) b].held = slot_attracts(pics[(size_t) b], req, shared) ? &ids : nullptr;
            }
            ci::Table t;
            return ci::decide(next, 0, false, t, v, 2, 2, true, true);
        };
        std::vector<std::vector<int32_t>> chat(4);
        std::vector<std::vector<ConversationImageKey>> pics(4);
        for (int c = 0; c < 4; ++c) {
            for (int i = 0; i < 6000; ++i) chat[(size_t) c].push_back(100000 * (c + 1) + i);
            pics[(size_t) c] = {{3000, (uint64_t) (70 + c)}};
        }
        std::vector<int32_t> next = chat[1];
        for (int i = 0; i < 200; ++i) next.push_back(900000 + i);
        ci::Decision d = place(chat, pics, next, {{3000, 71}}, 2);
        check(d.slot == 1 && d.reused == 6000, "a picture chat's next turn goes to the slot that holds it");
        d = place(chat, pics, next, {{3000, 71}, {6100, 99}}, 2);
        check(d.slot == 1 && d.reused == 6000, "a new picture after what the slot holds changes nothing");

        // the same words about another picture of the same size: the same tokens, another chat
        for (int c : {1, 2, 3}) chat[(size_t) c].clear();
        d = place(chat, pics, chat[0], {{3000, 5}}, 4);
        check(d.slot != 0 && d.reused == 0, "another picture's chat takes an empty slot, not the one with the same tokens");
        d = place(chat, pics, chat[0], {{3000, 70}}, 4);
        check(d.slot == 0, "the same picture's goes to the slot that holds it");
        // a new text chat: slot 0 holds pictures and is the newer one, slot 1 an older text chat - neither is empty
        std::vector<ci::SlotView> v(2);
        const std::vector<int32_t> text(1000, 77);
        v[0].full = v[1].full = true;
        v[0].used = 9;
        v[1].slot = 1, v[1].used = 3, v[1].held = &text;
        ci::Table t;
        check(ci::decide(chat[0], 0, false, t, v, 1, 0, true, true).slot == 1, "a picture chat's slot is not an empty one to a text request");
    }

    // ---- the marks conv_place reads from the request's embeddings file
    {
        const std::string path = "admit_pics_test.dsi";
        const auto write = [&](float second) {
            std::FILE* f = std::fopen(path.c_str(), "wb");
            check(f != nullptr, "the embeddings file is written");
            for (float v : {1.0f, second}) {
                const int32_t hdr[5] = {0x31455653, 4, 2, 2, 3};
                const std::vector<float> rows(12, v);
                std::fwrite(hdr, sizeof(int32_t), 5, f);
                std::fwrite(rows.data(), sizeof(float), rows.size(), f);
            }
            std::fclose(f);
        };
        const std::vector<int32_t> prompt{1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3};
        std::vector<ConversationImageKey> a, b;
        write(2.0f);
        check(read_picture_marks(path, prompt, 9, {}, a) && a.size() == 2 && a[0].start == 1 && a[1].start == 6, "each picture has its place");
        write(3.0f);
        check(read_picture_marks(path, prompt, 9, {}, b) && a[0] == b[0] && !(a[1] == b[1]), "and the key of its own rows");
        check(!read_picture_marks(path, {1, 9, 9, 9, 9, 2}, 9, {}, b), "a file with more pictures than the prompt has no keys");
        check(read_picture_marks(path, prompt, 9, {7, 8}, a) && a[0].hash != a[1].hash, "the server's keys are taken when they come");
        write(2.0f);
        check(read_picture_marks(path, prompt, 9, {7, 8}, b) && a == b, "and then the rows do not count");
        {   // delta: what the text after a picture adds to its cell (its longer side less its rows): 2-4, twice
            int64_t delta = 999;
            check(read_picture_marks(path, prompt, 9, {7, 8}, b, &delta) && delta == -4, "two 2x2 pictures add -4 to a cell");
            std::FILE* f = std::fopen(path.c_str(), "wb");
            check(f != nullptr, "the embeddings file is written");
            const int32_t hdr[5] = {0x31455653, 4, 3, 2, 3};
            const std::vector<float> rows(12, 1.0f);
            std::fwrite(hdr, sizeof(int32_t), 5, f);
            std::fwrite(rows.data(), sizeof(float), rows.size(), f);
            std::fclose(f);
            check(read_picture_marks(path, {1, 9, 9, 9, 9, 2}, 9, {}, b, &delta) && delta == -1,
                  "one 3x2 picture adds its longer side less its rows");
        }
        {   // a large picture: its first rows are its mark, the next picture's header is found after all of them
            std::FILE* f = std::fopen(path.c_str(), "wb");
            check(f != nullptr, "the embeddings file is written");
            for (int k = 0; k < 2; ++k) {
                const int32_t hdr[5] = {0x31455653, 4, 2, 2, 5000};
                std::vector<float> rows(20000, 1.0f);
                rows[0] = (float) k;
                std::fwrite(hdr, sizeof(int32_t), 5, f);
                std::fwrite(rows.data(), sizeof(float), rows.size(), f);
            }
            std::fclose(f);
            check(read_picture_marks(path, prompt, 9, {}, a) && a.size() == 2 && a[0].hash != a[1].hash, "two large pictures, two marks");
            const std::vector<float> rows(20000, 0.0f);
            std::vector<float> second(20000, 1.0f);
            check(a[1].hash == strata::program::picture_mark(4, 2, 2, second.data(), second.size() * sizeof(float), nullptr) &&
                  a[1].hash != strata::program::picture_mark(4, 2, 2, rows.data(), rows.size() * sizeof(float), nullptr),
                  "the read's mark, from its rows in memory, is the file's");
        }
        std::remove(path.c_str());
        check(!read_picture_marks(path, prompt, 9, {}, b), "no file, no keys");
        write(2.0f);
        {
            std::FILE* f = std::fopen(path.c_str(), "rb");
            check(f != nullptr && strata::program::count_pictures(f) == 2, "the pictures are counted from the headers");
            std::vector<char> all(4096);
            const size_t n = std::fread(all.data(), 1, all.size(), f);
            std::fclose(f);
            f = std::fopen(path.c_str(), "wb");
            std::fwrite(all.data(), 1, n - 8, f);
            std::fclose(f);
            f = std::fopen(path.c_str(), "rb");
            check(strata::program::count_pictures(f) == 0, "a file cut short has none");
            std::fclose(f);
        }
        std::remove(path.c_str());
    }

    std::printf("admit_pics_test: %d checks\n", checks);
    return 0;
}