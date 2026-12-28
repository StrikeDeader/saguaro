// slot_persist.hpp: which --batch slot conversation --session-dir saves before the slot is overwritten.
#include "saguaro_qfn/program/slot_persist.hpp"

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey (a picture: its place, its key)

#include <cstdio>
#include <utility>
#include <vector>

using Pic = strata::core::ConversationImageKey;
using strata::program::slot_ids_continue;
using strata::program::slot_leaves_conversation;
using strata::program::slot_persist_wanted;
using strata::program::slot_take_after_save;
using strata::program::SlotTake;

namespace {
Pic pic(int64_t start, uint64_t hash) { return Pic{start, hash}; }
using Others = std::vector<std::pair<const std::vector<int32_t>*, const std::vector<Pic>*>>;
}  // namespace

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    const std::vector<int32_t> a{1, 2, 3, 4}, a_more{1, 2, 3, 4, 5, 6}, a_turn{1, 2, 3, 9, 9}, b{7, 8, 9}, none;
    const std::vector<Pic> no_pics;
    CHECK(slot_ids_continue(a_more, a));
    CHECK(slot_ids_continue(a, a));
    CHECK(!slot_ids_continue(a, a_more));
    CHECK(!slot_ids_continue(a_turn, a));
    CHECK(slot_ids_continue(a, none));

    // another conversation takes the slot: saved
    CHECK(slot_persist_wanted(true, false, a, no_pics, b, no_pics, Others{}));
    // not kept (running, tainted, pictures) or empty: nothing to save
    CHECK(!slot_persist_wanted(false, false, a, no_pics, b, no_pics, Others{}));
    CHECK(!slot_persist_wanted(true, false, none, no_pics, b, no_pics, Others{}));
    // the request continues this slot (its turn checkpoint: the next turn without the reply's thinking)
    CHECK(!slot_persist_wanted(true, true, a, no_pics, a_turn, no_pics, Others{}));
    // ... or continues what it holds, from elsewhere (a longer copy parked in RAM or on disk)
    CHECK(!slot_persist_wanted(true, false, a, no_pics, a_more, no_pics, Others{}));
    // a rewrite of the tail that did not come from the slot: the old tail is saved
    CHECK(slot_persist_wanted(true, false, a, no_pics, a_turn, no_pics, Others{}));
    // another slot holds it or more: saved from there
    CHECK(!slot_persist_wanted(true, false, a, no_pics, b, no_pics, Others{{&b, &no_pics}, {&a_more, &no_pics}}));
    CHECK(!slot_persist_wanted(true, false, a, no_pics, b, no_pics, Others{{&a, &no_pics}}));
    CHECK(slot_persist_wanted(true, false, a, no_pics, b, no_pics, Others{{&b, &no_pics}, {&a_turn, &no_pics}, {nullptr, nullptr}}));
    // shutdown: nothing comes next
    CHECK(slot_persist_wanted(true, false, a, no_pics, none, no_pics, Others{}));

    // pictures: the same placeholder tokens, another picture's key - saved (the old token-only rule lost it)
    const std::vector<Pic> same{ pic(2, 0xA11CE) }, other{ pic(2, 0xBEEF) };
    CHECK(!slot_persist_wanted(true, false, a, same, a_more, same, Others{}));     // same tokens, same picture: no save
    CHECK(slot_persist_wanted(true, false, a, same, a_more, other, Others{}));     // same tokens, other picture: save
    CHECK(slot_persist_wanted(true, false, a, same, a_more, no_pics, Others{}));   // a text chat replaces a picture one: save
    CHECK(slot_persist_wanted(true, false, a, same, a, other, Others{}));          // exactly the same tokens, other picture: save
    CHECK(!slot_persist_wanted(true, false, a, same, a, same, Others{}));          // exactly the same tokens and picture: no save
    CHECK(slot_persist_wanted(true, false, a, no_pics, a_more, same, Others{}));   // a picture below the held end, held text: save
    const std::vector<Pic> after{ pic(5, 0xA11CE) };   // the picture starts past the held conversation
    CHECK(!slot_persist_wanted(true, false, a, no_pics, a_more, after, Others{})); // a picture past the shared prefix: no save
    CHECK(!slot_persist_wanted(true, true, a, same, a_more, other, Others{}));     // from this slot's checkpoint: as before
    // another slot holding the same tokens but another picture does not cover it
    CHECK(slot_persist_wanted(true, false, a, same, b, no_pics, Others{{&a_more, &other}}));
    CHECK(!slot_persist_wanted(true, false, a, same, b, no_pics, Others{{&a_more, &same}}));
    CHECK(!slot_persist_wanted(true, false, a, no_pics, b, no_pics, Others{{&a_more, &no_pics}}));   // text held, other text slot: no save

    // P40, 12-23: a second chat that opened like a saved 198,851-token one was written over its file
    CHECK(slot_leaves_conversation(198851, 255));
    CHECK(slot_leaves_conversation(8000, 3000));
    // the last answers asked again, a tail rewritten: the same conversation
    CHECK(!slot_leaves_conversation(198851, 190000));
    CHECK(!slot_leaves_conversation(8000, 4000));

    // the slot changes conversations: only a busy engine makes the new one wait, a failed save never does
    CHECK(slot_take_after_save(true, false) == SlotTake::go);
    CHECK(slot_take_after_save(false, true) == SlotTake::wait);
    CHECK(slot_take_after_save(false, false) == SlotTake::go_unsaved);

    if (fails == 0) std::printf("slot_persist_test: ok\n");
    return fails == 0 ? 0 : 1;
}
