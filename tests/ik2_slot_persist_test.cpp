// tests/ik2_slot_persist_test.cpp - include/saguaro/program/slot_persist.hpp: which --parallel slot conversation
// SAGUARO_IK2_SLOT_DIR saves before its slot is overwritten (the rule QFN's slot_persist_test.cpp pins for
// --session-dir with --batch, on Inkling 2's vector<int> token lists), and how far a folder's saved conversation
// continues a request (bl16's read-back join, slot_head_join), no GPU.
#include "saguaro/program/slot_persist.hpp"

#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using maya::program::slot_head_join;
using maya::program::slot_ids_continue;
using maya::program::slot_persist_wanted;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    const std::vector<int> a{1, 2, 3, 4}, a_more{1, 2, 3, 4, 5, 6}, a_turn{1, 2, 3, 9, 9}, b{7, 8, 9}, none;
    CHECK(slot_ids_continue(a_more, a));
    CHECK(slot_ids_continue(a, a));
    CHECK(!slot_ids_continue(a, a_more));
    CHECK(!slot_ids_continue(a_turn, a));
    CHECK(slot_ids_continue(a, none));

    // another conversation takes the slot: saved
    CHECK(slot_persist_wanted(true, false, a, b, {}));
    // not kept (running, tainted, pictures) or empty: nothing to save
    CHECK(!slot_persist_wanted(false, false, a, b, {}));
    CHECK(!slot_persist_wanted(true, false, none, b, {}));
    // the request continues this slot (its turn checkpoint: the next turn without the reply's thinking)
    CHECK(!slot_persist_wanted(true, true, a, a_turn, {}));
    // ... or continues what it holds, from elsewhere (a longer copy parked in RAM or on disk)
    CHECK(!slot_persist_wanted(true, false, a, a_more, {}));
    // a rewrite of the tail that did not come from the slot: the old tail is saved
    CHECK(slot_persist_wanted(true, false, a, a_turn, {}));
    // another slot holds it or more: saved from there
    CHECK(!slot_persist_wanted(true, false, a, b, {&b, &a_more}));
    CHECK(!slot_persist_wanted(true, false, a, b, {&a}));
    CHECK(slot_persist_wanted(true, false, a, b, {&b, &a_turn, nullptr}));
    // shutdown: nothing comes next
    CHECK(slot_persist_wanted(true, false, a, none, {}));

    // the template instantiates for QFN's token type too (the port keeps both shapes working)
    const std::vector<int32_t> q{1, 2}, q_more{1, 2, 3}, qb{7, 8};
    CHECK(slot_persist_wanted(true, false, q, qb, std::vector<const std::vector<int32_t>*>{}));
    CHECK(!slot_persist_wanted(true, false, q, q_more, std::vector<const std::vector<int32_t>*>{}));
    CHECK(!slot_persist_wanted(true, false, q, qb, std::vector<const std::vector<int32_t>*>{&q_more}));

    // ---- bl16: slot_head_join - how far a folder head (hist / sig / the snapshots' places) continues a request:
    // the whole conversation when the prompt goes past it, else the latest snapshot place at or before the shared
    // start that leaves a token to run; 0 when the join does not pass min_join
    const std::vector<int> h10{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<uint64_t> z0, z10(10, 0);
    const std::vector<std::pair<int, bool>> pts{{3, false}, {6, false}, {10, true}};
    std::vector<int> ids12 = h10;
    ids12.push_back(11), ids12.push_back(12);
    std::vector<uint64_t> z12(12, 0);
    // the request goes past the whole conversation: the join is its end - unless it does not pass min_join
    CHECK(slot_head_join(h10, z10, pts, ids12, z12, 5) == 10);
    CHECK(slot_head_join(h10, z10, pts, ids12, z12, 10) == 0);
    CHECK(slot_head_join(h10, z10, pts, ids12, z12, 9) == 10);
    // the request diverges inside: the latest place at or before the shared start that leaves a token to run
    const std::vector<int> ids6{1, 2, 3, 9, 9, 9};
    CHECK(slot_head_join(h10, z10, pts, ids6, std::vector<uint64_t>(6, 0), 2) == 3);
    // a place past the shared start does not count, with or without logits
    const std::vector<int> ids4{1, 2, 3, 4, 9, 9};
    CHECK(slot_head_join(h10, z10, {{3, false}, {6, true}}, ids4, std::vector<uint64_t>(6, 0), 2) == 3);
    // the request ends exactly at the conversation: only a place carrying logits answers it (the same tokens
    // re-sent); a place without them leaves the head out and the request re-reads its tail over its slot's state
    CHECK(slot_head_join(h10, z10, {{10, true}}, h10, std::vector<uint64_t>(10, 0), 2) == 10);
    CHECK(slot_head_join(h10, z10, {{10, false}}, h10, std::vector<uint64_t>(10, 0), 2) == 0);
    // a picture row's hash mismatching cuts the shared start: the tokens alone do not continue it
    std::vector<uint64_t> z12m = z12;
    z12m[2] = 7;
    CHECK(slot_head_join(h10, z10, pts, ids12, z12m, 2) == 0);
    // an empty head continues nothing
    CHECK(slot_head_join(none, z0, {}, ids12, z12, 2) == 0);
    // a head whose sig is shorter than its hist (a text-only save): its missing rows read as 0, so a request whose
    // sig is all zeros continues it whole, and a picture row in the request still cuts the shared start
    CHECK(slot_head_join(h10, z0, pts, ids12, z12, 5) == 10);
    std::vector<uint64_t> z12p = z12;
    z12p[4] = 5;
    CHECK(slot_head_join(h10, z0, pts, ids12, z12p, 2) == 3);
    // the points path's own min_join gate: a place at or below min_join is no join
    CHECK(slot_head_join(h10, z10, pts, ids6, std::vector<uint64_t>(6, 0), 3) == 0);
    CHECK(slot_head_join(h10, z10, pts, ids6, std::vector<uint64_t>(6, 0), 2) == 3);
    // (bl16's admit: the folder head longer than every slot's own state is the one read back - its join past the
    //  slots' best (here 6) wins the comparison admit makes with it; a join AT the slots' best does not)
    const size_t bestL = 6;
    const std::vector<int> ids6b{1, 2, 3, 4, 5, 6, 9, 9};
    const size_t j_at = slot_head_join(h10, z10, pts, ids6b, std::vector<uint64_t>(8, 0), 2);
    const size_t j_past = slot_head_join(h10, z10, pts, ids12, z12, 2);
    CHECK(j_at == 6 && j_past == 10);
    CHECK(!(j_at > bestL) && (j_past > bestL));

    if (fails == 0) std::printf("ik2_slot_persist_test: ok\n");
    return fails == 0 ? 0 : 1;
}
