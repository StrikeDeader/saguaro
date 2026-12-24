// tests/ds4_elastic_group_test.cpp - CPU-only checks for the elastic take's tensor-parallel group arithmetic (bl20,
// src/ds4/ds4_elastic_group.hpp): the even-split check (a group's members' tails lay out identically, so one granule
// index covers the same slots on each) and the group granule count (the least any member can give, capped at what was
// asked).  No GPU, no engine.
// Build: g++ -std=c++17 -O2 tests/ds4_elastic_group_test.cpp
#include "../src/ds4/ds4_elastic_group.hpp"

#include <cstdio>
#include <vector>

using maya::ds4::group_granule_count;
using maya::ds4::tp_group_even_split;

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            return 1; \
        } \
    } while (0)

int main() {
    // an even split: two members, three group layers, the same aligned part of every slot on each
    const std::vector<std::vector<std::size_t>> even = {
        {4096, 8192, 2048},
        {4096, 8192, 2048},
    };
    CHECK(tp_group_even_split(even));

    // DS4_TP_GGUF_UNEVEN: one member's part of a layer differs - the tails lay out differently, the granule indices
    // would cover different slots, the group must not take
    std::vector<std::vector<std::size_t>> uneven = even;
    uneven[1][1] = 8448;
    CHECK(!tp_group_even_split(uneven));
    uneven = even;
    uneven[0] = {4096, 8192};   // a member missing a layer's part (a different length)
    CHECK(!tp_group_even_split(uneven));
    uneven = even;
    uneven[1] = {2048, 8192, 4096};   // the same parts in another layer order
    CHECK(!tp_group_even_split(uneven));

    // three members: the last one off
    std::vector<std::vector<std::size_t>> three = even;
    three.push_back({4096, 8192, 2048});
    CHECK(tp_group_even_split(three));
    three[2][0] = 4352;
    CHECK(!tp_group_even_split(three));

    // no members: no group; one member, or no layers: nothing to compare
    CHECK(!tp_group_even_split({}));
    CHECK(tp_group_even_split({{4096, 8192}}));
    CHECK(tp_group_even_split({{}, {}}));

    // the group count: the least any member can give, capped at what was asked
    CHECK(group_granule_count(5, {10, 8}) == 5);
    CHECK(group_granule_count(10, {3, 8}) == 3);
    CHECK(group_granule_count(10, {8, 3, 6}) == 3);
    CHECK(group_granule_count(0, {8, 8}) == 0);
    CHECK(group_granule_count(6, {0, 8}) == 0);   // a member with nothing to give
    CHECK(group_granule_count(7, {}) == 7);       // no members' books: the ask stands
    CHECK(group_granule_count(64, {4096, 4096}) == 64);   // the usual step: both members hold far more

    // the two together, as the take drives them: an even group's members each hold 100 given-depth granules, the ask
    // is a 64-granule step - the group gives 64 on each; one member down to 40 caps the group at 40
    std::vector<std::vector<std::size_t>> avail = {{100, 100}, {100, 100}};
    CHECK(tp_group_even_split(avail));
    CHECK(group_granule_count(64, {100, 100}) == 64);
    CHECK(group_granule_count(64, {40, 100}) == 40);

    std::puts("ds4_elastic_group_test: ok");
    return 0;
}