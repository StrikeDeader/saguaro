// src/ds4/ds4_elastic_group.hpp - the elastic take's tensor-parallel group arithmetic (bl20): a group's members give
// the pool the same granule count of their tails at once, so the members' tails must lay out identically - every group
// layer's part of a slot the same bytes on each member - and the count the group acts on is the least any member can
// give.  Pure host arithmetic shared by ds4_model.cu and tests/ds4_elastic_group_test.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace maya::ds4 {

// Whether a tensor-parallel group's tails lay out identically: every member's sequence of aligned per-layer unit bytes
// (align256(unit(member)), the group's layers in layer order) equals member 0's.  The same sequences give the same
// tail step, the same caps and - the reason this is checked - the same slots under the same granule indices on every
// member, so one granule index given on each member covers the same experts everywhere.  An even split (the default)
// qualifies; DS4_TP_GGUF_UNEVEN's differing parts do not.  No members: false (there is no group).  One member or no
// layers: true (nothing to compare).
inline bool tp_group_even_split(const std::vector<std::vector<std::size_t>>& members) {
    if (members.empty()) return false;
    for (std::size_t m = 1; m < members.size(); ++m)
        if (members[m].size() != members[0].size() ||
            !std::equal(members[m].begin(), members[m].end(), members[0].begin()))
            return false;
    return true;
}

// The granule count a group gives (or gives back) at once - every member the same: the least any member can, capped at
// what was asked.  want 0 or a member with none: 0.
inline std::size_t group_granule_count(std::size_t want, const std::vector<std::size_t>& per_member) {
    std::size_t n = want;
    for (std::size_t v : per_member) n = std::min(n, v);
    return n;
}

}  // namespace maya::ds4