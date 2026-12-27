// runtime/conv/include/saguaro/conv/slot_grid.hpp - which restore points a conversation keeps, by distance from its
// end (QFN's SAGUARO_SLOT_GRID, engines/qfn/include/saguaro_qfn/program/slot_grid.hpp): bucket -1 is the last `every`
// tokens, bucket k >= 0 is [every * 2^k, every * 2^(k+1)) back, the last bucket everything further; each keeps its
// oldest and its newest, so a point ages outward as the conversation grows.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace saguaro::conv {

inline int slot_grid_bucket(int64_t distance, int64_t every, int buckets) {
    if (distance < every) return -1;
    int b = 0;
    for (int64_t q = distance / every; q > 1; q >>= 1) ++b;
    return std::min(b, buckets - 2);
}

// Which grid checkpoints (their lengths, any order) a conversation ending at `end` keeps: indexes, ascending.
// Lengths at or past `end`, or not positive, are never kept.  buckets < 2: none.
inline std::vector<size_t> slot_grid_keep(const std::vector<int64_t>& held, int64_t end, int64_t every, int buckets) {
    std::vector<size_t> out;
    if (every <= 0 || buckets < 2) return out;
    std::map<int, std::pair<size_t, size_t>> by;   // bucket -> (oldest, newest) index
    for (size_t i = 0; i < held.size(); ++i) {
        if (held[i] <= 0 || held[i] >= end) continue;
        const int b = slot_grid_bucket(end - held[i], every, buckets);
        auto it = by.find(b);
        if (it == by.end()) { by[b] = {i, i}; continue; }
        if (held[i] < held[it->second.first]) it->second.first = i;
        if (held[i] > held[it->second.second]) it->second.second = i;
    }
    for (const auto& [b, oe] : by) {
        out.push_back(oe.first);
        if (oe.second != oe.first && held[oe.second] != held[oe.first]) out.push_back(oe.second);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// QFN's message boundary (message_boundary.hpp): the turn start before the prompt's last one, when that turn is short
// (the client may drop or rewrite it) and the history before it is worth keeping. -1: none.
// Where a chat goes on from its last end the point stands there, not the few tokens of the reply's close further on: it is the
// state the chat's file holds already (QFN's SAGUARO_CKPT_LIVE_REUSE).
inline int64_t message_point(const std::vector<int32_t>& ids, int64_t resume, int64_t turn_at, int32_t turn_token,
                             int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= (int64_t) ids.size() || ids[(size_t) turn_at] != turn_token)
        return -1;
    for (int64_t i = turn_at - 1; i > resume && turn_at - i <= max_tail; --i)
        if (ids[(size_t) i] == turn_token) return i < min_prefix ? -1 : resume > 0 && i - resume <= 8 ? resume : i;
    return -1;
}

}  // namespace saguaro::conv
