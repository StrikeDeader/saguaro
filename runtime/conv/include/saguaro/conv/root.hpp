// runtime/conv/include/saguaro/conv/root.hpp - where a prompt's shared opening ends (QFN's root_scan and
// leading_run_end, engines/qfn/include/saguaro_qfn/program/root_boundary.hpp): the system prompt and tools every new
// chat of a client sends again. The restore point saved there is conv::Store's root.
#pragma once

#include <cstdint>
#include <span>

namespace saguaro::conv {

// The position of the first turn past the leading run of same-role turns, or -1: none, or below `min_root`
// (cheaper read again than kept). `turn`: the turn-start token. A prompt may open with one token before its first
// turn (a BOS); one that opens with more (Mistral's [SYSTEM_PROMPT] .. before the first [INST]) has its shared
// opening before the first turn.
inline int64_t root_scan(std::span<const int32_t> ids, int32_t turn, int64_t min_root) {
    if (turn < 0 || min_root <= 0) return -1;
    const int64_t n = (int64_t) ids.size();
    int64_t at = 0;
    while (at < n && ids[(size_t) at] != turn) ++at;
    if (at + 1 >= n) return -1;
    if (at <= 1) {
        const int32_t role = ids[(size_t) at + 1];
        for (++at; at + 1 < n; ++at)
            if (ids[(size_t) at] == turn && ids[(size_t) at + 1] != role) break;
        if (at + 1 >= n) return -1;
    }
    return at >= min_root ? at : -1;
}

}  // namespace saguaro::conv
