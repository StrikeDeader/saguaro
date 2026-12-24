// src/ling/ling_conv_pick.hpp - the multi serve loop's conversation pick (--parallel, L9): which idle conversation
// a waiting request binds, and whether that conversation's held state CONTINUES the prompt (keep it) or stands
// set aside for it (clear it).  Pure C++20 (zero CUDA dependency), like ling_serve_wire.hpp and ling_restore.hpp,
// so tests/ling_unit_test.cpp pins the rule the loop runs.
//
// The rule (PLAN-l9.md step 5): the idle conversation whose state the prompt reuses the most (its tokens a STRICT
// prefix of the prompt and its pictures agreeing over that part - the one prefix rule of ling_restore.hpp), else
// an empty one, else the least recently used.  The choice names WHY it picked: a pass-1 slot is a reuse (the
// request reads on from the state that slot holds - clearing it there would throw away the whole point of the
// per-conversation spans), while an empty or LRU slot's held turns stop being the live state the next prompt
// continues from (its restore points, where they exist, keep answering its chat).
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "ling_restore.hpp"

namespace ling::pick {

// One conversation as the pick sees it.  Both pointers stand for the slot's live token / picture vectors (never
// null): the pick reads them, it never copies or owns them.
struct Slot {
    bool busy = false;                                    // (a live request holds the conversation)
    const std::vector<int>* tokens = nullptr;             // (what its state holds: the prompt read, + what it wrote)
    const std::vector<std::pair<int64_t, uint64_t>>* pics = nullptr;
    unsigned long long used = 0;                          // (the least-recently-used clock)
};

struct Choice {
    int slot = -1;      // -1: every conversation holds a live request (the caller queues the line a turn)
    bool reuse = false; // the picked slot's own state continues the prompt: keep it; else the caller sets it aside
};

inline Choice pick_conv(const std::vector<Slot>& slots, const std::vector<int>& ids,
                        const std::vector<std::pair<int64_t, uint64_t>>& pics) {
    Choice c;
    size_t best = 0;
    for (size_t s = 0; s < slots.size(); ++s) {
        const Slot& cv = slots[s];
        if (cv.busy || cv.tokens->empty() || cv.tokens->size() >= ids.size()) continue;
        if (!std::equal(cv.tokens->begin(), cv.tokens->end(), ids.begin())) continue;
        if (!ling::sys::pics_match_prefix(*cv.pics, pics, cv.tokens->size())) continue;
        if (cv.tokens->size() > best) { best = cv.tokens->size(); c.slot = (int) s; }   // (deepest; ties: the first)
    }
    if (c.slot >= 0) { c.reuse = true; return c; }
    for (size_t s = 0; s < slots.size(); ++s)
        if (!slots[s].busy && slots[s].tokens->empty()) { c.slot = (int) s; return c; }
    for (size_t s = 0; s < slots.size(); ++s)
        if (!slots[s].busy && (c.slot < 0 || slots[s].used < slots[(size_t) c.slot].used)) c.slot = (int) s;
    return c;
}

}  // namespace ling::pick
