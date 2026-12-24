// src/mm3/mm3_kv_host_growth.hpp - the arithmetic of the streamed host K/V's elastic growth
// (SAGUARO_MM3_KV_HOST_ELASTIC, mm3_model.cu - QFN's kv_host_growth.hpp rule for this engine): the host
// cache of a KV-streaming conversation reserves address space for the whole context and holds pinned RAM
// only for the steps it has grown through; these helpers answer "how many positions" without a GPU, so a
// conversation's RAM follows its use and NOT --max-context.
//
// Positions are the unit: a conversation with `backed` positions pinned writes position `need` next; a grow
// backs at least that many and doubles what it holds when it has to act at all (O(log) registrations), a
// conversation arriving with nothing backed asks for ONE step - the start --max-context must not buy - and
// a trim gives whole steps back, never the last one.
//
// A grow registers the span [backed, target) as ONE cudaHostRegister, so a trim boundary is only legal where
// a registration STARTS: cudaHostUnregister takes the base it was registered at, never a pointer inside one
// (kvh_trim_bound snaps a trim to a run start, the same interval discipline QFN's layer.cpp keeps).
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mm3 {

/// Positions pinned for `n`, rounded up to a whole growth step and capped at `max_pos` (at least one step).
inline int kvh_step_up(int n, int step, int max_pos) {
    const int s = std::max(step, 1);
    return std::min(max_pos, (std::max(n, 1) + s - 1) / s * s);
}

/// A grow asked for position `need` backs at least that many positions and doubles the backed span when it
/// has to act at all - a conversation crossing many steps pays O(log) registrations, not one per step, and
/// one that stays put pays nothing.  Always a whole number of steps and at most `max_pos`; a conversation
/// with nothing backed lands on one step whatever `need` was asked for.
inline int kvh_grow_pos(int backed, int need, int max_pos, int step) {
    if (backed <= 0) return kvh_step_up(std::max(need, step), step, max_pos);
    if (need <= backed) return backed;   // already backed: nothing to do
    return kvh_step_up(std::max(need, 2 * backed), step, max_pos);
}

/// A trim keeps the steps `need` positions ask for, never below one step, and only gives whole steps back -
/// the positions between two steps stay (no churn a step later).
inline int kvh_trim_pos(int backed, int need, int step) {
    const int s = std::max(step, 1);
    return std::min(backed, std::max(kvh_step_up(need, s, backed), std::min(s, backed)));
}

/// Where a trim may actually cut.  A conversation's pinned span is a sequence of registrations ("runs"):
/// `runs` are their starts, ascending, the first 0, the last one ending at `backed`.  cudaHostUnregister only
/// takes a run's base, so the cut is the FIRST start at or past `keep` - [cut, backed) goes back run by run,
/// each at its own base - and the run `keep` falls inside stays pinned whole.  `backed` itself when no whole
/// run can be given back.  The answer is always a registration base (or `backed`, which needs no unregister).
inline int kvh_trim_bound(int backed, int keep, const std::vector<int>& runs) {
    for (const int b : runs)
        if (b >= keep) return b;
    return backed;
}

}  // namespace mm3
