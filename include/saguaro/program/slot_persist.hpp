// include/saguaro/program/slot_persist.hpp - which slot's conversation is saved before its slot is overwritten, and
// how far a folder's saved conversation continues a request (bl16's --parallel read-back).
// QFN's rule for --session-dir with --batch (engines/qfn/include/saguaro_qfn/program/slot_persist.hpp), ported here
// with the token lists templated - Inkling 2's histories are vector<int>, QFN's are int32_t - for saguaro-ik2's
// --parallel (bl15): a slot's conversation goes to SAGUARO_IK2_SLOT_DIR before the request that overwrites the
// slot takes it, and when the engine ends.  Header-only: it compares token lists.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace maya::program {

/// `ids` starts with `head` (or is it).
template <typename T>
inline bool slot_ids_continue(const std::vector<T>& ids, const std::vector<T>& head) {
    return head.size() <= ids.size() && std::equal(head.begin(), head.end(), ids.begin());
}

/// A slot's conversation `held` is saved before `next` overwrites the slot, unless it is not kept (`cached` false:
/// running, tainted, pictures, half written), the request writing the slot continues from this slot
/// (`from_this_slot`: the same conversation, perhaps from its turn checkpoint), `next` continues it, or one of
/// `others` (the other slots that will be saved in their turn) holds it or more.
template <typename T>
inline bool slot_persist_wanted(bool cached, bool from_this_slot, const std::vector<T>& held,
                                const std::vector<T>& next,
                                const std::vector<const std::vector<T>*>& others) {
    if (!cached || held.empty() || from_this_slot) return false;
    if (slot_ids_continue(next, held)) return false;
    for (const std::vector<T>* o : others)
        if (o != nullptr && slot_ids_continue(*o, held)) return false;
    return true;
}

/// How far a folder's saved conversation - a head: its hist / sig and its snapshots' places, read as a head only -
/// continues a request (bl16's --parallel read-back join): the whole conversation when the request's prompt goes
/// past it, else the latest snapshot place at or before the shared start that leaves a token to run (a place
/// carrying logits counts past the prompt's end) - the solo reach's for a conversation that is not the one in the
/// cache.  0 when the join does not pass `min_join` (the caller's SAGUARO_IK2_SLOT_MIN over 2: a shorter one is
/// not worth reading back) - the request then continues whatever its slot holds.
template <typename T>
inline size_t slot_head_join(const std::vector<T>& hist, const std::vector<uint64_t>& sig,
                             const std::vector<std::pair<int, bool>>& points, const std::vector<T>& ids,
                             const std::vector<uint64_t>& sig_req, size_t min_join) {
    size_t n = 0;
    while (n < hist.size() && n < ids.size() && hist[n] == ids[n] &&
           (n < sig.size() ? sig[n] : 0) == sig_req[n])
        ++n;
    if (n == hist.size() && n < ids.size()) return n > min_join ? n : 0;
    size_t join = 0;
    for (const auto& pt : points)
        if (pt.first >= 0 && pt.first <= (int) n && (pt.first < (int) ids.size() || pt.second))
            join = std::max(join, (size_t) pt.first);
    return join > min_join ? join : 0;
}

} // namespace maya::program
