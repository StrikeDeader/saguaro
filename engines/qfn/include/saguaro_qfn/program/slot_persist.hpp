// include/saguaro_qfn/program/slot_persist.hpp - --session-dir with --batch: which slot conversation is saved before its
// slot is overwritten (header-only: it compares token lists and picture keys).
#pragma once

#include "saguaro_qfn/program/admit_pics.hpp"   // state_matches: a state's pictures below its end are the request's

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program {

/// `ids` starts with `head` (or is it).
inline bool slot_ids_continue(const std::vector<int32_t>& ids, const std::vector<int32_t>& head) {
    return head.size() <= ids.size() && std::equal(head.begin(), head.end(), ids.begin());
}

/// A slot's conversation `held` is saved before `next` overwrites the slot, unless it is not kept (`cached` false:
/// running, tainted, half written), the request writing the slot continues from this slot
/// (`from_this_slot`: the same conversation, perhaps from its turn checkpoint), `next` continues it, or one of
/// `others` (the other slots that will be saved in their turn) holds it or more.
///
/// Continuing is tokens AND pictures: the placeholder tokens of two different pictures of the same size are the
/// same, so `next` (or an `other`) counts as continuing `held` only when the pictures below `held`'s end are the
/// same keys at the same places (`admit_pics::state_matches`).  A picture above `held`'s end is not below it, so a
/// request that adds one past a shared text prefix still continues it.  Text-only chats hold no keys on either
/// side, and behave exactly as before.
template <class K>
inline bool slot_persist_wanted(bool cached, bool from_this_slot, const std::vector<int32_t>& held,
                                const std::vector<K>& held_imgs, const std::vector<int32_t>& next,
                                const std::vector<K>& next_imgs,
                                const std::vector<std::pair<const std::vector<int32_t>*, const std::vector<K>*>>& others) {
    if (!cached || held.empty() || from_this_slot) return false;
    if (slot_ids_continue(next, held) && admit_pics::state_matches(held_imgs, next_imgs, (int64_t) held.size()))
        return false;
    for (const auto& o : others)
        if (o.first != nullptr && o.second != nullptr && slot_ids_continue(*o.first, held) &&
            admit_pics::state_matches(held_imgs, *o.second, (int64_t) held.size()))
            return false;
    return true;
}

/// A request that starts from a checkpoint `at` tokens into the slot's conversation of `held` and drops more than half of
/// it: another conversation that opens the same way (a shared system prompt or first message), not an edit of this one.
/// The held one is saved as when any other conversation takes the slot, and its file is not written over.
inline bool slot_leaves_conversation(int64_t held, int64_t at) { return at < held - at; }

/// Another conversation takes the slot; the save of the one it holds came back `saved` or not, `busy`: it was not tried,
/// the engine had the slot's state in use.  Busy passes: the new request waits and asks again.  A save that failed (the
/// folder is full or refuses writes, no room for a copy) may fail for hours: a save is a cache, so the new conversation
/// runs and the old one is read again when it comes back.
enum class SlotTake { go, go_unsaved, wait };
inline SlotTake slot_take_after_save(bool saved, bool busy) {
    return saved ? SlotTake::go : busy ? SlotTake::wait : SlotTake::go_unsaved;
}

} // namespace strata::program
