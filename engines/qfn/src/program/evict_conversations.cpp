// engines/qfn/src/program/evict_conversations.cpp - the conversations' evictables' bookkeeping
// (p3-evict-conversations, PLAN-migration P3 item 3).  The header carries the pure policy; this is
// the stateful half: the saved copies' pick and the return-after-give counter (MEM-7, D-027).
#include "evict_conversations.hpp"

#include <algorithm>
#include <iterator>

namespace strata::program {

size_t SavedRamCopies::releasable(const std::vector<RamCopyRec>& es) {
    size_t n = 0;
    for (const RamCopyRec& e : es)
        if (clean(e)) n += (size_t) e.bytes;
    return n;
}

long SavedRamCopies::pick(const std::vector<RamCopyRec>& es) {
    // The coldest clean copy: the largest idle stretch among the clean ones (the cache's list is
    // least recently active first, so in practice the first clean entry - the scan does not trust
    // the order, the stamp decides).  Ties: the earlier entry (the cache's order breaks them).
    long best = -1;
    double best_idle = -1.0;
    for (const RamCopyRec& e : es) {
        if (!clean(e)) continue;
        if (best < 0 || e.idle_s > best_idle) {
            best = (long) e.serial;
            best_idle = e.idle_s;
        }
    }
    return best;
}

ReturnAfterGive::ReturnAfterGive(double recent_s, std::string family)
    : recent_s_(recent_s), family_(std::move(family)) {
    info_key_ = "return_after_give_" + family_;
}

void ReturnAfterGive::prune(double now_s) {
    for (auto it = pending_.begin(); it != pending_.end();)
        it = now_s - it->second.at > window_s() ? pending_.erase(it) : std::next(it);
}

void ReturnAfterGive::note_give(uint64_t key, double now_s) {
    if (key == 0) return;   // no tokens: nothing to key (conv_key's 0)
    prune(now_s);
    pending_[key] = Pending{now_s};
}

bool ReturnAfterGive::note_return(uint64_t key, uint64_t reloaded, double now_s) {
    if (key == 0) return false;
    const auto it = pending_.find(key);
    if (it == pending_.end()) return false;
    if (now_s - it->second.at > window_s()) {   // the window passed: the give is no longer measured
        pending_.erase(it);
        return false;
    }
    if (reloaded == 0) return false;   // came back without re-reading its bytes: not the return counted
    pending_.erase(it);
    ++count_;
    prune(now_s);
    return true;
}

}  // namespace strata::program