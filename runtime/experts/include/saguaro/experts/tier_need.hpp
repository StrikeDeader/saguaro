// runtime/experts/include/saguaro/experts/tier_need.hpp - what the experts' tiers take, for the host's memory plan, before
// anything is allocated.
#pragma once

#include "saguaro/experts/file_tier.hpp"
#include "saguaro/experts/ram_budget.hpp"
#include "saguaro/experts/ram_store.hpp"
#include "saguaro/experts/upload_ring.hpp"

#include <algorithm>
#include <cstdint>

namespace saguaro::experts {

struct TierNeed {
    uint64_t host_must = 0;      ///< the drive's cache and the stream ring's buffers: DevicePlace::host_bytes
    uint64_t host_experts = 0;   ///< the RAM store at most; it gives way (RamEvictable), so it is no part of the must
    uint64_t card_ring = 0;      ///< the upload ring on each card: DevicePlace::work_bytes
};

/// `stream_buffers`: the StreamRing's host buffers, each of the largest expert's size.
inline TierNeed tier_need(const ExpertLayout& x, const FileOptions& f, const RamOptions& r, const UploadOptions& u,
                          int stream_buffers) {
    TierNeed n;
    n.host_must = (file_slots(x, f.cache_bytes) + (uint64_t) std::max(stream_buffers, 0)) * file_slot_bytes(x);
    uint64_t all = 0;
    for (int64_t l = 0; l < x.n_layers(); ++l) all += (x.blob_bytes(l) + kPage - 1) / kPage * kPage * (uint64_t) x.n_expert;
    n.host_experts = std::min(r.budget, all);
    n.card_ring = (uint64_t) std::max(u.slots, 0) * u.slot_bytes;
    return n;
}

/// RamOptions::budget on this machine: what was asked for, or what is left of `available` after the conversations' host
/// memory (`kv`), the tiers' own must and `headroom` - QFN's rule (ram_budget.hpp): the conversations come first.
inline uint64_t expert_ram_budget(uint64_t asked, uint64_t available, uint64_t kv, uint64_t headroom, const TierNeed& n) {
    return clamp_resident_budget(asked, available, ~uint64_t{0}, kv, headroom + n.host_must);
}

}  // namespace saguaro::experts
