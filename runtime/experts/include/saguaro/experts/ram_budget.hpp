// runtime/experts/include/saguaro/experts/ram_budget.hpp - how much RAM the expert tier may take: moved verbatim out of
// engines/qfn/include/saguaro_qfn/core/expert_source.hpp (its comments name that engine's flags).
#pragma once

#include <algorithm>
#include <cstdint>

namespace saguaro::experts {

/// PLAN-qfn-ram-tier-overcommit: the room the expert RAM tier has when NO --resident-budget-gib is given -
/// the rule QFN already uses for the PLE room (ple_auto.hpp's decide: the room left is MemAvailable less the
/// expert tier, the committed K/V and the plan's 4 GiB), turned around: the tier's room is the free RAM less
/// the committed K/V and the headroom.  `physical` / `commit`: the reading - MemAvailable under the cgroup
/// limits, the Windows commit capacity beside it (the min of the two, as the clamp takes).  Saturating: 0
/// when nothing is left, never over the reading - a tier sized by this never exceeds MemAvailable, whatever
/// the machine's other consumers take (the 1.3.6-rc1 gate's Paul box: the 19.92 GiB arena over 20.71 GiB
/// available, anon RSS 22.4 GB, the kernel OOM-killed the engine).
inline uint64_t tier_room(uint64_t physical, uint64_t commit, uint64_t kv, uint64_t headroom) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t need = kv > ~uint64_t{0} - headroom ? ~uint64_t{0} : kv + headroom;
    return available > need ? available - need : 0;
}

/// Bound a resident budget by RAM and commit capacity after headroom; leave 256 MiB more when clamping.
/// Pass UINT64_MAX for commit when the platform does not report it.  `kv`: the K/V the host copies commit
/// (resident::committed_kv_bytes) - 0 keeps the headroom-only room a NAMED budget is clamped by; PLAN-
/// qfn-ram-tier-overcommit gives the what-fits sizing the committed figure, so the auto tier yields its room
/// to the K/V (the PLE room rule, turned around).  Inline in the header so every caller shares the ONE
/// definition: the expert tier's budget clamp and its what-fits sizing (FileExpertSource::
/// pin_cache_complement, kResidentWhatFits), and PLAN-ple-auto-oom's --ple-io auto decision, which counts
/// exactly the bytes an auto-sized tier will take - the same function, so the plan's tier figure and the
/// tier's own cannot drift apart.
inline uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t kv,
                                      uint64_t headroom) {
    const uint64_t room = tier_room(physical, commit, kv, headroom);
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

}  // namespace saguaro::experts
