// models/qfn/qfn_kv_room.cpp - see qfn_kv_room.hpp.
#include "qfn_kv_room.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/reader_fence.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace saguaro::model::qfn {

// ---- THE ELASTIC K/V (--kv-grow; vmm.hpp).  Allocated for the whole --max-context up front, the K/V of a 262K
// context (3.35 GiB with the drafter's at int8) takes VRAM the expert cache could hold more experts in.  Now the K/V pools hold physical memory only for the cells
// the requests reach.  When a request needs more, slots just below the prompt path's loan give up their experts
// (the CPU computes those from RAM, like any miss) and their whole chunks are mapped into the K/V; a later short
// request hands them back and the slots are refilled with the profile's hottest experts.  Neither side's
// addresses move, so every captured graph stays valid.  The context is never smaller: --max-context cells always
// fit, the cache simply holds fewer experts while a long one is live.
KvRoom::KvRoom(LoadState& ls)
    : o(*ls.options), g(*ls.g), srcp(ls.srcp), xcache(*ls.xcache), host_res(ls.host_res), d_res(ls.d_res), drive(*ls.drive),
      profile(ls.profile) {}

cudaError_t KvRoom::res_put(int32_t* dst) {
    const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
}

void KvRoom::start(int64_t top) {
    kvg.on = strata::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && d_res != nullptr &&
             !host_res.empty() && srcp != nullptr && top > kvg.floor;
    if (!kvg.on) return;
    kvg.top = kvg.lo = top;
    kvg.cells = strata::core::qsa_kv_elastic_cells();
    if (const char* v = std::getenv("SAGUARO_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) kvg.step = std::atoll(v);
    // tests: the cache keeps this many slots (its size: the K/V grows into new VRAM only)
    if (const char* v = std::getenv("SAGUARO_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0) kvg.floor = std::atoll(v);
    std::fprintf(stderr, "saguaro generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                         "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                 (long long) kvg.cells, (long long) o.max_context,
                 (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                 (double) strata::core::qsa_kv_elastic_full_bytes() / 1073741824.0, (long long) xcache.slots(),
                 (long long) top);
}

// Room for `cells` cells (rounded up to a step).  `quiesce` must leave nothing running on the device and land
// the adaptive tier's swaps (a swap in flight could still be writing a slot given up here).
bool KvRoom::ensure(int64_t cells, const std::function<void()>& quiesce) {
    if (!kvg.on || cells <= kvg.cells) return true;
    const int64_t target = std::min<int64_t>(o.max_context, (cells + kvg.step - 1) / kvg.step * kvg.step);
    const int64_t need = strata::core::qsa_kv_elastic_need(target);
    if (need == 0) { kvg.cells = strata::core::qsa_kv_elastic_cells(); return true; }
    quiesce();
    strata::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = strata::core::vmm_granularity();
    // SAGUARO_DEBUG_SLOT_GUARD: the snapshot the loop's gives check against (the live loan, gv's region).
    std::vector<strata::core::GiveLoan> s_loans;
    std::vector<strata::core::GiveRegion> s_regions;
    if (strata::core::slot_give_guard_on()) {
        if (guard_loans) s_loans = guard_loans(&xcache);
        if (guard_regions) s_regions = guard_regions(&xcache);
    }
    std::vector<int32_t> owner;   // slot -> residency index
    // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache: they
    // hold experts of middling heat.  So an expert there that is hotter than the coldest one in the loan region
    // moves into that one's slot (a device copy), and the coldest is given up instead - the cache then holds what
    // a smaller cache would.  Heat: the adaptive tier's routing counts, then the profile's rank.
    std::vector<int32_t> rank;
    std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
    auto heat = [&](int32_t i) -> float {
        const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i];
        return u * 1048576.0f - (float) rank[(size_t) i];
    };
    const auto& lay = strata::kernels::cpu::expert_layout();
    int64_t gave = 0, moved = 0;
    auto freeable = [&]() -> int64_t {   // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
        const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        int64_t k = 0;
        for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
        return k;
    };
    // P124e r11: a move never lands in an active prompt loan (the read's buffers live in [first_now, slots))
    int64_t lend_lo = xcache.slots();
    if (guard_loans)
        for (const auto& l : guard_loans(&xcache)) if (l.first >= 0) lend_lo = std::min<int64_t>(lend_lo, l.first);
    while ((int64_t) kvg.spare.size() + freeable() < need && kvg.lo > kvg.floor) {
        if (owner.empty()) {
            owner.assign((size_t) xcache.slots(), -1);
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
            rank.assign(host_res.size(), (int32_t) profile.size());
            for (size_t r = 0; r < profile.size(); ++r)
                rank[(size_t) profile[r].first * (size_t) g.n_expert + (size_t) profile[r].second] = (int32_t) r;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= kvg.top && host_res[i] < lend_lo) cold.emplace_back(heat((int32_t) i), (int32_t) i);
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --kvg.lo;
        ++gave;
        if (strata::core::slot_give_guard_on())   // the slot itself must be the cache's to give
            strata::core::slot_give_guard(&xcache, {"kvg CUDA0", "gives a slot up for the K/V", kvg.lo,
                                                    kvg.lo + 1,
                                                    (int64_t) (xcache.slot_offset(kvg.lo) / G),
                                                    (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G)},
                                           s_loans, s_regions);
        if (const int32_t oi = owner[(size_t) kvg.lo]; oi >= 0) {
            const int64_t layer = oi / g.n_expert;
            int32_t vi = -1;
            if (!cold.empty() && cold.back().first < heat(oi)) {
                vi = cold.back().second;
                const int32_t vs = host_res[(size_t) vi];
                if (strata::core::slot_give_guard_on())   // the hot expert's target is a cache slot, never a loan's
                    strata::core::slot_give_guard(&xcache, {"kvg CUDA0", "moves a hotter expert into a slot",
                                                            vs, vs + 1, -1, -1}, s_loans, s_regions);
                if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) < lay.blob_bytes(layer) ||
                    cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) kvg.lo),
                               (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                    vi = -1;
                else {
                    cold.pop_back();
                    host_res[(size_t) oi] = vs;
                    host_res[(size_t) vi] = strata::core::kNotResident;
                    ++moved;
                }
            }
            if (vi < 0) host_res[(size_t) oi] = strata::core::kNotResident;
            ++kvg.evicted;
        }
    }
    // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and a
    // chunk unmapped under a copy faults it (the error then sticks to whatever runs next)
    if (gave > 0 && strata::core::device_sync() != cudaSuccess) {
        std::fprintf(stderr, "saguaro: moving experts for the K/V failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    {
        const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        if (strata::core::slot_give_guard_on())   // the whole region goes to the K/V: no other owner
            strata::core::slot_give_guard(&xcache, {"kvg CUDA0", "unmaps the given slots' chunks for the K/V",
                                                    kvg.lo, kvg.top, c0, c1}, s_loans, s_regions);
        for (int64_t c = c0; c < c1; ++c)
            if (r.mapped(c))
                if (const strata::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
    }
    if (gave > 0 &&
        cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "saguaro: the residency table upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    int64_t fresh = 0;
    const bool ok = strata::core::qsa_kv_elastic_grow(target, [&]() -> strata::core::VmmChunk {
        if (kvg.spare.empty()) { ++fresh; return 0; }   // the cache is at its floor: new memory
        const strata::core::VmmChunk h = kvg.spare.back();
        kvg.spare.pop_back();
        return h;
    });
    kvg.fresh += fresh;
    kvg.cells = strata::core::qsa_kv_elastic_cells();
    ++kvg.grows;
    std::fprintf(stderr, "saguaro: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                         "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                 (long long) kvg.cells, (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                 (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                 (long long) xcache.slots(),
                 fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
    if (!ok)
        std::fprintf(stderr, "saguaro: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                     cudaGetErrorString(cudaGetLastError()));
    return ok;
}

// A request that needs far fewer cells than the K/V holds gives the rest back: the slots refill with the
// profile's hottest experts the GPU does not hold.  Run on a quiet device (as kvg_ensure's `quiesce`).
bool KvRoom::trim(int64_t cells, int64_t hold) {   // `hold`: the cells a parked conversation could need
    if (!kvg.on) return true;
    // #1128: a parked conversation comes back through kvg_ensure's grow, so a K/V that fell to a short request's
    // size is grown again (its experts shuffled again) after every short request in between: the K/V keeps the
    // longest parked conversation's cells while it is parked
    const int64_t want = std::max<int64_t>(cells, hold);
    const int64_t target = std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step);
    if (kvg.cells < target + 2 * kvg.step || kvg.lo >= kvg.top) return true;
    strata::core::qsa_kv_elastic_shrink(target, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
    kvg.cells = strata::core::qsa_kv_elastic_cells();
    strata::core::VmmRange& r = *xcache.vmm_range();
    const uint64_t G = strata::core::vmm_granularity();
    const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
    std::vector<strata::core::GiveLoan> s_loans;   // (SAGUARO_DEBUG_SLOT_GUARD)
    std::vector<strata::core::GiveRegion> s_regions;
    if (strata::core::slot_give_guard_on()) {
        if (guard_loans) s_loans = guard_loans(&xcache);
        if (guard_regions) s_regions = guard_regions(&xcache);
    }
    {   // one run from the lowest unmapped chunk, as long as the chunks handed back last (one access call)
        const int64_t c0 = (int64_t) (xcache.slot_offset(kvg.lo) / G);
        int64_t cend = c0, need = (int64_t) kvg.spare.size();
        while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
        if (strata::core::slot_give_guard_on())   // mapping back into slots another give-way holds is the crossing
            strata::core::slot_give_guard(&xcache, {"kvg CUDA0", "takes chunks back from the K/V", kvg.lo,
                                                    kvg.top, c0, cend}, s_loans, s_regions);
        if (!r.map_range(c0, cend, [&]() -> strata::core::VmmChunk {
                if (kvg.spare.empty()) return 0;
                const strata::core::VmmChunk h = kvg.spare.back();
                kvg.spare.pop_back();
                return h;
            }))
            std::fprintf(stderr, "saguaro: the expert cache could not take its VRAM back from the K/V\n");
    }
    std::vector<strata::core::reader_fence::AsyncHold> refill_holds;   // one per async refill
    const int64_t lo0 = kvg.lo;
    while (kvg.lo < kvg.top) {   // a slot whose chunks are all mapped again holds an expert again
        const int64_t a = (int64_t) (xcache.slot_offset(kvg.lo) / G);
        const int64_t b = (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
        if (!all) break;
        ++kvg.lo;
    }
    // the refills on one stream and one sync (a blocking copy each was a driver round trip per expert)
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<std::pair<size_t, int32_t>> filled;   // (residency index, slot), resident once the copies landed
    size_t pi = 0;
    for (int64_t s = lo0; s < kvg.lo; ++s) {
        const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
        for (; pi < profile.size(); ++pi) {
            const int32_t l = profile[pi].first, e = profile[pi].second;
            const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
            if (host_res[i] >= 0 || lay.blob_bytes(l) > room) continue;
            // PLAN-relief-reader-fence-142: mark BEFORE the latch - the latch..issue window is the
            // fault's shape, and the handler's device sync only covers work queued at its instant.
            // The holds drop only after the device sync below, once every copy has landed
            refill_holds.push_back(srcp->mark_reads_async());
            const uint8_t* b = srcp->blob_stable(l, e);
            if (b == nullptr) continue;
            cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice,
                            nullptr);
            filled.emplace_back(i, (int32_t) s);
            ++pi;
            break;
        }
    }
    if (strata::core::device_sync() != cudaSuccess) {
        std::fprintf(stderr, "saguaro: refilling the expert cache failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        (void) strata::core::device_sync();   // best-effort drain before the holds below drop
        return false;   // refill_holds drop here, after the drain attempt
    }
    refill_holds.clear();   // every refill copy has landed: the holds release now
    for (const auto& [i, s] : filled) host_res[i] = s;
    kvg.refilled += (int64_t) filled.size();
    // res_put waits for its copy: the next reader can be a verify window (a non-blocking stream) right away
    if (res_put(d_res) != cudaSuccess) return false;
    if (strata::core::slot_give_guard_on())   // (the freed handles carry no slot: the region is the named range)
        strata::core::slot_give_guard(&xcache, {"kvg CUDA0", "frees the K/V's leftover chunks to the driver",
                                                kvg.lo, kvg.top, -1, -1}, s_loans, s_regions);
    for (const strata::core::VmmChunk h : kvg.spare) strata::core::vmm_chunk_free(h);   // new ones, if any
    kvg.spare.clear();
    ++kvg.trims;
    std::fprintf(stderr, "saguaro: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                         "the profile\n", (long long) kvg.cells, (long long) (kvg.lo - lo0));
    return true;
}

}  // namespace saguaro::model::qfn
