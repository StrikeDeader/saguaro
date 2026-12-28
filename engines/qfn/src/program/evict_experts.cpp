// engines/qfn/src/program/evict_experts.cpp - p3-evict-experts: the expert VRAM cache (rank 7) and the
// expert RAM tier (rank 5) as Evictables.  The give / take-back mechanism here is generate.cpp's give_body
// and take_back, moved out of main() and behind the saguaro::mem::Evictable interface; the engine's pieces
// (slot budget, prefetch, residency upload, device sync, log, the crossing guard's data) arrive as the
// VramPlumbing / RamPlumbing hooks, so this translation unit compiles and runs off-card (the CPU tests
// build it on gpu::fake beside expert_cache.cpp + vmm.cpp alone).  The MEM-7 give ORDER is not here (the
// broker's); the MEM-8 floor is the staging ring the caller passes, never a compiled 128.
#include "evict_experts.hpp"

#include <cuda_runtime.h>   // the cudaMemcpy of a move's device-to-device copy (the fake's compat shim off-card)

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

namespace strata::program {

using saguaro::mem::Evictable;
using saguaro::mem::Owner;
using saguaro::mem::GiveRank;
using saguaro::mem::Where;
using saguaro::mem::QuietPoint;
namespace core = strata::core;
using saguaro::mem::kNoDevice;

GiveRank give_rank_of(const char* step_id) {
    if (step_id == nullptr) return 0;
    for (size_t i = 0; i < saguaro::mem::kGiveWaySteps; ++i) {
        const saguaro::config::GiveWayStep& s = saguaro::config::kGiveWayOrder[i];
        if (std::strcmp(s.id, step_id) == 0) return static_cast<GiveRank>(s.rank);
    }
    return 0;
}

namespace {

void emit(const VramPlumbing& p, std::string line) {
    if (p.log) {
        p.log(line);
        return;
    }
    std::fputs(line.c_str(), stderr);
}

void emit(const RamPlumbing& p, std::string line) {
    if (p.log) {
        p.log(line);
        return;
    }
    std::fputs(line.c_str(), stderr);
}

}  // namespace

// --------------------------------------------------------------------------- ExpertVramEvictable

ExpertVramEvictable::ExpertVramEvictable(core::ExpertCache& cache, int dev, int64_t staging_slots,
                                         int64_t n_expert, int64_t layer_lo, int64_t layer_hi,
                                         std::vector<int32_t>* residency, const std::vector<float>* heat,
                                         const std::vector<std::pair<int32_t, int32_t>>* profile,
                                         VramPlumbing plumbing, int64_t* lo, int64_t* top, std::string name)
    : cache_(cache), dev_(dev), staging_(staging_slots < 0 ? 0 : staging_slots), n_expert_(n_expert),
      layer_lo_(layer_lo), layer_hi_(layer_hi), residency_(residency), heat_(heat), profile_(profile),
      plumbing_(std::move(plumbing)), lo_(lo), top_(top), name_(std::move(name)) {}

Owner ExpertVramEvictable::owner() const { return Owner::experts; }

GiveRank ExpertVramEvictable::rank() const { return give_rank_of("expert_vram_cache"); }

double ExpertVramEvictable::cost_per_byte() const { return 1.0; }   // breaks ties inside a rank only (MEM-7)

size_t ExpertVramEvictable::releasable(Where where, int dev) const {
    if (where != Where::device && where != Where::unified) return 0;
    if (dev != dev_ && dev != kNoDevice) return 0;
    // The kept experts above the staging ring: slots [staging, lo).  Never reaches into the ring (MEM-8),
    // never counts the loan [*top, slots) or the already-given band [*lo, *top).
    const int64_t lo = *lo_ < staging_ ? staging_ : *lo_;
    const int64_t b = cache_.bytes_of(lo) - cache_.bytes_of(staging_);
    return b > 0 ? static_cast<size_t>(b) : 0;
}

int64_t ExpertVramEvictable::freeable() const {
    core::VmmRange* r = cache_.vmm_range();
    if (r == nullptr) return 0;
    const uint64_t G = r->granularity();
    if (G == 0) return 0;
    const int64_t c0 = (int64_t) ((cache_.slot_offset(*lo_) + G - 1) / G);
    const int64_t c1 = (int64_t) (cache_.slot_offset(*top_) / G);
    int64_t n = 0;
    for (int64_t c = c0; c < c1; ++c) n += r->mapped(c) ? 1 : 0;
    return n;
}

void ExpertVramEvictable::guard_setup(std::vector<core::GiveLoan>& loans,
                                      std::vector<core::GiveRegion>& regions) {
    if (!core::slot_give_guard_on()) return;
    if (plumbing_.guard_loans) loans = plumbing_.guard_loans(&cache_);
    if (plumbing_.guard_regions) regions = plumbing_.guard_regions(&cache_);
}

int64_t ExpertVramEvictable::give_chunks(int64_t need, std::vector<int32_t>* deferred, int64_t floor) {
    core::VmmRange* r = cache_.vmm_range();
    if (r == nullptr) return 0;
    const uint64_t G = r->granularity();
    if (G == 0) return 0;
    if (plumbing_.enter_device) plumbing_.enter_device(dev_);
    if (plumbing_.synced && !plumbing_.synced()) return 0;
    std::vector<core::GiveLoan> s_loans;   // (SAGUARO_DEBUG_SLOT_GUARD)
    std::vector<core::GiveRegion> s_regions;
    guard_setup(s_loans, s_regions);

    const size_t i0 = (size_t) layer_lo_ * (size_t) n_expert_;
    const size_t i1 = (size_t) layer_hi_ * (size_t) n_expert_;
    std::vector<int32_t> owner, rank;
    std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
    auto heat = [&](int32_t i) -> float {
        const float u = (heat_ == nullptr || heat_->empty()) ? 0.0f : (*heat_)[(size_t) i];
        return u * 1048576.0f - (float) rank[(size_t) i];
    };
    int64_t gave = 0, moved = 0;
    std::vector<int32_t> out;   // experts evicted
    // A move never lands in an active prompt loan (the read's buffers live in [first_now, slots)).
    int64_t lend_lo = cache_.slots();
    if (plumbing_.loan_lo) {
        const int64_t l = plumbing_.loan_lo();
        if (l >= 0) lend_lo = std::min<int64_t>(lend_lo, l);
    }
    while (freeable() < need && *lo_ > floor) {
        if (owner.empty()) {
            owner.assign((size_t) cache_.slots(), -1);
            for (size_t i = i0; i < i1 && i < residency_->size(); ++i)
                if ((*residency_)[i] >= 0 && (*residency_)[i] < cache_.slots())
                    owner[(size_t) (*residency_)[i]] = (int32_t) i;
            rank.assign(residency_->size(), (int32_t) (profile_ == nullptr ? 0 : profile_->size()));
            if (profile_ != nullptr)
                for (size_t q = 0; q < profile_->size(); ++q) {
                    const size_t idx =
                        (size_t) (*profile_)[q].first * (size_t) n_expert_ + (size_t) (*profile_)[q].second;
                    if (idx < rank.size()) rank[idx] = (int32_t) q;
                }
            for (size_t i = i0; i < i1 && i < residency_->size(); ++i)
                if ((*residency_)[i] >= *top_ && (*residency_)[i] < lend_lo)
                    cold.emplace_back(heat((int32_t) i), (int32_t) i);
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        --*lo_;
        ++gave;
        if (core::slot_give_guard_on())   // this slot must be the cache's to give (kvg's own?)
            core::slot_give_guard(&cache_, {name_.c_str(), "gives a slot up to the budget", *lo_, *lo_ + 1,
                                            (int64_t) (cache_.slot_offset(*lo_) / G),
                                            (int64_t) ((cache_.slot_offset(*lo_ + 1) + G - 1) / G)},
                                   s_loans, s_regions);
        const int32_t oi = (*lo_ >= 0 && *lo_ < (int64_t) owner.size()) ? owner[(size_t) *lo_] : -1;
        if (oi < 0) continue;
        const int64_t layer = oi / n_expert_;
        int32_t vi = -1;
        if (!cold.empty() && cold.back().first < heat(oi)) {   // a hotter expert takes the coldest one's slot
            vi = cold.back().second;
            const int32_t vs = (*residency_)[(size_t) vi];
            const int64_t bb = plumbing_.blob_bytes ? plumbing_.blob_bytes(layer) : 0;
            if (core::slot_give_guard_on())   // the target slot is the cache's, never the loan's
                core::slot_give_guard(&cache_, {name_.c_str(), "moves a hotter expert into a slot", vs, vs + 1, -1, -1},
                                      s_loans, s_regions);
            if (bb == 0 || (int64_t) cache_.slot_room(vs) < bb ||
                cudaMemcpy(cache_.device_slot(vs), cache_.device_slot((int32_t) *lo_), (size_t) bb,
                           cudaMemcpyDeviceToDevice) != cudaSuccess)
                vi = -1;
            else {
                cold.pop_back();
                (*residency_)[(size_t) oi] = vs;
                (*residency_)[(size_t) vi] = core::kNotResident;
                out.push_back(vi);
                ++moved;
            }
        }
        if (vi < 0) {
            (*residency_)[(size_t) oi] = core::kNotResident;
            out.push_back(oi);
        }
    }
    // The moves still read the slots given up: they land before a chunk is unmapped.
    if (gave > 0 && plumbing_.synced && !plumbing_.synced()) {
        emit(plumbing_, std::string("saguaro: elastic slots: moving experts failed on CUDA") +
                            std::to_string(dev_) + ": " + cudaGetErrorString(cudaGetLastError()) + "\n");
        return 0;
    }
    // (a give that failed after its cuts left the card's table behind the mirror, and this one may have cut nothing:
    //  no chunk leaves before the table says so)
    if ((gave > 0 || freeable() > 0) && plumbing_.residency_uploaded && !plumbing_.residency_uploaded()) return 0;
    int64_t given = 0;
    const int64_t c0 = (int64_t) ((cache_.slot_offset(*lo_) + G - 1) / G);
    const int64_t c1 = (int64_t) (cache_.slot_offset(*top_) / G);
    if (core::slot_give_guard_on())   // the region goes to the slot budget: no other owner
        core::slot_give_guard(&cache_, {name_.c_str(), "unmaps the given slots' chunks for the budget", *lo_, *top_,
                                        c0, c1},
                               s_loans, s_regions);
    for (int64_t c = c0; c < c1; ++c)
        if (r->mapped(c))
            if (const core::VmmChunk h = r->unmap(c)) {
                if (plumbing_.chunk_give) plumbing_.chunk_give(dev_, h);
                ++given;
            }
    if (deferred != nullptr)
        deferred->insert(deferred->end(), out.begin(), out.end());
    else if (plumbing_.evicted)
        for (const int32_t i : out) plumbing_.evicted((int64_t) i / n_expert_, (int64_t) i % n_expert_);
    ++gives_;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "saguaro batch: elastic slots: CUDA%d's expert cache gives %lld MiB to the slots or the "
                  "context state (%lld slots, %lld hotter experts moved to colder ones' slots); %lld of "
                  "%lld slots hold experts\n",
                  dev_, (long long) (given * (int64_t) G >> 20), (long long) gave, (long long) moved,
                  (long long) (*lo_ + (cache_.slots() - *top_)), (long long) cache_.slots());
    emit(plumbing_, buf);
    return given;
}

bool ExpertVramEvictable::take_back_chunks(int64_t n) {
    core::VmmRange* r = cache_.vmm_range();
    if (r == nullptr) return true;
    if (n <= 0 || *lo_ >= *top_) return true;
    const uint64_t G = r->granularity();
    if (G == 0) return true;
    if (plumbing_.enter_device) plumbing_.enter_device(dev_);
    if (plumbing_.synced && !plumbing_.synced()) return false;
    std::vector<core::GiveLoan> s_loans;   // (SAGUARO_DEBUG_SLOT_GUARD)
    std::vector<core::GiveRegion> s_regions;
    guard_setup(s_loans, s_regions);

    const int64_t c0 = (int64_t) (cache_.slot_offset(*lo_) / G);
    const int64_t c1 = (int64_t) (cache_.slot_offset(*top_) / G);
    int64_t holes = 0;
    for (int64_t c = c0; c < c1; ++c) holes += r->mapped(c) ? 0 : 1;
    std::vector<core::VmmChunk> got;
    if (plumbing_.chunk_take) got = plumbing_.chunk_take(dev_, std::min(n, holes));
    int64_t cend = c0, want = (int64_t) got.size();   // one run from the lowest hole, as many holes as chunks taken
    while (cend < c1 && want > 0) want -= r->mapped(cend++) ? 0 : 1;
    if (core::slot_give_guard_on())   // a hole the K/V handed out is not this budget's to refill
        core::slot_give_guard(&cache_, {name_.c_str(), "maps budget chunks back into the cache", *lo_, *top_, c0,
                                        cend},
                               s_loans, s_regions);
    size_t gi = 0;
    const bool mapped = r->map_range(c0, cend, [&]() -> core::VmmChunk { return gi < got.size() ? got[gi++] : 0; });
    for (; gi < got.size(); ++gi)
        if (plumbing_.chunk_give) plumbing_.chunk_give(dev_, got[gi]);   // (not used)
    if (!mapped)
        emit(plumbing_, std::string("saguaro: elastic slots: CUDA") + std::to_string(dev_) +
                            "'s expert cache could not map its chunks back: " + core::vmm_last_error() + "\n");
    const int64_t lo0 = *lo_;
    while (*lo_ < *top_) {   // a slot whose chunks are all mapped again holds an expert again
        const int64_t a = (int64_t) (cache_.slot_offset(*lo_) / G);
        const int64_t b = (int64_t) ((cache_.slot_offset(*lo_ + 1) + G - 1) / G);
        bool all = true;
        for (int64_t c = a; c < b && all; ++c) all = r->mapped(c);
        if (!all) break;
        ++*lo_;
    }
    // Refill the slots the take-back completed with the profile's hottest experts it does not hold (the
    // engine's take_back): the blob is copied up from the source, the copy is waited for, and only then
    // does the residency mirror say the slot holds an expert.
    std::vector<std::pair<size_t, int32_t>> filled;
    // PLAN-relief-fence-fix-142: one reader-fence hold per queued refill, taken BEFORE blob_stable and dropped
    // once plumbing_.synced below has landed the copies.  The take-back runs on the give-way's thread, which is
    // not the only thread a K/V grow's relief can run on (layer.cpp:1361/1739/1878), so the latch..copy window
    // is the fault's shape here too.
    std::vector<core::reader_fence::AsyncHold> refill_holds;
    if (profile_ != nullptr && residency_ != nullptr) {
        size_t pi = 0;
        for (int64_t s = lo0; s < *lo_; ++s) {
            const uint64_t room = cache_.slot_room((int32_t) s);
            for (; pi < profile_->size(); ++pi) {
                const int32_t l = (*profile_)[pi].first, e = (*profile_)[pi].second;
                const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
                const int64_t bb = plumbing_.blob_bytes ? plumbing_.blob_bytes(l) : 0;
                if (i >= residency_->size() || (*residency_)[i] >= 0 || bb == 0 || room < (uint64_t) bb) continue;
                if (plumbing_.mark_reads) refill_holds.push_back(plumbing_.mark_reads());
                const uint8_t* b = plumbing_.blob_stable ? plumbing_.blob_stable(l, e) : nullptr;
                if (b == nullptr) continue;
                cudaMemcpyAsync(cache_.device_slot((int32_t) s), b, (size_t) bb, cudaMemcpyHostToDevice, nullptr);
                filled.emplace_back(i, (int32_t) s);
                ++pi;
                break;
            }
        }
    }
    if (plumbing_.synced && !plumbing_.synced()) {
        emit(plumbing_, std::string("saguaro: elastic slots: refilling CUDA") + std::to_string(dev_) +
                            "'s expert cache failed: " + cudaGetErrorString(cudaGetLastError()) + "\n");
        return false;   // refill_holds drop here: the sync failed, so the copies may not have landed
    }
    refill_holds.clear();   // the refills have landed: the holds release now
    for (const auto& [i, s] : filled) (*residency_)[i] = s;
    if (!filled.empty() && plumbing_.residency_uploaded && !plumbing_.residency_uploaded()) return false;
    ++backs_;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "saguaro batch: elastic slots: CUDA%d's expert cache takes %lld MiB back, %lld slots refilled "
                  "from the profile; %lld of %lld slots hold experts\n",
                  dev_, (long long) ((int64_t) got.size() * (int64_t) G >> 20), (long long) filled.size(),
                  (long long) (*lo_ + (cache_.slots() - *top_)), (long long) cache_.slots());
    emit(plumbing_, buf);
    return true;
}

size_t ExpertVramEvictable::release(Where where, int dev, size_t want, QuietPoint quiet) {
    (void) quiet;   // the caller gates on the quiet point; the class gives when asked (ARCH 2.3)
    if (where != Where::device && where != Where::unified) return 0;
    if (dev != dev_ && dev != kNoDevice) return 0;
    if (want == 0) return 0;
    core::VmmRange* r = cache_.vmm_range();
    if (r == nullptr) return 0;
    const uint64_t G = r->granularity();
    if (G == 0) return 0;
    const int64_t need = (int64_t) ((want + G - 1) / G);   // whole chunks cover the ask
    const int64_t given = give_chunks(need, nullptr, staging_);
    return static_cast<size_t>(given * (int64_t) G);
}

void ExpertVramEvictable::offer(Where where, int dev, size_t room) {
    if (where != Where::device && where != Where::unified) return;
    if (dev != dev_ && dev != kNoDevice) return;
    core::VmmRange* r = cache_.vmm_range();
    if (r == nullptr) return;
    const uint64_t G = r->granularity();
    if (G == 0) return;
    const int64_t n = (int64_t) (room / G);
    (void) take_back_chunks(n);
}

// --------------------------------------------------------------------------- ExpertRamEvictable

ExpertRamEvictable::ExpertRamEvictable(int dev, uint64_t floor_bytes, RamPlumbing plumbing)
    : dev_(dev), floor_(floor_bytes), plumbing_(std::move(plumbing)) {}

Owner ExpertRamEvictable::owner() const { return Owner::experts; }

GiveRank ExpertRamEvictable::rank() const { return give_rank_of("expert_ram_tier"); }

double ExpertRamEvictable::cost_per_byte() const { return 1.0; }   // breaks ties inside a rank only (MEM-7)

size_t ExpertRamEvictable::releasable(Where where, int dev) const {
    if (where != Where::host_pageable && where != Where::host_pinned && where != Where::unified) return 0;
    if (dev != dev_ && dev != kNoDevice) return 0;
    const uint64_t live = plumbing_.live_bytes ? plumbing_.live_bytes() : 0;
    // What the tier can hand back above its floor (the policy's arithmetic, need = everything above it).
    return static_cast<size_t>(core::giveback::tier_give_bytes(live, live, floor_));
}

uint64_t ExpertRamEvictable::give_round(uint64_t need) {
    const uint64_t live = plumbing_.live_bytes ? plumbing_.live_bytes() : 0;
    const uint64_t give = core::giveback::tier_give_bytes(live, need, floor_);
    if (give == 0 || !plumbing_.relieve) return 0;
    const uint64_t got = plumbing_.relieve(give);
    if (got > 0) {
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "saguaro: the expert RAM tier gave %llu MiB back, coldest first (floor %llu MiB)\n",
                      (unsigned long long) (got >> 20), (unsigned long long) (floor_ >> 20));
        emit(plumbing_, buf);
    }
    return got;
}

uint64_t ExpertRamEvictable::take_back_round(uint64_t want) {
    const uint64_t live = plumbing_.live_bytes ? plumbing_.live_bytes() : 0;
    const uint64_t target = plumbing_.target_bytes ? plumbing_.target_bytes() : 0;
    if (want == 0 || !plumbing_.restore) return 0;
    // The policy's rate-limited take-back: at most `want`, growing toward the target, never past it.
    const uint64_t step = target > live ? std::min(want, target - live) : 0;
    if (step == 0) return 0;
    return core::giveback::take_back_round(step, step, [&](uint64_t ask) { return plumbing_.restore(ask); },
                                           [] { return false; });
}

size_t ExpertRamEvictable::release(Where where, int dev, size_t want, QuietPoint quiet) {
    (void) quiet;
    if (where != Where::host_pageable && where != Where::host_pinned && where != Where::unified) return 0;
    if (dev != dev_ && dev != kNoDevice) return 0;
    return static_cast<size_t>(give_round(want));
}

void ExpertRamEvictable::offer(Where where, int dev, size_t room) {
    if (where != Where::host_pageable && where != Where::host_pinned && where != Where::unified) return;
    if (dev != dev_ && dev != kNoDevice) return;
    (void) take_back_round(room);
}

}  // namespace strata::program