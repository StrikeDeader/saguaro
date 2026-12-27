// engines/qfn/src/program/evict_experts.hpp - p3-evict-experts (PLAN-migration P3 item 3): the expert VRAM
// cache (MEM-7 rank 7, `expert_vram_cache`) and the expert RAM tier (rank 5, `expert_ram_tier`) as
// `saguaro::mem::Evictable`s, so the Broker (p3-broker-lib) can be handed them and the give-way is one
// mechanism (ref/ARCH-saguaro.md 5.3; SPEC MEM-5, MEM-7, MEM-8; DECISIONS D-002).
//
// THE MECHANISM, NOT THE CALL SITES.  Today the give is a set of lambdas in generate.cpp's main()
// (give_body / give / take_back / elastic_idle) with the floor hardcoded as
// `give_floor = 128`.  These two classes move that mechanism out of main() and behind the Evictable
// interface; the lambdas become thin calls into them (p3-grow-path is what hands them to the Broker and
// rewires the call sites - this task does neither).  The give ORDER (the MEM-7 table) is NOT changed
// here: the broker owns it.  What changes is the FLOOR: MEM-8 removes the fixed 128-slot floor and puts
// the expert VRAM floor at the staging ring the expert stream needs, which the caller sizes and passes in
// (`staging_slots`) - never a compiled constant.
//
// WHY THE PLUMBING IS INJECTED.  The classes must compile and run off-card (the CPU tests build them on
// gpu::fake, the p1-gpu-fake expert-cache pattern), so they reach the engine's pieces - the slot budget,
// the expert source's prefetch, the residency upload, the device sync, the log - only through the hooks
// in `VramPlumbing` / `RamPlumbing`.  The engine wires each hook to its real function; a test wires it to
// a recorder or a no-op.  A null hook is a no-op.  The classes include nothing but ExpertCache, VmmRange,
// the giveback policy and the saguaro::mem headers - no engine-internal header - so the fake test links
// only expert_cache.cpp + vmm.cpp beside them (the gpu_fake_expert_cache_* targets' source set).
#pragma once

#include "saguaro/mem/evictable.hpp"   // saguaro::mem::Evictable, GiveRank, QuietPoint, Owner (types.hpp)

#include "saguaro_qfn/core/expert_cache.hpp"
#include "saguaro_qfn/core/ram_giveback_policy.hpp"
#include "saguaro_qfn/core/reader_fence.hpp"   // the AsyncHold of the take-back refill (header-only, std-only)
#include "saguaro_qfn/core/slot_give_guard.hpp"   // pure (no CUDA): the GiveLoan/GiveRegion types + the crossing check
#include "saguaro_qfn/core/vmm.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

// The give-way rank of a compiled-table step id, READ from config::kGiveWayOrder and never retyped
// (D-002: "a test pins the order"; the order's one source is the generated table).  0 when the id is not
// in the table - a rank the caller must not then hand to the broker as a real step.
saguaro::mem::GiveRank give_rank_of(const char* step_id);

// --------------------------------------------------------------------------- the VRAM cache (rank 7)

// The engine pieces the VRAM evictable calls into.  Every hook is injectable so the class is testable
// off-card; the engine wires each to its real function in generate.cpp.  A null hook is a no-op.
struct VramPlumbing {
    // Make `dev` the calling thread's current device for the duration of a give / take-back (the engine's
    // strata::core::OnDevice).  Null: leave the device alone (the fake test's single device).
    std::function<void(int dev)> enter_device;
    // A physical chunk the cache gave up goes to the card's slot budget (the engine's
    // qsa_slot_budget_give).  Called once per unmapped chunk, in chunk order.
    std::function<void(int dev, strata::core::VmmChunk h)> chunk_give;
    // Take up to `n` physical chunks back from the slot budget (the engine's qsa_slot_budget_take): the
    // handles the offer() remaps.  Empty when the budget has none.
    std::function<std::vector<strata::core::VmmChunk>(int dev, int64_t n)> chunk_take;
    // An expert just left the VRAM cache: (layer, expert).  The engine prefetches it from the source
    // (srcp->prefetch) so the next read does not stall; a test records the order.
    std::function<void(int64_t layer, int64_t expert)> evicted;
    // The host residency mirror was updated by a give / take-back: push it to the device (the engine's
    // give_upload).  false: the upload failed and the caller must not unmap / refill.
    std::function<bool()> residency_uploaded;
    // Drain the device before a give or a take-back (the engine's device_sync).  false: not quiet, give
    // nothing this call.
    std::function<bool()> synced;
    // The blob size of a layer (the engine's expert_layout().blob_bytes), for the move's room check.
    // 0 when unknown.
    std::function<int64_t(int64_t layer)> blob_bytes;
    // The take-back refill's source blob (the engine's srcp->blob_stable): nullptr when the source has no
    // piece for that (layer, expert), and the refill skips it, as take_back did.
    std::function<const uint8_t* (int64_t layer, int64_t expert)> blob_stable;
    // PLAN-relief-fence-fix-142: the reader fence's async hold for one take-back refill (the engine's
    // srcp->mark_reads_async).  Acquired BEFORE blob_stable and dropped once plumbing_.synced has landed the
    // queued cudaMemcpyAsync, so a give-way that flips the source's offsets between the latch and the copy
    // waits for the DMA instead of discarding under it.  Null (a test, or a source with no RAM tier): no hold.
    std::function<strata::core::reader_fence::AsyncHold ()> mark_reads;
    // The lowest slot any ACTIVE prompt loan reaches into this cache (-1: none).  A move never lands in a
    // loan (the read's buffers live above it), exactly as give_body's `lend_lo`.
    std::function<int64_t()> loan_lo;
    // (SAGUARO_DEBUG_SLOT_GUARD) the crossing guard's data providers, read LIVE at every check exactly as
    // generate.cpp's guard_loans / guard_regions read it.  Null: the guard sees no loans / regions of this
    // kind.  The check itself is strata::core::slot_give_guard - a no-op unless the env is set.
    std::function<std::vector<strata::core::GiveLoan> (const void* cache)> guard_loans;
    std::function<std::vector<strata::core::GiveRegion> (const void* cache)> guard_regions;
    // One give / take-back log line (the house logger's shape).  Default: the engine's stderr line, which
    // is kept byte-for-byte; a test swaps it to capture.
    std::function<void(std::string)> log;
};

// The expert VRAM cache as an Evictable (MEM-7 rank 7, `expert_vram_cache`).  It wraps one card's
// `strata::core::ExpertCache` (opened in VMM, as the give path requires) and gives / takes back its slots
// through the VMM range, coldest first down to the staging ring (MEM-8: the ring, not a fixed 128).
//
// State the engine owns and the class reads / writes through pointers (they outlive it - both are locals
// of the same main() scope today): the give band itself (`Give`'s lo/top - the gauges, the crossing guard
// and elastic_idle read them LIVE while a give runs, so the class moves the engine's own cells, not a
// copy), the host residency mirror (`host_res`, expert index -> slot), the heat (`drive.d.usage`, expert
// index -> routing count) and the card's profile share (hottest first).  The give region is [lo, top):
// slots [0, staging) are the staging ring (never given), [staging, lo) the kept experts, [lo, top) the
// slots already given to the budget, [top, slots) the active prompt loan.
class ExpertVramEvictable : public saguaro::mem::Evictable {
public:
    // `layer_lo`/`layer_hi`: the card's layers [layer_lo, layer_hi) - the slice of the (global) residency /
    // heat vectors this cache's experts live in, exactly as give_body bounds them with Give's lb/le.
    // `lo`/`top`: the engine's own give-band cells (Give's lo/top), moved in place.  `name`: this give-way's
    // path in the crossing guard's line (the engine's Give::gpath, "gv CUDA<dev>").
    ExpertVramEvictable(strata::core::ExpertCache& cache, int dev, int64_t staging_slots, int64_t n_expert,
                        int64_t layer_lo, int64_t layer_hi, std::vector<int32_t>* residency,
                        const std::vector<float>* heat,
                        const std::vector<std::pair<int32_t, int32_t>>* profile, VramPlumbing plumbing,
                        int64_t* lo, int64_t* top, std::string name);

    saguaro::mem::Owner owner() const override;                       // Owner::experts (the ledger tag)
    saguaro::mem::GiveRank rank() const override;                     // expert_vram_cache (7)
    // The bytes still giveable: the kept experts above the staging ring.  Never reaches into the ring
    // (MEM-8), never counts the loan or the already-given band.
    size_t releasable(saguaro::mem::Where where, int dev) const override;
    double cost_per_byte() const override;                            // ties inside a rank only (MEM-7)
    // Give up to `want` bytes, coldest first, down to the staging ring, at the caller's quiet point.
    // Returns the bytes given.  The card must be quiet (the caller's gate); `quiet` names the point.
    size_t release(saguaro::mem::Where where, int dev, size_t want, saguaro::mem::QuietPoint quiet) override;
    // Room is back: map chunks into the given band, hottest first (D-008's regrow).  `room` bytes.
    void offer(saguaro::mem::Where where, int dev, size_t room) override;

    // ---- the give mechanism, as generate.cpp's give_body / take_back ran it (the lambdas call these) ----
    // Card k's cache gives its budget at least `need` chunks (fewer at the floor); `deferred` collects the
    // evicted experts instead of prefetching them (null: prefetch here).  Returns the chunks given.
    int64_t give_chunks(int64_t need, std::vector<int32_t>* deferred, int64_t floor);
    // Take up to `n` free budget chunks back and refill the slots they complete, hottest first.
    bool take_back_chunks(int64_t n);
    // The current give band, for the caller's gauges (KMEM / give_tail) - the engine's own cells.
    int64_t give_lo() const { return *lo_; }
    int64_t give_top() const { return *top_; }

private:
    int64_t freeable() const;   // mapped chunks wholly inside [*lo_, *top_)
    void guard_setup(std::vector<strata::core::GiveLoan>& loans, std::vector<strata::core::GiveRegion>& regions);

    strata::core::ExpertCache& cache_;
    int dev_;
    int64_t staging_;                 // the staging ring the expert stream needs: slots [0, staging) never give (MEM-8)
    int64_t n_expert_;                // expert index = layer * n_expert + expert
    int64_t layer_lo_, layer_hi_;     // the card's layers: the residency / heat slice this cache's experts live in
    std::vector<int32_t>* residency_; // host_res: expert index -> slot (-1: not resident)
    const std::vector<float>* heat_;  // drive.d.usage: expert index -> routing count
    const std::vector<std::pair<int32_t, int32_t>>* profile_;   // the card's layers' share, hottest first
    VramPlumbing plumbing_;
    int64_t* lo_;                     // the engine's Give::lo - the give band's bottom (counts down to the ring)
    int64_t* top_;                    // the engine's Give::top - the loan's first slot; [*lo_, *top_) is given
    std::string name_;                // this give-way's path in the guard's line
    int64_t gives_ = 0, backs_ = 0;   // diagnostics, as the engine's Give counters
};

// --------------------------------------------------------------------------- the RAM tier (rank 5)

// The engine pieces the RAM-tier evictable calls into.  The giveback ARITHMETIC is the pure policy in
// saguaro_qfn/core/ram_giveback_policy.hpp (tier_give_bytes / tier_take_back_bytes / take_back_round); the
// tier's own bytes (the source's relieve_ram / restore_resident) come through these hooks.
struct RamPlumbing {
    // The tier's held bytes now and the size it was pinned at (the take-back grows toward it, never past).
    std::function<uint64_t()> live_bytes;
    std::function<uint64_t()> target_bytes;
    // Give back up to `bytes`, coldest first (the engine's source relieve_ram: its reads fall back to the
    // file / SSD tier).  Returns the bytes given.
    std::function<uint64_t(uint64_t bytes)> relieve;
    // Take back up to `bytes` (the engine's source restore_resident, rate-limited).  Returns landed.
    std::function<uint64_t(uint64_t bytes)> restore;
    std::function<void(std::string)> log;
};

// The expert RAM tier as an Evictable (MEM-7 rank 5, `expert_ram_tier`): coldest first, down to the
// configurable floor (SAGUARO_EXPERT_TIER_FLOOR_GIB - a floor the tier itself sets, not MEM-8's staging
// ring, which is a VRAM figure).  The give-way order is the policy's; the bytes are the source's.
class ExpertRamEvictable : public saguaro::mem::Evictable {
public:
    ExpertRamEvictable(int dev, uint64_t floor_bytes, RamPlumbing plumbing);

    saguaro::mem::Owner owner() const override;                       // Owner::experts (the ledger tag)
    saguaro::mem::GiveRank rank() const override;                     // expert_ram_tier (5)
    // The bytes the tier can hand back above its floor.  0 at or under the floor.
    size_t releasable(saguaro::mem::Where where, int dev) const override;
    double cost_per_byte() const override;
    // Give back up to `want` bytes, coldest first, at the caller's quiet point.  Returns the bytes given.
    size_t release(saguaro::mem::Where where, int dev, size_t want, saguaro::mem::QuietPoint quiet) override;
    // Room is back: grow the tier toward its target, rate-limited (the policy's take-back).
    void offer(saguaro::mem::Where where, int dev, size_t room) override;

    // The policy's one round, exposed for the caller's park_tick (the tier gives back in steps).
    uint64_t give_round(uint64_t need);
    uint64_t take_back_round(uint64_t want);

private:
    int dev_;
    uint64_t floor_;
    RamPlumbing plumbing_;
};

}  // namespace strata::program