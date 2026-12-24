// src/hy4/hy4_elastic.hpp - saguaro-hy4's elastic K/V: the arithmetic of growing the caches with what a conversation
// writes instead of with --max-context (G3, ref/REPORT-a1-engine-parity.md's Hy4 gap M: host rows for every position
// pinned up front, hy4_model.cu's kv_host_rows; the whole-context VRAM rows allocated whole at the load).
//
// The host rows of the KV-streaming indexed layers live in a granule arena (saguaro/core/granule_arena.hpp, the GLM
// P125g pattern): the whole context is reserved as address space and a granule is cudaHostRegister'ed the first time
// a position of it is written - one pin STEP of positions at a time, QFN's SAGUARO_KV_HOST_STEP style (HY4_KV_HOST_STEP
// sets the cells, 32768 a step by default).  The whole-context VRAM rows (the start without streaming) stay one
// reservation but are backed with physical pages only where the conversation wrote (CUDA VMM, the doubling regions
// of GLM's elastic contexts and QFN's vmm_grow).  Context not in use costs nothing; the rows themselves, their
// layout and the kernels' sums are untouched - the same answers.
//
// These helpers answer "which bytes does this write touch, how far do we back" without a GPU, so
// tests/hy4_elastic_test.cpp can drive them; the engine side is hy4_model.cu (kv_host_rows, kv_reserve_rows,
// kv_grow_rows).  No CUDA, no allocation, no globals: a pure header.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hy4 {
namespace el {

// A page, the unit the pinning and the backing both work in (the arena's own kPageSize agrees).
constexpr uint64_t kPage = 4096;

inline uint64_t round_up(uint64_t v, uint64_t g) { return g == 0 ? v : (v + g - 1) / g * g; }

// The cells a host-row pin step covers: HY4_KV_HOST_STEP, 32768 a step when unset or silly, at most a full 1M of
// them (a step that large pins every row of a trained 131072 context at once - the old whole-context behaviour).
inline int64_t host_step_cells(int64_t step) {
    if (step <= 0) return 32768;
    return std::min<int64_t>(step, 1048576);
}

// The rows a start CHARGES for the whole-context caches (the VRAM rows, the indexer's pooled keys and the RAM
// gate beside them): one elastic step of positions, not --max-context (G4).  A large ceiling must not change the
// expert placement at the load: what a conversation reaches is backed / pinned a step at a time after that
// (kv_grow_rows, kv_grow_pool, kv_host_grow), and a machine that runs out says so per request, as GLM's elastic
// contexts do.  `elastic` false (HY4_KV_VRAM_ELASTIC=0, or a HIP build whose ROCm or GPU has no virtual memory API -
// G12 gives AMD the same reservation where hipMemCreate / hipMemMap are there) charges the whole context, as the eager
// allocation costs.
inline int64_t charged_rows(int64_t max_ctx, bool elastic, int64_t step) {
    return elastic ? std::min<int64_t>(max_ctx, host_step_cells(step)) : max_ctx;
}

// The indexer's pooled keys (G4): one row per completed group of `kpool` positions, so they grow with the
// context too - on their own scale.  The rows a reservation spans; the rows the positions below end_pos name
// (the groups they complete, plus one row of reading margin the scoring kernels' bounds round against); and
// the rows a start charges, from the same step as the rows above.
inline uint64_t pool_rows(int64_t max_ctx, int64_t kpool) { return (uint64_t)(max_ctx / kpool + 1); }
inline uint64_t pool_grown_rows(int64_t end_pos, int64_t kpool) {
    return end_pos <= 0 ? 0 : (uint64_t)(end_pos / kpool + 1);
}
inline uint64_t pool_charge_rows(int64_t charged_cells, int64_t kpool) {
    return (uint64_t)(charged_cells / kpool + 1);
}

// The granule a layer's row arena divides into: one step of `row_bytes` rows, page rounded (at least one page).
inline uint64_t host_granule(int64_t step_cells, uint64_t row_bytes) {
    return std::max<uint64_t>(round_up((uint64_t) host_step_cells(step_cells) * row_bytes, kPage), kPage);
}

// Without spill the host rows are absolute: a forward writing positions below `end_pos` touches the arena's prefix
// [0, end_pos x row_bytes), capped at the arena. 0: nothing to pin.
inline uint64_t host_store_bytes(int64_t end_pos, uint64_t row_bytes, uint64_t total) {
    if (end_pos <= 0) return 0;
    return std::min<uint64_t>((uint64_t) end_pos * row_bytes, total);
}

// With spill the newest tier holds position p in slot p % tier_rows: the writes of the positions below `end_pos`
// touch the ring slots [0, min(end_pos, tier_rows)), never further.
inline uint64_t host_store_bytes_ring(int64_t end_pos, int64_t tier_rows, uint64_t row_bytes, uint64_t total) {
    if (end_pos <= 0) return 0;
    return std::min<uint64_t>((uint64_t) std::min<int64_t>(end_pos, tier_rows) * row_bytes, total);
}

// A spill read fills the slots [lo, hi) of the arena with rows from the drive before the device may name them:
// the byte span to pin first.  false: the range is empty or runs past the arena.
inline bool host_slot_span(int64_t lo, int64_t hi, uint64_t row_bytes, uint64_t total, uint64_t& off, uint64_t& len) {
    off = 0, len = 0;
    if (lo < 0 || hi <= lo) return false;
    const uint64_t a = (uint64_t) lo * row_bytes, b = (uint64_t) hi * row_bytes;
    if (b > total) return false;
    off = a, len = b - a;
    return true;
}

// What a layer's whole-context VRAM rows reserve as address space: the rows' bytes rounded up to whole backing
// granules, so the last granule may be mapped without running past the reservation (its tail past the rows is
// padding no kernel names).
inline uint64_t vram_reserve_bytes(uint64_t row_bytes_total, uint64_t gran) {
    return round_up(row_bytes_total, gran == 0 ? kPage : std::max<uint64_t>(gran, kPage));
}

// (G15) the allocation step a HIP grow asks the driver for, from the granularity the driver reports as its
// MINIMUM: at least 2 MiB, rounded up to a whole number of the minimum.  This is QFN's proven AMD shape
// (engines/qfn/src/core/vmm.cpp: "gfx1201 reports a 4 KiB minimum granularity; the elastic range works in
// 2 MiB chunks like CUDA's (any multiple of the minimum)"), and the fix for the 12-01 sweep: gfx1201's
// recommended granularity is not one the nit-5 guard can take, so hy4's vmm_granule fell to the 4 KiB minimum
// and the small-scale grows - the indexer's pooled keys, a few hundred bytes a row - asked the driver for
// tens-of-KiB allocations at KiB lines.  The card refused one ("cannot back 0 MiB more of layer 0's cache at
// position 6144": a `len >> 20` of 0 is a grow under 1 MiB, whole numbers of a 4 KiB granule), and the only
// AMD code that ever runs this API asks in 2 MiB steps or coarser (QFN's chunks, ik2's units rounded to the
// recommended granule).  The RDNA 4 driver's backing pages are coarser than the minimum it reports; nothing
// below this step is on the proven list.  A step of at least 1 MiB also keeps the message honest: a grow's
// bytes are whole granules, so with this step a grow that maps anything maps at least 1 MiB - never "0 MiB".
inline uint64_t hip_alloc_step(uint64_t min_gran) {
    constexpr uint64_t kStep = 2ull << 20;   // (2 MiB: the coarsest thing both sibling engines never go under)
    if (min_gran == 0) return kStep;         // (no reported minimum: the step itself; the support test is elsewhere)
    return min_gran >= kStep ? min_gran : round_up(kStep, min_gran);
}

// A grow asked for `need` bytes of a reservation of `cap` (a whole number of granules): what the region holds after.
// Already backed: nothing to do. Nothing backed: back the ask, rounded to a granule and at least one granule.
// Already backing something: at least double it (O(log) map calls a conversation crossing the context pays, QFN's
// doubling rule) - and never past the cap.
inline uint64_t vram_backed(uint64_t backed, uint64_t need, uint64_t cap, uint64_t gran) {
    if (need == 0 || need <= backed) return backed;
    if (backed == 0) return std::min(cap, round_up(std::max(need, gran), gran));
    return std::min(cap, std::max(round_up(need, gran), round_up(2 * backed, gran)));
}

// The bytes a grow must map now: the part of `to_back` that is not backed yet ([backed, to_back) of the region).
inline uint64_t vram_map_bytes(uint64_t backed, uint64_t to_back) { return to_back > backed ? to_back - backed : 0; }

// (G16) The range a HIP grow grants access over, as bytes from the reservation's base: the WHOLE BACKED PREFIX
// [base, base + off + bytes) rather than the grow's own span.  The 12-02 card check refused the abutting form
// ("hipMemSetAccess refused: hip 1 (invalid argument), 4096 KiB at 4.000 MiB": the second grow's
// hipMemCreate / hipMemMap passed, the grant starting flush against the reservation's first allocation did
// not), while this ROCm has never refused a grant that STARTS AT THE RESERVATION'S OWN BASE - the first grow
// of every reservation grants [0, bytes) that way on every sweep since G12 - and QFN proved on this card that
// ONE hipMemSetAccess may cover a run of mapped allocations made from separate handles (commit_run /
// set_access, engines/qfn/src/core/vmm.cpp: the freshly mapped chunks are one allocation each and one grant
// spans the run).  A prefix grant covers every mapping of the reservation whole and starts at the first
// mapping's start (the rules the plan cites from ROCm's docs), re-granting the older mappings' access, which
// both CUDA and HIP document as allowed.  For the first grow (off 0) the two forms are the same call.
inline uint64_t vram_grant_bytes(uint64_t off, uint64_t bytes) { return off + bytes; }

// The latent cache's bytes of ONE position, the whole model's (S4: the INFO line's kv_bytes_token, what serve
// sizes every conversation's cache with - context x this: the "Right now" rows, the conversation table, the
// Context panel).  `row_bytes` is the layout's own row - hy4_model.cu's kv_rb, the 8-bit or F16 row --kv picked,
// the geometry not recomputed here.  `layers` counts the layers whose rows a position adds (the trunk's indexed
// layers: the sliding rings hold a window, not a row a position), `copies` the members holding a copy of those
// rows when --tp splits the model (hy4_tp.hpp: every member keeps a copy of the caches), and `drafter` adds the
// MTP block's rows once - it stands on the head's GPU alone, whatever --tp does.
inline uint64_t kv_bytes_token(uint64_t row_bytes, uint64_t layers, uint64_t copies, bool drafter) {
    return row_bytes * (layers * (copies > 0 ? copies : 1) + (drafter ? 1 : 0));
}

}  // namespace el
}  // namespace hy4
