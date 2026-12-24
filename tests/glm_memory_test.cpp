// CPU-only policy checks: no HIP/CUDA headers, device queries or allocations.
#include "../src/core/glm_memory.hpp"

#undef NDEBUG   // the checks are asserts: keep them in Release builds
#include <cassert>
#include <cstdio>

static void check_ram_plan() {
    using namespace maya::core::glmfast;
    // The old weighted split gives class 0 excess slots while starving class 1,
    // even though the byte budget exactly covers both mandatory capacities.
    const uint64_t budget = 600;
    const int64_t old0 = (int64_t) ((double) budget * 768 / 1104 / 12);
    const int64_t old1 = (int64_t) ((double) budget * 336 / 1104 / 4);
    assert(old0 > 20 && old1 < 90);
    std::vector<int64_t> slots;
    assert(ram_class_plan(budget, {12, 4}, {20, 90}, {80, 100}, slots));
    assert((slots == std::vector<int64_t>{20, 90}));
    assert(ram_class_plan(900, {12, 4}, {20, 90}, {80, 100}, slots));
    assert(slots[0] >= 20 && slots[1] >= 90);
    assert((uint64_t) slots[0] * 12 + (uint64_t) slots[1] * 4 <= 900);
    assert(ram_class_plan(2000, {12, 4}, {20, 90}, {80, 100}, slots));
    assert((slots == std::vector<int64_t>{80, 100}));
    const auto previous = slots;
    assert(!ram_class_plan(budget - 1, {12, 4}, {20, 90}, {80, 100}, slots));
    assert(slots == previous);  // no partially successful plan

    // The pool tail may all be lent to prefill; the main pool's three promotion
    // spares are not resident expert capacity either (288 - (24 - 3) = 267).
    const int warm = warm_pool_slots(false, 28, 288, 3);
    const int main = warm_pool_slots(false, 24, 288, 3);
    assert(warm == 25 && main == 21);
    assert(288 - main == (288 - warm) + 4);
    assert(ram_class_plan(267 * 16, {16}, {288 - main}, {300}, slots));
    assert(slots[0] == 267);
    assert(!ram_class_plan(266 * 16, {16}, {288 - main}, {300}, slots));

    // Geometry from the Windows Maya-L experiment; this tests the planner, not
    // a claim that these budgets are available on every Windows system.
    const std::vector<size_t> stride{12976128, 11665408};
    const uint64_t measured_budget = 135674292224ull;
    assert(ram_class_plan(measured_budget, stride, {2168, 9214}, {2200, 9298}, slots));
    assert(slots[0] >= 2168 && slots[1] >= 9214);
    assert((uint64_t) slots[0] * stride[0] + (uint64_t) slots[1] * stride[1] <= measured_budget);
    assert(!ram_class_plan(measured_budget, stride, {2184, 9282}, {2216, 9366}, slots));

    // Reject malformed sizes/counts and multiplication overflow before writing
    // output. Test UINT64_MAX even on MSVC, where long double is only double.
    const auto saved = slots;
    assert(!ram_class_plan(100, {0}, {0}, {1}, slots));
    assert(!ram_class_plan(100, {4}, {-1}, {1}, slots));
    assert(!ram_class_plan(100, {4}, {2}, {1}, slots));
    assert(!ram_class_plan(100, {4}, {1}, {}, slots));
    assert(!ram_class_plan(100, {4}, {1}, {(int64_t) std::numeric_limits<int>::max() + 1}, slots));
    assert(!ram_class_plan(std::numeric_limits<size_t>::max(), {std::numeric_limits<size_t>::max()},
                          {2}, {2}, slots));
    assert(slots == saved);
    assert(ram_class_plan(std::numeric_limits<uint64_t>::max(), {1}, {0}, {1}, slots));
    assert(slots[0] == 1);
    assert(ram_class_plan(0, {}, {}, {}, slots) && slots.empty());
    assert(ram_class_plan(0, {4}, {0}, {0}, slots) && slots[0] == 0);

    // Exhaust small integer budgets, including rounding residue and zero slots.
    for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) {
        for (uint64_t bytes = 0; bytes < 256; ++bytes) {
            const uint64_t mandatory = (uint64_t) a * 4 + (uint64_t) b * 9;
            const bool ok = ram_class_plan(bytes, {4, 9}, {a, b}, {a + 3, b + 5}, slots);
            assert(ok == (bytes >= mandatory));
            if (!ok) continue;
            assert(slots[0] >= a && slots[0] <= a + 3);
            assert(slots[1] >= b && slots[1] <= b + 5);
            assert((uint64_t) slots[0] * 4 + (uint64_t) slots[1] * 9 <= bytes);
        }
    }
    assert(!balanced_resident_ram(false, true, false));  // opt-in only
    assert(!balanced_resident_ram(true, false, false));  // non-resident unchanged
    assert(!balanced_resident_ram(true, true, true));    // staging-only unchanged
    assert(balanced_resident_ram(true, true, false));
}

// The decode's indexer score rows (P125i, the GLM memory report rows H and J): the carve is one sub-batch grid of
// pools, growth doubles toward the context's max_pools, and the step's need is never left short.
static void check_score_rows() {
    using namespace maya::core::glmfast;
    // GLM-5.3-Flash geometry: kpool 4, the grid 8256 positions -> 2064 pools
    assert(kScoreGridPositions == 8256);
    assert(glm_score_rows_start(65536, 4) == 2064);   // 262144 ctx: 8 KB carved, not the 256 KB of --max-context
    assert(glm_score_rows_start(8192, 4) == 2064);    // 32768 ctx: the grid, not 8192 pools
    assert(glm_score_rows_start(2064, 4) == 2064);    // 8256 ctx: grid == max_pools
    assert(glm_score_rows_start(1000, 4) == 1000);    // a context shorter than the grid: its own max_pools
    assert(glm_score_rows_start(0, 4) == 0);          // and kpool variants keep the grid in positions
    assert(glm_score_rows_start(2064, 2) == 2064 && glm_score_rows_start(9000, 1) == 8256);
    assert(glm_score_rows_grow(2064, 2064, 65536) == 2064);   // a step that still fits: no growth
    assert(glm_score_rows_grow(2064, 2065, 65536) == 4128);   // the grid passes: double
    assert(glm_score_rows_grow(2064, 5000, 65536) == 5000);   // a step far ahead: jump to its need
    assert(glm_score_rows_grow(60000, 65536, 65536) == 65536);   // capped at the context's max_pools
    assert(glm_score_rows_grow(0, 7, 100) == 7);              // zero capacity: exactly the need
    // doubling from the grid reaches any context, never short of the step, never above max_pools
    for (const int64_t mp : {2064LL, 65536LL, 262144LL}) {
        int64_t cap = glm_score_rows_start(mp, 4);
        for (int64_t pools = 1; pools <= mp; pools += mp / 8 + 1) {
            const int64_t next = glm_score_rows_grow(cap, pools, mp);
            assert(next >= std::max(pools, cap) && next <= mp);
            cap = next;
        }
        assert(cap >= mp);
    }
}

// The static state's DSA pool cache (the pooled indexer keys): the side arena starts at one price grid of pools,
// growth doubles toward max_pools, and no conversation of any length is left short of rows - the shape the decode's
// score rows already have, extended to the cache --max-context used to size (card batch 8: those rows at 1M cost
// the expert pool the prompt tail, and the chunk with it).
static void check_pool_rows() {
    using namespace maya::core::glmfast;
    assert(kPoolCachePositions == 32768);   // the ceiling up to which every layout is the old one
    assert(kPrefillPricePositions == 32768);
    // GLM-5.3-Flash geometry: kpool 4 -> 8192 pools
    assert(glm_pool_rows_start(262144, 4) == 8192);   // 1048576 ctx: 4 MB a layer, not the 134 MB of the ceiling
    assert(glm_pool_rows_start(8192, 4) == 8192);     // 32768 ctx: the whole context == the start
    assert(glm_pool_rows_start(1000, 4) == 1000);     // a shorter context: its own max_pools, never more
    assert(glm_pool_rows_start(0, 4) == 0);
    assert(glm_pool_rows_start(9000, 1) == 9000 && glm_pool_rows_start(20000, 2) == 16384);
    assert(glm_pool_rows_grow(8192, 8192, 262144) == 8192);   // a step that still fits: no growth
    assert(glm_pool_rows_grow(8192, 8193, 262144) == 16384);  // the start passes: double
    assert(glm_pool_rows_grow(8192, 40000, 262144) == 40000); // a slot read far ahead: jump to its need
    assert(glm_pool_rows_grow(200000, 262144, 262144) == 262144);   // capped at the context's max_pools
    // doubling from the start reaches any context, never short, never past max_pools
    for (const int64_t mp : {8192LL, 65536LL, 262144LL}) {
        int64_t cap = glm_pool_rows_start(mp, 4);
        for (int64_t pools = 1; pools <= mp; pools += mp / 8 + 1) {
            const int64_t next = glm_pool_rows_grow(cap, pools, mp);
            assert(next >= std::max(pools, cap) && next <= mp);
            cap = next;
        }
        assert(cap >= mp);
    }
}

// (G21) the streamed ring's backing on the elastic reservation (glm_multi.cu's seq_grow): how many ring slots a
// sequence at `pos` positions must have mapped.  It starts at the resolve's own block (one clock sweep step must
// never see a slot twice), steps in whole SAGUARO_GLM_ELASTIC_STEP pages, and never passes the ring's capacity.
static void check_kv_ring_backed() {
    using namespace maya::core::glmfast;
    assert(kGlmKvRingStartSlots == 1024);   // (== glmf::kKvResolveBlock, pinned by glm_fast_state.hpp's static_assert;
                                            //  the resolve could not be smaller)
    assert(kGlmKvRingStepPositions == 4096);
    // the house geometry: a slot is the indexer's pool (64 positions), a step covers 64 slots, ring 4096 slots
    assert(glm_kv_ring_backed(0, 64, 4096, 4096) == 1024);        // an empty conversation: the resolve's floor
    assert(glm_kv_ring_backed(1, 64, 4096, 4096) == 1024);
    assert(glm_kv_ring_backed(65536, 64, 4096, 4096) == 1024);    // 1024 slots full: the floor covers them exactly
    assert(glm_kv_ring_backed(65537, 64, 4096, 4096) == 1088);    // one position more: a whole step of slots
    assert(glm_kv_ring_backed(100000, 64, 4096, 4096) == 1600);   // ceil(1563/64) = 25 steps
    assert(glm_kv_ring_backed(1LL << 30, 64, 4096, 4096) == 4096);   // the ring's capacity, never past it
    assert(glm_kv_ring_backed(100000, 64, 512, 4096) == 512);    // a ring smaller than the floor: the whole ring
    assert(glm_kv_ring_backed(100000, 64, 0, 4096) == 0);        // no ring at all (streaming off)
    assert(glm_kv_ring_backed(10, 0, 4096, 4096) == 4096);       // degenerate kpool: a position a page
    assert(glm_kv_ring_backed(2000, 64, 4096, 0) == 1024);       // a zero step: the floor rules until the slots pass it
    // any walk over the ring: never below what the positions fill, never above the ring, whole steps in between
    for (const int kpool : {1, 4, 64}) {
        for (const int64_t step : {256LL, 4096LL, 65536LL}) {
            const int64_t ring = 4096, slots_a_step = std::max<int64_t>(1, step / kpool);
            for (int64_t pos = 0; pos <= 1LL << 20; pos += 40991) {
                const int64_t r = glm_kv_ring_backed(pos, kpool, ring, step);
                const int64_t blocks = (pos + kpool - 1) / kpool;
                assert(r >= std::min(blocks, ring) && r <= ring);
                assert(r == ring || r == kGlmKvRingStartSlots || r % slots_a_step == 0);
            }
        }
    }
}

// #8 (ksanislo/saguaro): the elastic budget rule both grow paths ask by (glmfast::el_pool_short, the core of
// glm_multi.cu's el_grow_room that seq_reserve_all and seq_grow call): a grow of `more` bytes over the `backed`
// a part holds is short by exactly backed + more - budget when that passes the budget, and owes the expert pool
// nothing under it (0 - the pool is not asked, and the difference can never underflow: the guard is the 0).  The
// pool gives exactly this, so a grow the budget stopped borrows the amount an up-front reservation would have.
static void check_el_pool_short() {
    using maya::core::glmfast::el_pool_short;
    const size_t G = size_t{1} << 30, M = size_t{1} << 20;
    assert(el_pool_short(100 * M, 50 * M, 200 * M) == 0);        // it fits: the pool is not asked
    assert(el_pool_short(100 * M, 100 * M, 200 * M) == 0);       // exactly the budget: still nothing owed
    assert(el_pool_short(100 * M, 101 * M, 200 * M) == 1 * M);   // one granule over: the exact shortfall
    assert(el_pool_short(190 * M, 20 * M, 200 * M) == 10 * M);   // a big ask over a full budget
    assert(el_pool_short(0, 0, 0) == 0 && el_pool_short(0, G, 0) == G);
    // the reporter's shape (issue #8): a 109 MiB budget a read grows into - the last granule fits, the next is
    // the pool's, never a wrapped difference
    assert(el_pool_short(109 * M - 2 * M, 2 * M, 109 * M) == 0);
    assert(el_pool_short(109 * M - 2 * M, 2 * M + 1, 109 * M) == 1);
    // large but real values: the difference stays the shortfall (backed + more past the budget)
    assert(el_pool_short(3 * G, 5 * G, 4 * G) == 4 * G);
    for (size_t backed = 0; backed <= 4 * G; backed += 512 * M)
        for (size_t more = 0; more <= 4 * G; more += 384 * M) {
            const size_t budget = 2 * G;
            const size_t short_bytes = el_pool_short(backed, more, budget);
            assert(short_bytes == (backed + more > budget ? backed + more - budget : 0));
            assert(short_bytes == 0 || backed + more > budget);
            assert(short_bytes <= more || backed > budget);   // (the pool is asked for no more than the grow owes)
        }
}

// SAGUARO_GLM_ELASTIC's words (src/core/glm_model.cu's two gates): an explicit off turns it off, every other
// value - "on" included - keeps it on, and only the off-reading is what an explicit request on HIP looks like.
// (atoi's reading made "=on" mean off - the review's Low 2: the user enabling the feature got the static state.)
static void check_elastic_words() {
    using namespace maya::core::glmfast;
    assert(!glm_env_explicit_on(nullptr));           // HIP: unset asks for nothing
    assert(!glm_env_explicit_on("0"));
    assert(!glm_env_explicit_on("00"));
    assert(!glm_env_explicit_on("0.5"));             // any leading zero reads as off, as atoi's did
    assert(!glm_env_explicit_on(""));
    assert(!glm_env_explicit_on("false"));
    assert(!glm_env_explicit_on("OFF"));
    assert(!glm_env_explicit_on("No"));
    assert(glm_env_explicit_on("1"));
    assert(glm_env_explicit_on("on"));               // the fixed reading: =on means ON
    assert(glm_env_explicit_on("Yes"));
    assert(glm_env_explicit_on("true"));
    assert(glm_env_default_on(nullptr));             // CUDA: the flipped default - unset means ON
    assert(glm_env_default_on("on"));
    assert(glm_env_default_on("1"));
    assert(!glm_env_default_on("0"));
    assert(!glm_env_default_on("off"));
    assert(!glm_env_default_on("false"));
    assert(!glm_env_default_on(""));
}

// G20: the allocation step a HIP elastic grow asks the driver for (glmfast::glm_hip_alloc_step,
// src/core/glm_memory.hpp; hy4's el::hip_alloc_step shape, 1.2.6's G15 card fix): whole 2 MiB steps or coarser,
// never the 4 KiB minimum gfx1201 reports, and always a whole number of the minimum (one allocation is a whole
// number of granules - the chunk == allocation identity the give-back's per-granule unmap stands on).
static void check_hip_alloc_step() {
    using maya::core::glmfast::glm_hip_alloc_step;
    const uint64_t mib = 1ull << 20, k2 = 2ull << 20;
    assert(glm_hip_alloc_step(0) == k2);            // (no reported minimum: the step itself)
    assert(glm_hip_alloc_step(4096) == k2);         // (gfx1201's 4 KiB minimum: the 2 MiB step)
    assert(glm_hip_alloc_step(1 * mib) == k2);
    assert(glm_hip_alloc_step(k2) == k2);
    assert(glm_hip_alloc_step(3 * mib) == 3 * mib);   // (a coarse minimum wins as it is)
    assert(glm_hip_alloc_step(5ull * mib) == 5ull * mib);
    assert(glm_hip_alloc_step(1536) == 2098176);   // round_up(2 MiB, 1536): the first whole 1536-byte step at or over 2 MiB
    for (uint64_t g : {4096ull, 8192ull, 65536ull, 3ull * mib, 5ull * mib, 3ull << 20, 1536ull}) {
        const uint64_t s = glm_hip_alloc_step(g);
        assert(s >= k2 && s % g == 0 && s >= g);      // (a step, a whole number of granules, never under the minimum)
    }
}

// k4b (PLAN-k4b-glm-hip-58-granules): the grant plan a HIP grow's access takes (glmfast::glm_vmm_grant_plan,
// src/core/glm_memory.hpp).  The 12-05 card batch hung every GLM Maya-L start at the expert pool's ~58th granule:
// a whole-prefix hipMemSetAccess over many mappings was not applied past some count on the RX 9070 XT, so the fix
// grants each grow's OWN newly mapped span in chunks of at most kGlmVmmGrantChunkGranules granules - the ik2
// card-batch-6 / QFN commit_run shape this card proved.  The plan's invariants: the chunks cover [off, off + bytes)
// exactly and in order, each is a whole number of granules, none is longer than the cap, and the pool's
// one-granule grow is a single grant.
static void check_vmm_grant_plan() {
    using namespace maya::core::glmfast;
    const size_t g = 2u << 20;   // (the 2 MiB granule gfx1201's elastic grows in)
    assert(kGlmVmmGrantChunkGranules == 32);
    // the pool's grow - one granule - is one grant of that granule, wherever it sits in the reservation
    {
        const auto p = glm_vmm_grant_plan(57 * g, g, g);
        assert(p.size() == 1 && p[0].off == 57 * g && p[0].bytes == g);
        const auto p0 = glm_vmm_grant_plan(0, g, g);
        assert(p0.size() == 1 && p0[0].off == 0 && p0[0].bytes == g);
    }
    // a grow under the cap is one chunk; the cap itself is one chunk; one granule over is two
    assert(glm_vmm_grant_plan(0, 31 * g, g).size() == 1);
    assert(glm_vmm_grant_plan(0, 32 * g, g).size() == 1);
    assert(glm_vmm_grant_plan(0, 32 * g, g)[0].bytes == 32 * g);
    {
        const auto p = glm_vmm_grant_plan(0, 33 * g, g);
        assert(p.size() == 2 && p[0].bytes == 32 * g && p[1].off == 32 * g && p[1].bytes == g);
    }
    // the 12-05 wall's 58-granule span grown at once: 32 + 26, never one 58-granule grant
    {
        const auto p = glm_vmm_grant_plan(0, 58 * g, g);
        assert(p.size() == 2 && p[0].bytes == 32 * g && p[1].bytes == 26 * g);
    }
    // a large grow that maps many granules in one vmm_back (the elastic state's fixed part does this, ~1500
    // granules; 3202 here as a round size): 101 chunks, the last the residue, none over the cap
    {
        const auto p = glm_vmm_grant_plan(0, 3202 * g, g);
        assert(p.size() == (3202 + 31) / 32);
        size_t covered = 0;
        for (const auto& r : p) {
            assert(r.off == covered && r.bytes <= 32 * g && r.bytes % g == 0);
            covered += r.bytes;
        }
        assert(covered == 3202 * g);
    }
    // a mid-reservation grow starts at its own off, never at the base (the prefix forms are gone): under the cap
    // it is one chunk of its own, and granule-by-granule (cap 1) it walks up from its own off
    {
        const auto p = glm_vmm_grant_plan(100 * g, 3 * g, g);
        assert(p.size() == 1 && p[0].off == 100 * g && p[0].bytes == 3 * g);
        const auto q = glm_vmm_grant_plan(100 * g, 3 * g, g, 1);
        assert(q.size() == 3);
        for (size_t i = 0; i < q.size(); ++i) assert(q[i].off == (100 + i) * g && q[i].bytes == g);
    }
    // the chunk cap is a parameter: 1 granule a chunk grants granule by granule; 0 asks the default
    assert(glm_vmm_grant_plan(0, 4 * g, g, 1).size() == 4);
    assert(glm_vmm_grant_plan(0, 4 * g, g, 0).size() == 1);
    assert(glm_vmm_grant_plan(0, 64 * g, g, 16).size() == 4);
    // nothing to grant: an empty grow (or no granule) plans no ranges
    assert(glm_vmm_grant_plan(0, 0, g).empty());
    assert(glm_vmm_grant_plan(5 * g, 0, g).empty());
    assert(glm_vmm_grant_plan(0, g, 0).empty());
    // the coverage invariant over a sweep of granules, sizes and offsets: contiguous from off to off + bytes,
    // whole granules, none over the cap (the property the driver's "applied past some count" wall turns on)
    for (const size_t gran : {static_cast<size_t>(4096), g, static_cast<size_t>(3u << 20)}) {
        for (size_t n = 1; n <= 200; ++n) {
            const size_t off = (n % 7) * gran;
            const auto p = glm_vmm_grant_plan(off, n * gran, gran);
            size_t covered = off;
            for (const auto& r : p) {
                assert(r.off == covered && r.bytes <= 32 * gran && r.bytes % gran == 0 && r.bytes > 0);
                covered += r.bytes;
            }
            assert(covered == off + n * gran);
        }
    }
}

// P125w: how deep the prompt path may lend the pool's tail (glmfast::lend_keep_floor, src/core/glm_memory.hpp)
static void check_lend_keep_floor() {
    using maya::core::glmfast::lend_keep_floor;
    // mortar's card test at ctx 262144: 14 slots a layer, pool_keep 14 (a route's 9 + 3 spares + the 2 a loan's
    // landing token needs) over a floor of 12 - a pool ON the keep has nothing to lend, so the 2 go too
    assert(lend_keep_floor(14, 14, 12) == 12);
    assert(lend_keep_floor(13, 14, 12) == 12);   // (a pool even short of the keep: the floor is what it may lend to)
    // a pool with a slot to spare keeps its keep: the deeper lend never answers a question that was not asked
    assert(lend_keep_floor(15, 14, 12) == 14);
    assert(lend_keep_floor(288, 14, 12) == 14);   // (a complete pool lends its tail and holds everything else)
    // nothing below the floor to lend, and a keep already at the floor (SAGUARO_GLM_PREFILL_KEEP) stays as it is
    assert(lend_keep_floor(14, 12, 12) == 12);
    assert(lend_keep_floor(12, 12, 12) == 12);
    assert(lend_keep_floor(14, 11, 12) == 11);   // (a keep under the floor is not deepened past it)
}

// P125w (review, card test batch 3): the keep's floor also answers "the keep affords only chunks that re-stage the
// experts per token" (glmfast::prompt_lend_keep): 768-token chunks cost that card 8.29 ms a token against 1536's
// 5.86, and a pool one slot over its keep would otherwise land between the two with 256..512-token chunks.
static void check_prompt_lend_keep() {
    using maya::core::glmfast::prompt_lend_keep;
    using maya::core::glmfast::kPromptAmortChunk;
    assert(kPromptAmortChunk == 1536);
    // the zero-lend case keeps lend_keep_floor's answer exactly
    assert(prompt_lend_keep(14, 14, 12, -1) == 12);
    assert(prompt_lend_keep(13, 14, 12, 2048) == 12);
    assert(prompt_lend_keep(15, 14, 12, -1) == 14);   // (no chunk given: only the zero case deepens)
    // card-test-batch-3's pool, one slot over its keep: the keep affords 1 slot a layer - a chunk of 256..768
    // tokens - so the floor (a route's experts and the spares) is what the prompt may leave
    assert(prompt_lend_keep(16, 15, 13, 768) == 13);
    assert(prompt_lend_keep(16, 15, 13, 512) == 13);
    assert(prompt_lend_keep(16, 15, 13, 0) == 13);    // (no chunk at all is the most starved case)
    // a keep that affords the amortizing chunk keeps everything above the floor it was given
    assert(prompt_lend_keep(16, 15, 13, 1536) == 15);
    assert(prompt_lend_keep(288, 14, 12, 32768) == 14);
    // a keep already at (or under) the floor is never deepened past it, whatever the chunk
    assert(prompt_lend_keep(15, 13, 13, 768) == 13);
    assert(prompt_lend_keep(14, 11, 12, 256) == 11);
}

static void check_tier_registers() {
    using maya::core::glmfast::tier_registers;
    // two or more nodes register on either vendor, as they always have (the placement is the path's point)
    assert(tier_registers(false, 2, false) && tier_registers(true, 2, false) && tier_registers(false, 4, false));
    // one node: AMD's Linux registers too - the allocator's pages count against TTM's page limit (half the RAM by
    // default), past which the kernel swaps them out (mm3's note, measured on the 96 GB RX 9070 XT box: 69 GB at
    // 100-400 MB/s; GLM's budget there is MemAvailable less the headroom, ~84 GB) - while NVIDIA's allocator is
    // sound on one node and stays, its builds byte-identical
    assert(tier_registers(true, 1, false));
    assert(!tier_registers(false, 1, false));
    // the node count unknown (sysfs does not say): the allocator as before - there is no mask to place on
    assert(!tier_registers(true, 0, false) && !tier_registers(false, 0, false));
    // the operator's refusal (SAGUARO_GLM_NUMA=0) wins everywhere
    assert(!tier_registers(true, 1, true) && !tier_registers(true, 4, true) && !tier_registers(false, 2, true));
}

int main() {
    check_ram_plan();
    check_score_rows();
    check_pool_rows();
    check_kv_ring_backed();
    check_el_pool_short();
    check_elastic_words();
    check_hip_alloc_step();
    check_vmm_grant_plan();
    check_lend_keep_floor();
    check_prompt_lend_keep();
    check_tier_registers();
    using maya::core::glmfast::expert_pool_budget;
    using maya::core::glmfast::minimal_ram_tier;
    using maya::core::glmfast::full_unified_pool;
    using maya::core::glmfast::warm_pool_slots;
    using maya::core::glmfast::complete_pool;
    using maya::core::glmfast::complete_pool_slots;
    constexpr size_t G = size_t{1} << 30;
    constexpr size_t experts = 80 * G + 174 * (size_t{1} << 20);

    // A 128 GiB APU with 110 GiB available after setup: the 112 GiB runtime
    // aperture (and even a tiny reported free value) cannot change the OS budget.
    assert(expert_pool_budget(true, 112 * G, 110 * G, G, 16 * G, experts) == experts);
    assert(expert_pool_budget(true, G, 110 * G, G, 16 * G, experts) == experts);
    // Memory pressure leaves 53 GiB; missing MemAvailable or less than headroom
    // leaves zero rather than wrapping or trusting HIP's much larger free figure.
    assert(expert_pool_budget(true, 112 * G, 70 * G, G, 16 * G, experts) == 53 * G);
    assert(expert_pool_budget(true, 112 * G, 0, G, 16 * G, experts) == 0);
    assert(expert_pool_budget(true, 112 * G, 16 * G, G, 16 * G, experts) == 0);
    assert(expert_pool_budget(true, 112 * G, 17 * G, G, 16 * G, experts) == 0);
    // User headroom/reserve and the discrete formula retain their meaning.
    assert(expert_pool_budget(true, 112 * G, 70 * G, 2 * G, 8 * G, experts) == 60 * G);
    assert(expert_pool_budget(false, 12 * G, 110 * G, 3 * G, 16 * G, experts) == 9 * G);
    assert(expert_pool_budget(false, G, 110 * G, 3 * G, 16 * G, experts) == 0);
    assert(minimal_ram_tier(true, true, false));
    assert(!minimal_ram_tier(true, true, true));  // SAGUARO_GLM_RAM_GB / supplied budget wins
    assert(!minimal_ram_tier(true, false, false));
    assert(!minimal_ram_tier(false, true, false));
    // Warm every expert when it fits, and never evict residents to make spares.
    // Smaller APU pools and all discrete pools retain the existing spare quota.
    assert(warm_pool_slots(true, 288, 288, 3) == 288);
    assert(full_unified_pool(true, 288, 288));
    assert(warm_pool_slots(true, 192, 288, 3) == 189);
    assert(!full_unified_pool(true, 192, 288));
    assert(warm_pool_slots(false, 288, 288, 3) == 285);
    assert(!full_unified_pool(false, 288, 288));
    // A complete pool (every expert + the spares in the main slots, the prompt's tail beyond them - the Windows APU's
    // carve-out): the warm-up fills each expert once, never past the 288-entry order
    assert(warm_pool_slots(false, 288 + 3 + 21, 288, 3) == 288);
    assert(warm_pool_slots(false, 290, 288, 3) == 287);
    assert(complete_pool(291, 288, 3));
    assert(!complete_pool(290, 288, 3));
    assert(!complete_pool(288 - 21, 288, 3));
    // 158 GiB of budget, 308 MiB a slot over every MoE layer: 288 + 3 + 18 slots fit; 40 GiB do not; nothing on zeros
    constexpr size_t M = size_t{1} << 20;
    assert(complete_pool_slots(158 * G, 308 * M, 288, 3, 18) == 309);
    assert(complete_pool_slots(309 * 308 * M, 308 * M, 288, 3, 18) == 309);
    assert(complete_pool_slots(309 * 308 * M - 1, 308 * M, 288, 3, 18) == 0);
    assert(complete_pool_slots(40 * G, 308 * M, 288, 3, 18) == 0);
    assert(complete_pool_slots(158 * G, 0, 288, 3, 18) == 0);
    assert(complete_pool_slots(158 * G, 308 * M, 288, 3, -5) == 291);
    // #474: the complete pool is asked for on every GPU (the budget above decides); the setting wins either way
    {
        using maya::core::glmfast::complete_pool_on;
        const auto set = [](const char* v) {
#if defined(_WIN32)
            _putenv_s("SAGUARO_GLM_COMPLETE_POOL", v ? v : "");
#else
            if (v) setenv("SAGUARO_GLM_COMPLETE_POOL", v, 1); else unsetenv("SAGUARO_GLM_COMPLETE_POOL");
#endif
        };
        set(nullptr);
        assert(complete_pool_on());
        set("0");
        assert(!complete_pool_on());
        set("1");
        assert(complete_pool_on());
        set(nullptr);
    }
    // The pool's reserve: 700 MiB, except where it leaves the pool short of its floor (here 2 GiB) - an automatic budget
    // then lowers it to leave exactly the floor, never below 300 MiB; one set by hand or a fixed budget keeps it
    using maya::core::glmfast::pool_reserve;
    const size_t R = 700 * M, S = 300 * M;
    assert(pool_reserve(10 * G, R, false, false, 2 * G, S) == std::make_pair(R, false));            // room for both
    assert(pool_reserve(2 * G + 500 * M, R, false, false, 2 * G, S) == std::make_pair(500 * M, true));
    assert(pool_reserve(2 * G + 300 * M, R, false, false, 2 * G, S) == std::make_pair(S, true));
    assert(pool_reserve(2 * G + 299 * M, R, false, false, 2 * G, S) == std::make_pair(R, false));    // short anyway
    assert(pool_reserve(2 * G + 500 * M, R, true, false, 2 * G, S) == std::make_pair(R, false));     // given
    assert(pool_reserve(2 * G + 500 * M, R, false, true, 2 * G, S) == std::make_pair(R, false));     // --expert-cache N
    // The written budget's check (20 GiB asked, 700 MiB reserve): free as planned gives nothing back; 200 MiB free
    // gives back the 500 short + 64; nearly nothing free 1 GiB twice, then a quarter; a refused piece what it refused
    using maya::core::glmfast::pool_give_back;
    int zr = 0;
    assert(pool_give_back(20 * G, 20 * G, 700 * M, R, zr) == 0);
    assert(pool_give_back(20 * G, 20 * G, 640 * M, R, zr) == 0);
    assert(pool_give_back(20 * G, 20 * G, 200 * M, R, zr) == 564 * M);
    assert(pool_give_back(20 * G, 20 * G, 0, R, zr) == G && zr == 1);
    assert(pool_give_back(20 * G, 20 * G, 0, R, zr) == G && zr == 2);
    assert(pool_give_back(20 * G, 20 * G, 0, R, zr) == 5 * G && zr == 3);
    zr = 0;
    assert(pool_give_back(20 * G, 18 * G, 2 * G, R, zr) == 2 * G);
    assert(pool_give_back(20 * G, 18 * G, 100 * M, R, zr) == 2 * G + 664 * M);
    assert(pool_give_back(G, 0, 0, R, zr) == G);   // never more than was asked
    // #899 (2x RX 9070 16 GB, Linux HIP, Maya-S24, layers [0,12) on the head card, reserve 512 MiB): 1.93 of 15.92 GB
    // in use before the check, so it wrote 15.92 - 1.93 - 0.5 = 13.49 GB.  Read right after its frees, the free VRAM
    // was still 0.50 GB ("other 13.75 GB"): the pool's budget 0, 0 slots a layer.  Waiting for the frees gives the
    // budget back (13.49 GB, the working run's pool); a card whose frees land at once (CUDA) reads no pause at all;
    // frees that never land stop at the limit with the last read.
    {
        using maya::core::glmfast::await_check_frees;
        using maya::core::glmfast::expert_pool_budget;
        const double GB = 1073741824.0;
        const size_t total = (size_t) (15.92 * GB), before = total - (size_t) (1.93 * GB), rsv = 512 * M;
        const size_t held = total - (size_t) (15.42 * GB);   // 15.42 of 15.92 GB in use: the reserve's 0.50 GB free
        assert(expert_pool_budget(false, held, 0, rsv, 0, 0) == 0);   // the failure: no budget at all
        std::vector<size_t> reads = {held, held, held, before};
        size_t at = 0;
        int polls = -1, pauses = 0;
        const size_t fr = await_check_frees(before, 256 * M, 2000, [&] { return reads[std::min(at++, reads.size() - 1)]; },
                                            [&] { ++pauses; }, polls);
        assert(fr == before && polls == 3 && pauses == 3);
        const size_t budget = expert_pool_budget(false, fr, 0, rsv, 0, 0);
        assert(budget > (size_t) (13.4 * GB) && budget < (size_t) (13.6 * GB));   // the working run's 13.49 GB pool
        // frees already landed (CUDA, a V100): the first read, no pause - the budget exactly as before the fix
        at = 0;
        reads = {before - 4 * M};
        assert(await_check_frees(before, 256 * M, 2000, [&] { return reads[0]; }, [&] { ++pauses; }, polls) ==
                   before - 4 * M && polls == 0);
        // never landing: at most max_polls pauses, then the last read (the start reports it)
        assert(await_check_frees(before, 256 * M, 7, [&] { return held; }, [] {}, polls) == held && polls == 7);
        // max_polls 0 (SAGUARO_GLM_POOL_CHECK_WAIT_MS=0): one read, no wait
        assert(await_check_frees(before, 256 * M, 0, [&] { return held; }, [] {}, polls) == held && polls == 0);
    }
    // Windows' commit on an APU (128 GiB RAM: 12.8 GiB kept for the other programs).  A 140 GiB budget, a pool that can
    // take at most 120 GiB, 4 GiB its floor: 100 GiB of commit left caps it at 87.2 GiB and keeps 32.8 off the GPU;
    // with 150 GiB left it is capped to 137.2, still above all the pool takes, so nothing stays off; with 130 it is
    // capped to 117.2 and 2.8 GiB stay off; with no room at all the floor stays; a 16 GiB PC keeps 8 GiB for the others
    using maya::core::glmfast::commit_margin;
    using maya::core::glmfast::commit_pool_cap;
    using maya::core::glmfast::pagefile_hint_gib;
    assert(commit_margin(128 * G) == 128 * G / 10 && commit_margin(16 * G) == 8 * G);
    const size_t mg = 128 * G / 10;
    assert(commit_pool_cap(140 * G, 4 * G, 120 * G, 100 * G, 128 * G) == std::make_pair(100 * G - mg, 20 * G + mg));
    assert(commit_pool_cap(140 * G, 4 * G, 120 * G, 150 * G, 128 * G) == std::make_pair(150 * G - mg, size_t{0}));
    assert(commit_pool_cap(140 * G, 4 * G, 120 * G, 200 * G, 128 * G) == std::make_pair(140 * G, size_t{0}));
    assert(commit_pool_cap(140 * G, 4 * G, 120 * G, 130 * G, 128 * G) == std::make_pair(130 * G - mg, mg - 10 * G));
    assert(commit_pool_cap(140 * G, 4 * G, 120 * G, 5 * G, 128 * G) == std::make_pair(4 * G, 116 * G));
    assert(commit_pool_cap(140 * G, 4 * G, 0, 100 * G, 128 * G) == std::make_pair(100 * G - mg, 40 * G + mg));
    assert(commit_pool_cap(2 * G, 4 * G, 120 * G, 0, 128 * G) == std::make_pair(2 * G, size_t{0}));   // (<= budget)
    assert(commit_pool_cap(10 * G, G, 0, 12 * G, 16 * G) == std::make_pair(4 * G, 6 * G));
    // the page file that keeps 33 GiB more on the GPU, with 128 GiB of RAM and a 32 GiB page file now: 65 GiB
    assert(pagefile_hint_gib(160 * G, 128 * G, 33 * G) == 65);
    assert(pagefile_hint_gib(160 * G, 128 * G, 33 * G - 1) == 65 && pagefile_hint_gib(128 * G, 128 * G, 1) == 1);
    {
        // #924: the room kept above the RAM tier at a pinning cap.  NVIDIA (or any non-AMD-Windows host): 512 MB
        // whatever the cap; a discrete AMD card under Windows: a tenth of the cap, rounded up to 256 MB - a 25.5 GB
        // cap (the report's 7900 XT) keeps 2.75 GB, so the tier lands ~2.2 GB lower than before, and a larger cap
        // keeps more; never under 512 MB; the setting wins on every host (rounded up, 0 = no room).
        using maya::core::glmfast::pin_cap_room;
        const int64_t M = int64_t{1} << 20, GB = int64_t{1} << 30;
        assert(pin_cap_room(false, 25 * GB, -1) == 512 * M && pin_cap_room(false, 0, -1) == 512 * M);
        assert(pin_cap_room(false, 200 * GB, -1) == 512 * M);
        const int64_t cap = 25 * GB + 512 * M;
        const int64_t room = pin_cap_room(true, cap, -1);
        assert(room == 2816 * M && room >= cap / 10 && room % (256 * M) == 0);
        assert(pin_cap_room(true, 60 * GB, -1) == 6144 * M && pin_cap_room(true, 2 * GB, -1) == 512 * M);
        assert(pin_cap_room(true, -1, -1) == 512 * M);
        assert(pin_cap_room(true, 25 * GB, 4096) == 4 * GB && pin_cap_room(false, 25 * GB, 3000) == 3072 * M);
        assert(pin_cap_room(true, 25 * GB, 0) == 0 && pin_cap_room(false, 25 * GB, 512) == 512 * M);
        // the tier the old and the new room give under the report's cap (17.5 GB more pin over 7.97 pinned)
        const int64_t held = 7970 * M, more = 17920 * M;
        assert(more - pin_cap_room(false, held + more, -1) > more - pin_cap_room(true, held + more, -1) + 2 * GB);
        // a Windows APU's shared-memory margin: an eighth of the limit, 1 to 4 GB, whole 256 MB (15.84 GB -> 2 GB,
        // above the 1.71 GB under the limit its start needed)
        using maya::core::glmfast::apu_shared_margin;
        assert(apu_shared_margin(16220 * M) == 2 * GB && apu_shared_margin(16220 * M) > 1751 * M);
        assert(apu_shared_margin(4 * GB) == GB && apu_shared_margin(0) == GB && apu_shared_margin(-1) == GB);
        assert(apu_shared_margin(25 * GB) == 3 * GB + 256 * M && apu_shared_margin(64 * GB) == 4 * GB);
    }
    {
        // #924 / #1035: the cap measured before the expert pool - Windows + a discrete Radeon, one GPU only; never
        // on NVIDIA, Linux, an APU or a split; the setting wins on one GPU (an empty one counts as unset), never in a
        // split
        using maya::core::glmfast::pin_cap_before_pool;
        assert(pin_cap_before_pool(true, false, 1, nullptr) && pin_cap_before_pool(true, false, 1, ""));
        assert(!pin_cap_before_pool(false, false, 1, nullptr) && !pin_cap_before_pool(true, true, 1, nullptr));
        assert(!pin_cap_before_pool(true, false, 2, nullptr) && !pin_cap_before_pool(false, true, 3, nullptr));
        assert(!pin_cap_before_pool(true, false, 1, "0") && pin_cap_before_pool(false, false, 1, "1"));
        assert(pin_cap_before_pool(false, true, 1, "1") && !pin_cap_before_pool(false, true, 2, "1"));
        using maya::core::glmfast::pin_left_since;
        const int64_t M = int64_t{1} << 20, GB = int64_t{1} << 30;
        assert(pin_left_since(29 * GB, 300 * M) == 29 * GB - 300 * M && pin_left_since(GB, 2 * GB) == 0);
        assert(pin_left_since(GB, -5) == GB && pin_left_since(0, 0) == 0);
        // #1366: a probe no further than Windows' pinning budget left (an RTX 3050, Windows 11: budget 46.97 GB, 0.07
        // in use, 46.75 GB pinned in 1 GB / 256 MB pieces before a refusal) - pin_room's pieces then stop at 46.75
        // without one; no budget read, or a budget of 0: the limit as before
        using maya::core::glmfast::pin_probe_limit;
        using maya::core::glmfast::pin_plan_over_budget;
        const uint64_t ub = 48094 * (uint64_t) M, uu = 72 * (uint64_t) M;   // (46.97 GB, 0.07 GB)
        assert(pin_probe_limit(100 * GB, true, ub, uu) == (int64_t) (ub - uu));
        {
            int64_t got = 0;   // (pin_room's pieces under that limit)
            const int64_t lim = pin_probe_limit(100 * GB, true, ub, uu);
            for (const int64_t piece : {GB, 256 * M})
                while (got + piece <= lim) got += piece;
            assert(got == 46 * GB + 768 * M);
        }
        assert(pin_probe_limit(8 * GB, true, ub, uu) == 8 * GB && pin_probe_limit(100 * GB, false, ub, uu) == 100 * GB);
        assert(pin_probe_limit(100 * GB, true, 0, 0) == 100 * GB && pin_probe_limit(GB, true, ub, ub + 1) == 0);
        assert(pin_probe_limit(0, true, ub, uu) == 0 && pin_probe_limit(-1, true, ub, uu) == -1);
        // a class and its room past the budget left: measured first; under it, or no budget read: pinned as before
        assert(pin_plan_over_budget(55 * GB, true, ub, uu) && !pin_plan_over_budget(40 * GB, true, ub, uu));
        assert(!pin_plan_over_budget(55 * GB, false, ub, uu) && !pin_plan_over_budget(55 * GB, true, 0, 0));
        assert(pin_plan_over_budget(GB, true, ub, ub) && !pin_plan_over_budget(0, true, ub, ub));
        // the classes sized one after another under a measured cap never pass it less the room kept above them,
        // and with room to spare each keeps its planned slots (the caller's min with the plan)
        using maya::core::glmfast::pin_cap_share;
        using maya::core::glmfast::pin_cap_room;
        const int64_t stride[] = {6 * M + 3 * 4096, 9 * M + 512, 2 * M + 7};
        const int64_t plan[] = {3000, 1500, 900};   // ~35 GB planned: more than the cap below
        for (const int64_t left0 : {29 * GB + 768 * M, 12 * GB, 40 * GB, 600 * M}) {
            const int64_t keep = pin_cap_room(true, left0, -1);
            int64_t left = left0, pinned = 0;
            for (int c = 0; c < 3; ++c) {
                int64_t planned = 0;
                for (int k = c; k < 3; ++k) planned += plan[k] * stride[k];
                const int64_t n = std::min(plan[c], pin_cap_share(left, keep, planned, plan[c]));
                assert(n >= 0);
                left -= n * stride[c];
                pinned += n * stride[c];
            }
            assert(pinned + keep <= left0 || (left0 <= keep && pinned == 0));
            if (left0 == 40 * GB) assert(pinned == plan[0] * stride[0] + plan[1] * stride[1] + plan[2] * stride[2]);
            if (left0 == 29 * GB + 768 * M) assert(pinned > left0 - keep - 3 * 9 * M);   // (no more than a slot a class lost)
        }
    }
    std::puts("GLM memory policy checks passed (CPU only)");
}
