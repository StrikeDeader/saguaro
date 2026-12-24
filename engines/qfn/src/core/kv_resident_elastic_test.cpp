// The elastic KV resident window's arithmetic (include/saguaro_qfn/core/kv_resident_elastic.hpp): the
// start/step/floor/ceiling of the window for a (--kv-resident, --max-context, cap, format) combination,
// the whole-step grow target and the settle's one-step rule, the chunk counts (the 496-int8-slot chunk),
// the over-carve's bytes, the giveway band's grow/shrink asks, the tail shrink target, and the coldness
// order the eviction runs on.  Pure arithmetic - no GPU, no allocation (the slot_sizing_test /
// kv_host_growth_test pattern).
#include "saguaro_qfn/core/kv_resident_elastic.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr int64_t PAGE = 4;                 // cells per page slot (the QSA default)
constexpr int64_t MIN_CELLS = 20480;        // qsa_kv_resident_min()
constexpr uint64_t G = 2ull << 20;          // the VMM chunk (2 MiB)
// int8 K/V, Qwen4 geometry: n_head_kv 2, page 4, head_dim 256, KV_Q8_GROUP 64 -> kv_per_slot's four runs
constexpr uint64_t K8 = 2 * 4 * 256;        // 2048 B: K codes a slot
constexpr uint64_t S8 = 2 * 4 * (256 / 64) * 2;   // 64 B: one scale run a slot
const std::vector<uint64_t> INT8 = {K8, K8, S8, S8};   // 4224 B a slot in total
constexpr uint64_t SLOT_BYTES_INT8 = K8 * 2 + S8 * 2;      // 4224
}  // namespace

int main() {
    // ---- the limits: start / floor / max / step from the load's numbers
    {
        const KvWindowLimits l = kvw_limits(32768, MIN_CELLS, 262144, 0, 8192);
        check(l.start_cells == 32768 && l.floor_cells == MIN_CELLS && l.max_cells == 262144 && l.step_cells == 8192,
              "the live shape: --kv-resident 32768, 256K context, no cap, 8192 step");
        check(l.start_cells >= l.floor_cells, "the start is never below the floor");
        check(l.max_cells >= l.start_cells, "the ceiling is never below the start");
    }
    {   // --kv-resident below the floor: the load's window is the floor
        const KvWindowLimits l = kvw_limits(4096, MIN_CELLS, 262144, 0, 8192);
        check(l.start_cells == MIN_CELLS, "a --kv-resident under the floor starts at the floor");
    }
    {   // the cap: SAGUARO_KV_RESIDENT_ELASTIC_MAX ceilings the window past --max-context
        const KvWindowLimits l = kvw_limits(32768, MIN_CELLS, 1048576, 65536, 8192);
        check(l.max_cells == 65536, "the cap ceilings the window");
        const KvWindowLimits l2 = kvw_limits(32768, MIN_CELLS, 65536, 131072, 8192);
        check(l2.max_cells == 65536, "a cap past --max-context leaves the context");
    }
    {   // the step: <= 0 falls back to the 8192 default
        check(kvw_limits(32768, MIN_CELLS, 262144, 0, 0).step_cells == 8192, "a zero step is the default");
        check(kvw_limits(32768, MIN_CELLS, 262144, 0, -5).step_cells == 8192, "a negative step is the default");
    }

    // ---- the ctl[10] fallback: 0 reads as the carved m.n_slots, a written count reads as itself
    check(kvw_ctl_live_slots(0, 8192) == 8192, "ctl[10] = 0 falls back to m.n_slots (the graph captured without the switch)");
    check(kvw_ctl_live_slots(10240, 8192) == 10240, "a written ctl[10] is the live count");
    check(kvw_ctl_live_slots(-1, 8192) == 8192, "a negative ctl[10] is not a count");

    // ---- slots and the whole-step grow target
    check(kvw_slots(0, PAGE) == 1 && kvw_slots(4, PAGE) == 1 && kvw_slots(5, PAGE) == 2, "slots: at least one, ceil");
    {
        const KvWindowLimits l = kvw_limits(32768, MIN_CELLS, 262144, 0, 8192);
        check(kvw_grow_target(40000, 32768, l) == 40960, "a 40K conversation grows to the whole step past it");
        check(kvw_grow_target(32769, 32768, l) == 40960, "one cell past the window asks for a whole step");
        check(kvw_grow_target(30000, 32768, l) == 32768, "a grow never shrinks (below what it holds)");
        check(kvw_grow_target(1 << 20, 32768, l) == 262144, "the target never passes the ceiling");
        check(kvw_grow_target(1, 20480, l) == 20480, "a conversation that fits a non-step-aligned window asks for nothing (the live window is never rounded up past it)");
        check(kvw_grow_target(20481, 20480, l) == 24576, "one cell past a non-step-aligned window grows to the whole step past it");
    }
    {   // the settle's one-step rule
        const KvWindowLimits l = kvw_limits(32768, MIN_CELLS, 262144, 0, 8192);
        check(kvw_settle_target(32768, 200000, l) == 40960, "a round asks for at most one step past the live window");
        check(kvw_settle_target(32768, 33000, l) == 40960, "the one step covers a conversation just past the window");
        check(kvw_settle_target(262144, 1 << 20, l) == 262144, "a full window asks for nothing more");
    }

    // ---- chunks: the 496-int8-slot chunk, and the per-array chunk counts
    check(kvw_slots_per_chunk(SLOT_BYTES_INT8, G) == 496, "a 2 MiB chunk holds 496 whole int8 slots (496 x 4224 = 1,984 cells)");
    check(kvw_slots_per_chunk(2304, G) == 910 && kvw_slots_per_chunk(3264, G) == 642, "q4_0 and K8V4 chunks");
    check(kvw_chunks(496, SLOT_BYTES_INT8, G) == 1 && kvw_chunks(497, SLOT_BYTES_INT8, G) == 2,
          "496 slots are one chunk, 497 need two");
    check(kvw_grow_chunks(8192, 8192 + 496, SLOT_BYTES_INT8, G) == 1, "a 496-slot grow maps one chunk");
    check(kvw_grow_chunks(8192, 8192 + 100, SLOT_BYTES_INT8, G) == 0, "a partial-chunk grow maps none (the tail chunk holds them)");
    check(kvw_grow_chunks(0, 8192, K8, G) == kvw_chunks(8192, K8, G), "a grow from empty maps the whole array");

    // ---- the window's mapped bytes and the over-carve
    {
        const uint64_t at8192 = kvw_mapped_bytes(8192, INT8, G);
        check(at8192 == kvw_chunks(8192, K8, G) * G * 2 + kvw_chunks(8192, S8, G) * G * 2, "the mapped bytes sum the arrays' chunks");
        check(at8192 > 0 && at8192 % G == 0, "the mapped bytes are whole chunks");
        // the over-carve: the five map arrays at max_slots instead of start_slots
        check(kvw_overcarve_bytes(65536, 8192) == (uint64_t) (65536 - 8192) * 4 * 5, "the over-carve is 5 ints a slot past the start");
        check(kvw_overcarve_bytes(8192, 8192) == 0, "no over-carve when the ceiling is the start");
    }

    // ---- the giveway band's asks (vram_giveway.hpp's rules on the window's bytes)
    {
        vram_giveway::Limits g;   // 512 MiB trigger, 512 MiB band, 256 MiB step
        const uint64_t growable = kvw_growable_bytes(8192, 65536, INT8, G);
        const uint64_t shrinkable = kvw_shrinkable_bytes(65536, 5120, INT8, G);
        check(growable > 0 && shrinkable > 0, "the window can both take and give back");
        // grow only above the band top (trigger + band = 1 GiB)
        check(kvw_grow_ask(vram_giveway::band_top(g) - 1, g, growable) == 0, "no grow at the band top (the hysteresis)");
        check(kvw_grow_ask(g.below_bytes, g, growable) == 0, "no grow under the band top");
        {   // a grow above the band top is the excess, capped by the step and by what is mapped
            const uint64_t free_b = vram_giveway::band_top(g) + (128ull << 20);
            const uint64_t ask = kvw_grow_ask(free_b, g, growable);
            check(ask == std::min(free_b - vram_giveway::band_top(g), std::min(g.step_bytes, growable)),
                  "a grow above the band top is the excess, step- and room-capped");
        }
        // shrink only under the trigger (512 MiB)
        check(kvw_shrink_ask(g.below_bytes, g, shrinkable) == 0, "no shrink at the trigger");
        check(kvw_shrink_ask(g.below_bytes + 1, g, shrinkable) == 0, "no shrink above the trigger");
        {   // a shrink under the trigger is the deficit, capped by the step and by what is mapped
            const uint64_t free_b = g.below_bytes - (64ull << 20);
            const uint64_t ask = kvw_shrink_ask(free_b, g, shrinkable);
            check(ask == std::min(vram_giveway::band_top(g) - free_b, std::min(g.step_bytes, shrinkable)),
                  "a shrink under the trigger is the deficit, step- and room-capped");
        }
        check(kvw_shrink_ask(0, g, 0) == 0, "nothing to give, nothing asked");
    }

    // ---- the tail shrink target: frees the most within the cap, never below the floor
    {
        const int64_t live = 65536, floor = 5120;
        const uint64_t full = kvw_mapped_bytes(live, INT8, G) - kvw_mapped_bytes(floor, INT8, G);
        uint64_t freed = 0;
        // an enormous cap shrinks all the way to the floor
        check(kvw_shrink_target(live, floor, ~0ull, INT8, G, &freed) == floor, "a big cap shrinks to the floor");
        check(freed == full, "and frees everything above it");
        // a cap of zero frees nothing (the target is chunk-aligned, the driver unmaps nothing)
        const int64_t t0 = kvw_shrink_target(live, floor, 0, INT8, G, &freed);
        check(freed == 0 && t0 >= floor && t0 <= live, "no cap, nothing freed");
        // a half cap lands inside [floor, live] and frees at most the cap
        const int64_t mid = kvw_shrink_target(live, floor, full / 2, INT8, G, &freed);
        check(mid >= floor && mid <= live, "the target is within [floor, live]");
        check(freed <= full / 2, "the target frees at most the cap");
        // the target is non-increasing in the cap (more cap, same or smaller target)
        check(kvw_shrink_target(live, floor, full / 2 + 1, INT8, G) <= mid, "more cap, same or smaller target");
        check(kvw_shrink_target(live, floor, full, INT8, G) <= mid, "the full range shrinks at least as far as half");
        // the floor is never crossed
        check(kvw_shrink_target(live, 60000, ~0ull, INT8, G) == 60000, "the floor is respected");
        check(kvw_shrink_target(live, floor, full, INT8, G, &freed) == floor && freed == full,
              "a cap of exactly the full range shrinks to the floor");
        // a cap below the smallest chunk frees nothing
        check(kvw_shrink_target(live, floor, G - 1, INT8, G, &freed) >= t0 && freed <= G - 1,
              "a sub-chunk cap frees at most that chunk");
    }

    // ---- the coldness order: fewest referenced slots first, then the oldest minimum stamp
    {
        const int64_t n = 8, grp = 4;   // two chunks of four slots
        const int32_t stamp[8] = {5, 5, 9, 9,   1, 1, 1, 1};   // chunk 0 newer, chunk 1 older
        const int32_t ref[8] = {1, 1, 0, 0,   0, 0, 0, 0};     // chunk 0 has refs, chunk 1 none
        const std::vector<int64_t> order = kvw_cold_order(stamp, ref, n, grp);
        check(order.size() == 2 && order[0] == 1 && order[1] == 0, "the chunk with no references is coldest, first");
    }
    {   // equal references: the oldest minimum stamp goes first
        const int64_t n = 6, grp = 3;
        const int32_t stamp[6] = {7, 7, 7,   3, 9, 3};   // chunk 0 min 7, chunk 1 min 3
        const int32_t ref[6] = {0, 0, 0,   0, 0, 0};
        const std::vector<int64_t> order = kvw_cold_order(stamp, ref, n, grp);
        check(order.size() == 2 && order[0] == 1, "with equal references the oldest minimum stamp is coldest");
    }
    {   // a remainder group scores its remainder
        const int64_t n = 5, grp = 4;   // groups [0,4) and [4,5)
        const int32_t stamp[5] = {0, 0, 0, 0,   99};
        const int32_t ref[5] = {0, 0, 0, 0,   0};
        const std::vector<int64_t> order = kvw_cold_order(stamp, ref, n, grp);
        check(order.size() == 2 && order[0] == 0 && order[1] == 1, "the older group is coldest even when short");
    }
    {   // no slots: no groups
        check(kvw_cold_order(nullptr, nullptr, 0, 4).empty(), "an empty window has no chunks to rank");
    }

    // ---- the fill constants: -1 is every 0xFF byte, 0 is zero
    check(kvw_fill_pending_u32 == 0xFFFFFFFFu, "the pending fill is int32 -1, every byte");
    check(kvw_fill_zero_u32 == 0u, "the reference fill is zero");

    std::printf("kv_resident_elastic_test: %d checks OK\n", checks);
    return 0;
}