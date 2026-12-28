// engines/qfn/metal/tests/kv_grow_test.cpp - the Metal K/V growth's pure half (src/engine/kv_grow.hpp): the
// low-water mark, the growth target, the step's decision and the stall rule, the delta.  CPU only.
#include "engine/kv_grow.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::metal_engine;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}  // namespace

int main() {
    const double cell = 2.32e9 / 131072.0;   // the P3 exit's K/V with its tables, a cell
    // ---- the mark ----
    check(kv_low_water(196608, cell, kKvCopyMsPerGbStart, 64) == kKvLowWaterMin,
          "the M2 Max's worst copy (3.48 GB at 160 ms/GB) needs ~634 cells of lead: the floor holds");
    const int64_t slow = kv_low_water(196608, cell, 2000.0, 64);
    check(slow > 6500 && slow < 7500, "a copy measured at 2 s/GB raises the mark (~7100 cells)");
    check(kv_low_water(196608, cell, 1e6, 64) == kKvLowWaterMax, "a pathological cost is capped");
    check(kv_low_water(0, cell, kKvCopyMsPerGbStart, 64) == kKvLowWaterMin, "an empty slot: the floor");
    // ---- the target ----
    check(kv_grow_target(10000, 65536, 262144, 4096, 65536) == 0, "far from the edge: nothing posted");
    check(kv_grow_target(61500, 65536, 262144, 4096, 65536) == 131072, "inside the mark: the next step's capacity");
    check(kv_grow_target(250000, 262144, 262144, 4096, 65536) == 0, "at the context's cap: never");
    check(kv_grow_target(200000, 204800, 262144, 8192, 65536) == 262144, "the target never passes the context's cap");
    check(kv_grow_target(130000, 131072, 262144, 32768, 65536) == 196608, "a high mark: past the next step when it must");
    // ---- the step's decision and the stall rule ----
    check(kv_step_grow(1000, 65536, 0, false) == KvStepGrow::fits && !kv_step_stalls(KvStepGrow::fits),
          "room: no growth, no stall");
    check(kv_step_grow(1000, 65536, 131072, false) == KvStepGrow::fits, "room while a growth copies: the step goes on");
    check(kv_step_grow(65600, 65536, 131072, true) == KvStepGrow::landed && !kv_step_stalls(KvStepGrow::landed),
          "the growth had landed: it swaps in between windows, no stall");
    check(kv_step_grow(65600, 65536, 131072, false) == KvStepGrow::wait_landing && kv_step_stalls(KvStepGrow::wait_landing),
          "the growth still copying when the step needs it: the step waits - a stall");
    check(kv_step_grow(65600, 65536, 0, false) == KvStepGrow::grow_now && kv_step_stalls(KvStepGrow::grow_now),
          "no growth posted: the step grows itself - a stall");
    check(kv_step_grow(140000, 65536, 131072, true) == KvStepGrow::grow_now,
          "a posted growth too small (a long prompt chunk): the step grows - a stall");
    // ---- the cost figure ----
    check(kv_copy_cost_update(160.0, 400.0, 2.0) == 180.0, "the running cost: half the newest copy");
    check(kv_copy_cost_update(160.0, 5.0, 0.001) == 160.0, "a tiny copy says nothing about the cost");
    // ---- the delta ----
    check(kv_copy_again_from(31059, 31064) == 31059, "the posting window's own cells are copied again");
    check(kv_copy_again_from(31064, 31064) == 31064 && kv_copy_again_from(40000, 31064) == 31064, "never past the snapshot");
    check(kv_copy_again_from(-1, 31064) == 0, "never below the first cell");
    KvSpan d = kv_delta_bytes(60000, 61000, 512, 1, 65536ull * 512, 131072ull * 512);
    check(d.begin == 60000ull * 512 && d.end == 61000ull * 512, "a per-cell buffer: the cells written since the copy");
    d = kv_delta_bytes(60001, 61000, 512, 4, (65536 / 4 + 2) * 512ull, (131072 / 4 + 2) * 512ull);
    check(d.begin == 15000ull * 512 && d.end == (61000 / 4 + 2) * 512ull, "the pooled keys: whole blocks, from the partial one");
    d = kv_delta_bytes(100, 100, 512, 1, 1 << 20, 1 << 21);
    check(d.begin == 0 && d.end == 0, "nothing written: nothing copied");
    d = kv_delta_bytes(0, 70000, 512, 1, 65536ull * 512, 131072ull * 512);
    check(d.end == 65536ull * 512, "clipped to the old buffer");
    // a noted trim at the slot's next step: the noted capacity, or what the step needs
    check(kv_trim_cap(32768, 48, 32768, 65536, 262144) == 32768, "a short chat after a long one: the first capacity");
    check(kv_trim_cap(32768, 40000, 32768, 65536, 262144) == 65536, "the step needs more than was noted: a whole step");
    check(kv_trim_cap(32768, 100001, 32768, 65536, 131072) == 131072, "the slot went on with its long chat after all: nothing is cut");
    check(kv_trim_cap(259, 300, 32768, 65536, 262144) == 32768, "a request's own size, noted unrounded");
    check(kv_trim_cap(200000, 48, 32768, 65536, 230000) == 230000, "never past the context");
    std::printf("kv_grow_test: %d checks OK\n", checks);
    return 0;
}
