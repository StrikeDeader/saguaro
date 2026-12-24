// The Glimmer decode route's decision (PLAN-gl-speed-mmvq.md step 2, the fake/CPU-backend half): the pure
// function src/kernels/cuda/glimmer_linear.cu's gemv_q / qkv_gate take - include/saguaro/kernels/glm_mmvq.hpp's
// route() / rows_for() / mmvq_type_covered() - pinned here with no card and no device.  The device half of the
// parity (the routed kernels' own output) is glm_mmvq_device_test's, labelled glimmer-device and run on a card.
//
// What is pinned, and why it is the whole decision:
//   * the switch - SAGUARO_GLM_MMVQ unset (the rc2 default: off until the card window measures it) or =0
//     (on=false) forces the per-row kernel for every shape (the card A/B's old-kernel arm);
//   * the window - rows 1..kRouteMaxRows (4) route; 0 and 5+ keep the per-row kernel (the reads' wider window
//     and the empty call are not the decode GEMVs this lane serves);
//   * the types - every quant type native_mmvq reads routes; the two element types (F32 0, F16 1) and any
//     unaccepted type fall back (the route's whole fallback list for quantised packs);
//   * the block alignment - n_in must be a multiple of the type's block (256 for the K-quants and IQ4_XS, 64
//     for Q2_0, 32 otherwise) or the call keeps the per-row kernel rather than throwing in native MMVQ's own
//     shape check;
//   * the rows-a-warp tables - rows_for()'s answer per (cc, type, ncols, n_out): the sm_75 / sm_61 cells
//     transcribed from QFN (engines/qfn/include/saguaro_qfn/kernels/mmvq_il_table.hpp), Q8_0 never taking a row,
//     one column only on sm_61, every other compute capability reading 0 (native_mmvq's kernels);
//   * the route's consistency with the table - route() answers kMmvqIl exactly when rows >= 2 and the table
//     has a non-zero cell for this (cc, type, rows, n_out), and kMmvq otherwise (the family's plain kernels).
//
// No fixtures, no device: this runs wherever the library does (the CPU ctest's glimmer label includes it).
#include "saguaro/kernels/glm_mmvq.hpp"

#include <cstdio>
#include <cstdint>
#include <initializer_list>

using namespace maya::kernels::glm_mmvq;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

// ---- 1. the type coverage: every quant type native_mmvq reads, the two element types and the rest not
static void test_type_covered() {
    const int covered[] = {2, 6, 8, 11, 12, 13, 14, 20, 23, 42};
    for (int t : covered) CHECK(mmvq_type_covered(t), "type %d should be covered", t);
    // the element types are the route's whole fallback list for quantised packs
    CHECK(!mmvq_type_covered(0), "F32 must fall back");
    CHECK(!mmvq_type_covered(1), "F16 must fall back");
    // unaccepted types fall back too
    for (int t : {3, 4, 5, 7, 9, 10, 15, 16, 17, 18, 19, 21, 22, 24, 29, 30, 41, 43, 99})
        CHECK(!mmvq_type_covered(t), "type %d must fall back", t);
}

// ---- 2. the window and the switch
static void test_window_and_switch() {
    // a covered, block-aligned shape that would otherwise route (IQ4_XS, n_in 256, n_out 256, 2 rows)
    const int type = 23, n_in = 256, n_out = 256;
    // the switch off forces the per-row kernel for every shape, including the ones that would route
    CHECK(route(false, 75, type, 2, n_in, n_out) == kOldKernel, "SAGUARO_GLM_MMVQ=0 must force the old kernel");
    CHECK(route(false, 61, type, 1, n_in, n_out) == kOldKernel, "switch off must force the old kernel at 1 row");
    // the window: 0 rows and 5+ rows keep the per-row kernel; 1..4 route
    CHECK(route(true, 75, type, 0, n_in, n_out) == kOldKernel, "0 rows must keep the old kernel");
    CHECK(route(true, 75, type, -1, n_in, n_out) == kOldKernel, "negative rows must keep the old kernel");
    CHECK(route(true, 75, type, 5, n_in, n_out) == kOldKernel, "5 rows (past the window) must keep the old kernel");
    CHECK(route(true, 75, type, 16, n_in, n_out) == kOldKernel, "16 rows (the reads) must keep the old kernel");
    CHECK(kRouteMaxRows == 4, "the decode window is 1..4 rows");
    // 1 row routes (the family's plain kernels - the IL path needs >= 2 columns)
    CHECK(route(true, 75, type, 1, n_in, n_out) == kMmvq, "1 row must route to native_mmvq");
    CHECK(route(true, 0, type, 1, n_in, n_out) == kMmvq, "1 row routes even off a card (cc 0)");
}

// ---- 3. the element types and unaccepted types fall back at every row count
static void test_fallback_types() {
    for (int rows = 1; rows <= 4; ++rows) {
        CHECK(route(true, 75, 0, rows, 256, 256) == kOldKernel, "F32 must fall back at %d rows", rows);
        CHECK(route(true, 75, 1, rows, 256, 256) == kOldKernel, "F16 must fall back at %d rows", rows);
        CHECK(route(true, 61, 3, rows, 256, 256) == kOldKernel, "an unaccepted type must fall back at %d rows", rows);
    }
}

// ---- 4. the block alignment: n_in a multiple of the type's block, or the per-row kernel
static void test_block_alignment() {
    // the K-quants and IQ4_XS need n_in % 256 == 0; Q2_0 needs % 64; the rest % 32
    const int k256[] = {11, 12, 13, 14, 23};
    for (int t : k256) {
        CHECK(route(true, 75, t, 2, 256, 256) != kOldKernel, "type %d n_in 256 must route", t);
        CHECK(route(true, 75, t, 2, 512, 256) != kOldKernel, "type %d n_in 512 must route", t);
        CHECK(route(true, 75, t, 2, 288, 256) == kOldKernel, "type %d n_in 288 (not %% 256) must fall back", t);
        CHECK(route(true, 75, t, 2, 32, 256) == kOldKernel, "type %d n_in 32 (not %% 256) must fall back", t);
    }
    CHECK(route(true, 75, 42, 2, 64, 256) != kOldKernel, "Q2_0 n_in 64 must route");
    CHECK(route(true, 75, 42, 2, 128, 256) != kOldKernel, "Q2_0 n_in 128 must route");
    CHECK(route(true, 75, 42, 2, 96, 256) == kOldKernel, "Q2_0 n_in 96 (not %% 64) must fall back");
    // the 32-block types route at any multiple of 32
    for (int t : {2, 6, 8, 20}) {
        CHECK(route(true, 75, t, 2, 32, 256) != kOldKernel, "type %d n_in 32 must route", t);
        CHECK(route(true, 75, t, 2, 512, 256) != kOldKernel, "type %d n_in 512 must route", t);
        CHECK(route(true, 75, t, 2, 48, 256) == kOldKernel, "type %d n_in 48 (not %% 32) must fall back", t);
    }
}

// ---- 5. rows_for: the gates (ncols, Q8_0, cc) before any table is read
static void test_rows_for_gates() {
    // ncols outside 1..4 -> 0
    CHECK(rows_for(75, 23, 0, 256) == 0, "ncols 0 -> 0");
    CHECK(rows_for(75, 23, 5, 256) == 0, "ncols 5 -> 0 (the 5..8-column cells are QFN's, not this lane's)");
    CHECK(rows_for(61, 23, -1, 256) == 0, "negative ncols -> 0");
    // Q8_0 (type 8) never takes a row, on any card, at any ncols / n_out (the p40-nonfinite-136 note)
    for (int cc : {61, 75, 80, 0})
        for (int ncols = 1; ncols <= 4; ++ncols)
            for (int64_t n_out : {256, 4096, 19968})
                CHECK(rows_for(cc, 8, ncols, n_out) == 0, "Q8_0 must never take an IL row (cc %d ncols %d)", cc, ncols);
    // a compute capability with no table reads 0 (native_mmvq's kernels until a measured table is carried)
    for (int cc : {0, 60, 70, 80, 86, 89, 90, 120, 1201})
        for (int t : {23, 12, 13, 14, 11})
            for (int ncols = 2; ncols <= 4; ++ncols)
                CHECK(rows_for(cc, t, ncols, 6656) == 0, "cc %d has no table (type %d ncols %d)", cc, t, ncols);
}

// ---- 6. rows_for: the class boundaries (below 2048 / 4096 / 8192 / 12288 / more)
static void test_class_boundaries() {
    // IQ4_XS on sm_75 at 2 columns: r[0] = {2, 2, 2, 2, 2} - every class is 2, so the boundary is visible
    // through a type whose row differs by class.  Q4_K on sm_75 at 2 columns: r[0] = {0, 4, 2, 4, 4}.
    CHECK(rows_for(75, 12, 2, 2047) == 0, "n_out 2047 is class 0 (Q4_K 2-col -> 0)");
    CHECK(rows_for(75, 12, 2, 2048) == 4, "n_out 2048 is class 1 (Q4_K 2-col -> 4)");
    CHECK(rows_for(75, 12, 2, 4095) == 4, "n_out 4095 is class 1");
    CHECK(rows_for(75, 12, 2, 4096) == 2, "n_out 4096 is class 2 (Q4_K 2-col -> 2)");
    CHECK(rows_for(75, 12, 2, 8191) == 2, "n_out 8191 is class 2");
    CHECK(rows_for(75, 12, 2, 8192) == 4, "n_out 8192 is class 3 (Q4_K 2-col -> 4)");
    CHECK(rows_for(75, 12, 2, 12287) == 4, "n_out 12287 is class 3");
    CHECK(rows_for(75, 12, 2, 12288) == 4, "n_out 12288 is class 4 (Q4_K 2-col -> 4)");
}

// ---- 7. rows_for: the transcribed cells, spot-checked against QFN's tables
static void test_table_cells() {
    // sm_75 (kIlRows_75), r[ncols - 2][cls]
    CHECK(rows_for(75, 23, 2, 256) == 2, "sm_75 IQ4_XS 2-col n_out 256 (cls 0) -> 2");
    CHECK(rows_for(75, 23, 3, 6656) == 4, "sm_75 IQ4_XS 3-col n_out 6656 (cls 2) -> 4");
    CHECK(rows_for(75, 12, 3, 6656) == 2, "sm_75 Q4_K 3-col n_out 6656 (cls 2) -> 2");
    CHECK(rows_for(75, 14, 4, 19968) == 4, "sm_75 Q6_K 4-col n_out 19968 (cls 4) -> 4");
    CHECK(rows_for(75, 11, 2, 2048) == 2, "sm_75 Q3_K 2-col n_out 2048 (cls 1) -> 2");
    CHECK(rows_for(75, 11, 2, 4096) == 4, "sm_75 Q3_K 2-col n_out 4096 (cls 2) -> 4");
    // sm_61 (kIlRows_61)
    CHECK(rows_for(61, 23, 2, 4096) == 4, "sm_61 IQ4_XS 2-col n_out 4096 (cls 2) -> 4");
    CHECK(rows_for(61, 14, 4, 19968) == 2, "sm_61 Q6_K 4-col n_out 19968 (cls 4) -> 2");
    CHECK(rows_for(61, 12, 2, 2048) == 0, "sm_61 Q4_K 2-col n_out 2048 (cls 1) -> 0");
    CHECK(rows_for(61, 11, 4, 256) == 1, "sm_61 Q3_K 4-col n_out 256 (cls 0) -> 1");
    // one column (kIl1Rows_61), sm_61 only; types 23 / 13 / 11 carry a row, 12 / 14 do not
    CHECK(rows_for(61, 23, 1, 4096) == 4, "sm_61 IQ4_XS 1-col n_out 4096 (cls 2) -> 4");
    CHECK(rows_for(61, 13, 1, 19968) == 2, "sm_61 Q5_K 1-col n_out 19968 (cls 4) -> 2");
    CHECK(rows_for(61, 11, 1, 8192) == 2, "sm_61 Q3_K 1-col n_out 8192 (cls 3) -> 2");
    CHECK(rows_for(61, 12, 1, 4096) == 0, "sm_61 Q4_K has no 1-col row -> 0");
    CHECK(rows_for(61, 14, 1, 4096) == 0, "sm_61 Q6_K has no 1-col row -> 0");
    // sm_75 carries no one-column table (its gain measured 0.5%; the T4's cells are Qwen4's, geo-gated)
    CHECK(rows_for(75, 23, 1, 4096) == 0, "sm_75 has no 1-col table -> 0");
    CHECK(rows_for(75, 13, 1, 19968) == 0, "sm_75 has no 1-col table -> 0");
    // a type with no row in the card's table reads 0 (IQ4_XS is in both tables; Q4_0 / Q5_0 / Q8_0 / IQ4_NL /
    // Q2_0 are not IL types at all)
    CHECK(rows_for(75, 2, 2, 4096) == 0, "Q4_0 is not an IL type -> 0");
    CHECK(rows_for(61, 42, 2, 4096) == 0, "Q2_0 is not an IL type -> 0");
}

// ---- 8. Glimmer's own shapes land where the header says they do
static void test_glimmer_shapes() {
    // k / v: n_out 256 (class 0).  q / gate / o_proj: n_out 4096 / 6656 (classes 1 / 2 - both class 2 here,
    // 4096 is the class-1/2 boundary and lands in class 2).  up / gate: n_out 19968 (class 4).  down: 6656.
    // At 2 rows on sm_75, IQ4_XS: every class is 2, so k / v / q / up all take the IL kernel.
    CHECK(rows_for(75, 23, 2, 256) == 2, "Glimmer k/v (n_out 256) sm_75 IQ4_XS 2-row -> IL");
    CHECK(rows_for(75, 23, 2, 4096) == 2, "Glimmer q (n_out 4096) sm_75 IQ4_XS 2-row -> IL");
    CHECK(rows_for(75, 23, 2, 6656) == 2, "Glimmer o_proj (n_out 6656) sm_75 IQ4_XS 2-row -> IL");
    CHECK(rows_for(75, 23, 2, 19968) == 2, "Glimmer up/gate (n_out 19968) sm_75 IQ4_XS 2-row -> IL");
    // the route agrees: a 2-row Glimmer qkv_gate projection on sm_75 with IQ4_XS takes the IL kernel
    CHECK(route(true, 75, 23, 2, 4096, 4096) == kMmvqIl, "Glimmer q 2-row sm_75 IQ4_XS -> kMmvqIl");
    // a 1-row decode GEMV takes the plain kernels (the IL path needs >= 2 columns)
    CHECK(route(true, 75, 23, 1, 4096, 4096) == kMmvq, "Glimmer q 1-row sm_75 -> kMmvq");
}

// ---- 9. the route's consistency with the table: kMmvqIl exactly when rows >= 2 and the cell is non-zero
static void test_route_table_consistency() {
    const int il_types[] = {23, 12, 13, 14, 11};
    for (int cc : {61, 75}) {
        for (int t : il_types) {
            for (int64_t n_out : {256, 2048, 4096, 6656, 8192, 12288, 19968}) {
                for (int64_t rows = 2; rows <= 4; ++rows) {
                    const int64_t n_in = 256;   // block-aligned for every IL type
                    const Route r = route(true, cc, t, rows, n_in, n_out);
                    const int cell = rows_for(cc, t, (int) rows, n_out);
                    if (cell != 0)
                        CHECK(r == kMmvqIl, "cc %d type %d rows %lld n_out %lld: cell %d -> kMmvqIl (got %d)", cc, t,
                              (long long) rows, (long long) n_out, cell, (int) r);
                    else
                        CHECK(r == kMmvq, "cc %d type %d rows %lld n_out %lld: cell 0 -> kMmvq (got %d)", cc, t,
                              (long long) rows, (long long) n_out, (int) r);
                }
            }
        }
    }
    // 1 row is never kMmvqIl, whatever the table says (the IL path is multi-column)
    for (int cc : {61, 75})
        for (int t : il_types)
            CHECK(route(true, cc, t, 1, 256, 19968) == kMmvq, "1 row is never kMmvqIl (cc %d type %d)", cc, t);
}

int main() {
    test_type_covered();
    test_window_and_switch();
    test_fallback_types();
    test_block_alignment();
    test_rows_for_gates();
    test_class_boundaries();
    test_table_cells();
    test_glimmer_shapes();
    test_route_table_consistency();
    std::printf("glm_mmvq_route_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}