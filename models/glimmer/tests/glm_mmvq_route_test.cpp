// The Glimmer decode route's decision (PLAN-gl-speed-mmvq.md step 2, the fake/CPU-backend half): the pure
// function src/kernels/cuda/glimmer_linear.cu's gemv_q / qkv_gate take - include/saguaro/kernels/glm_mmvq.hpp's
// route() / rows_for() / mmvq_type_covered() - pinned here with no card and no device.  The device half of the
// parity (the routed kernels' own output) is glm_mmvq_device_test's, labelled glimmer-device and run on a card.
//
// What is pinned, and why it is the whole decision:
//   * the switch - SAGUARO_GLM_MMVQ unset or =0 (on=false) forces the per-row kernel for every shape (the
//     route is off until it is measured on a card, PLAN-gl-fast-routes.md step 4; the card A/B's
//     old-kernel arm is the unset run);
//   * the window - rows 1..kRouteMaxRows (4) are the decode window; a call past it (the reads'
//     sub-batches, the wide verifies) routes too, in row groups of route_group()'s size
//     (kRouteMaxGroupRows = 8, the native family's column ceiling), each group's own answer;
//     0 and negative rows keep the per-row kernel;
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
    CHECK(route(false, 75, type, 16, n_in, n_out) == kOldKernel, "switch off must force the old kernel at 16 rows");
    CHECK(route(false, 75, type, 64, n_in, n_out) == kOldKernel, "switch off must force the old kernel at 64 rows");
    // the row count: 0 and negative keep the per-row kernel; every positive count routes
    CHECK(route(true, 75, type, 0, n_in, n_out) == kOldKernel, "0 rows must keep the old kernel");
    CHECK(route(true, 75, type, -1, n_in, n_out) == kOldKernel, "negative rows must keep the old kernel");
    // PLAN-gl-fast-routes.md step 1: a call past the decode window routes too, in ROW GROUPS - the
    // reads' sub-batches and the wide verifies.  5..kRouteMaxGroupRows rows have no cell in this lane's
    // tables, so they take the family's multi-column kernels.
    CHECK(route(true, 75, type, 5, n_in, n_out) == kMmvq, "5 rows (past the window) must route to native_mmvq");
    CHECK(route(true, 75, type, 8, n_in, n_out) == kMmvq, "8 rows must route to native_mmvq");
    CHECK(route(true, 75, type, 16, n_in, n_out) == kMmvq, "16 rows (the reads) must route");
    CHECK(route(true, 75, type, 64, n_in, n_out) == kMmvq, "64 rows (a wide read) must route");
    CHECK(kRouteMaxRows == 4, "the decode window is 1..4 rows");
    CHECK(kRouteMaxGroupRows == 8, "the row group is the native family's column ceiling, 8");
    // 1 row routes (the family's plain kernels - the IL path needs >= 2 columns)
    CHECK(route(true, 75, type, 1, n_in, n_out) == kMmvq, "1 row must route to native_mmvq");
    CHECK(route(true, 0, type, 1, n_in, n_out) == kMmvq, "1 row routes even off a card (cc 0)");
}

// ---- 2b. the row groups (step 1's chunking): the groups tile the call, each within the family's
// ceiling, and a group's own answer is never the old kernel once the gates have passed.
static void test_route_groups() {
    CHECK(route_group(0) == 0, "route_group(0) is 0 (the caller never walks an empty call)");
    CHECK(route_group(1) == 1, "route_group(1) == 1");
    CHECK(route_group(4) == 4, "route_group(4) == 4");
    CHECK(route_group(8) == 8, "route_group(8) == 8");
    CHECK(route_group(9) == 8, "route_group(9) == 8");
    CHECK(route_group(16) == 8, "route_group(16) == 8");
    CHECK(route_group(64) == 8, "route_group(64) == 8");
    for (int64_t rows = 1; rows <= 64; ++rows) {
        int64_t left = rows;
        int groups = 0;
        while (left > 0) {
            const int64_t g = route_group(left);
            CHECK(g >= 1 && g <= kRouteMaxGroupRows, "route_group(%lld) = %lld outside 1..%lld", (long long) left,
                  (long long) g, (long long) kRouteMaxGroupRows);
            left -= g;
            ++groups;
        }
        CHECK(groups >= 1, "%lld rows made no group", (long long) rows);
        // the group sizes tile the call exactly (the walk above ends at 0), and the first group is the
        // ceiling's size whenever the call is wider than it
        CHECK(route_group(rows) == (rows < kRouteMaxGroupRows ? rows : kRouteMaxGroupRows),
              "route_group(%lld) is not the ceiling's size", (long long) rows);
    }
    // once the gates pass, every group's answer routes - the gates do not depend on the row count
    for (int64_t rows = 1; rows <= 64; ++rows) {
        int64_t left = rows;
        while (left > 0) {
            const int64_t g = route_group(left);
            for (int cc : {0, 61, 75})
                for (int t : {2, 12, 23, 42})
                    CHECK(route(true, cc, t, g, 1024, 4096) != kOldKernel,
                          "a gated call's group of %lld rows (type %d cc %d) must route", (long long) g, t, cc);
            left -= g;
        }
    }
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

// ---- 10. the whole decision swept (PLAN-gl-fast-routes.md's "Prove": a CPU test of the route decision
// for every type x rows 1..32): every type the library accepts and every type it does not, at every row
// count 1..32, on and off a card.  Per cell the sweep pins what the gates above pin piecewise - an
// uncovered type falls back at every row, a covered one routes at every row, kMmvqIl appears exactly
// where the card's table has a cell and the rows are 2..4, and the switch forces the old kernel at every
// cell.  n_in 1024 is a multiple of every block (256 / 64 / 32), so the alignment gate never fires here.
static void test_sweep_types_rows() {
    const int accepted[] = {0, 1, 2, 6, 8, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 30, 42};
    const int cc_all[] = {0, 61, 75};
    for (int t : accepted) {
        for (int64_t rows = 1; rows <= 32; ++rows) {
            for (int cc : cc_all) {
                CHECK(route(false, cc, t, rows, 1024, 4096) == kOldKernel,
                      "the switch off must force the old kernel (type %d rows %lld cc %d)", t, (long long) rows, cc);
                const Route r = route(true, cc, t, rows, 1024, 4096);
                if (!mmvq_type_covered(t)) {
                    CHECK(r == kOldKernel, "type %d is not covered: rows %lld cc %d must fall back", t,
                          (long long) rows, cc);
                    continue;
                }
                CHECK(r != kOldKernel, "type %d cc %d rows %lld must route", t, cc, (long long) rows);
                if (r == kMmvqIl) {
                    CHECK(rows >= 2 && rows <= kRouteMaxRows,
                          "kMmvqIl needs 2..4 rows (type %d rows %lld cc %d)", t, (long long) rows, cc);
                    CHECK(rows_for(cc, t, (int) rows, 4096) != 0,
                          "kMmvqIl needs a table cell (type %d rows %lld cc %d)", t, (long long) rows, cc);
                } else {
                    CHECK(r == kMmvq, "type %d cc %d rows %lld: kMmvq expected (got %d)", t, cc,
                          (long long) rows, (int) r);
                }
            }
        }
    }
    // the types outside the library's table, and the element types, at every row and card
    for (int t : {3, 4, 5, 7, 9, 10, 15, 17, 19, 24, 25, 26, 27, 28, 31, 32, 40, 41, 43, 44, 99})
        for (int64_t rows = 1; rows <= 32; ++rows)
            for (int cc : cc_all)
                CHECK(route(true, cc, t, rows, 1024, 4096) == kOldKernel,
                      "type %d rows %lld cc %d must fall back", t, (long long) rows, cc);
    // the alignment gate at every row: n_in off the type's block keeps the old kernel whatever the rows
    for (int t : {11, 12, 13, 14, 23})
        for (int64_t rows = 1; rows <= 32; ++rows) {
            CHECK(route(true, 75, t, rows, 1024, 4096) != kOldKernel, "type %d rows %lld n_in 1024 must route", t,
                  (long long) rows);
            CHECK(route(true, 75, t, rows, 1025, 4096) == kOldKernel, "type %d rows %lld n_in 1025 must fall back", t,
                  (long long) rows);
        }
    for (int64_t rows = 1; rows <= 32; ++rows) {
        CHECK(route(true, 75, 42, rows, 1024, 4096) != kOldKernel, "Q2_0 rows %lld n_in 1024 must route",
              (long long) rows);
        CHECK(route(true, 75, 42, rows, 1026, 4096) == kOldKernel, "Q2_0 rows %lld n_in 1026 must fall back",
              (long long) rows);
        for (int t : {2, 6, 8, 20})
            CHECK(route(true, 75, t, rows, 1024, 4096) != kOldKernel, "type %d rows %lld n_in 1024 must route", t,
                  (long long) rows);
    }
}

// ---- 11. the many-row kernel (mmvq_tc): only for a caller that asks for it, Q4_K / Q5_K, on sm_75 from 2 rows, on sm_61 from
// one, on gfx12 (1200) from 2 (5 for a matrix under 1024 rows), up to 64 rows a group; every other cell keeps the answer above
static void test_tensor_cores() {
    for (int cc : {0, 61, 70, 75, 80, 86, 120, 1200})
        for (int t : {0, 2, 8, 11, 12, 13, 14, 23, 42})
            for (int64_t n_out : {128, 1024, 2048, 6656, 9984, 101024})
                for (int64_t n_in : {2048, 6656, 9984, 6656 + 32})
                    for (int64_t rows = 1; rows <= 130; ++rows) {
                        const bool want = (cc == 75 || cc == 61 || cc == 1200) && (t == 12 || t == 13) && n_in % 256 == 0 &&
                                          rows >= (cc == 61 ? 1 : cc == 1200 && n_out < 1024 ? 5 : 2);
                        const Route plain = route(true, cc, t, rows, n_in, n_out);
                        const Route r = route(true, cc, t, rows, n_in, n_out, true);
                        CHECK(plain != kMmvqTc, "a caller without mmvq_tc must never be sent to it");
                        CHECK(r == (want ? kMmvqTc : plain), "cc %d type %d rows %lld n_in %lld n_out %lld: got %d", cc,
                              t, (long long) rows, (long long) n_in, (long long) n_out, (int) r);
                        CHECK(route(false, cc, t, rows, n_in, n_out, true) == kOldKernel, "the switch off");
                        const int64_t g = route_group(cc, t, rows, n_in, n_out), top = want ? 64 : 8;
                        CHECK(g == (rows < top ? rows : top), "cc %d type %d rows %lld: group %lld", cc, t,
                              (long long) rows, (long long) g);
                    }
}

int main() {
    test_type_covered();
    test_window_and_switch();
    test_route_groups();
    test_fallback_types();
    test_block_alignment();
    test_rows_for_gates();
    test_class_boundaries();
    test_table_cells();
    test_glimmer_shapes();
    test_route_table_consistency();
    test_sweep_types_rows();
    test_tensor_cores();
    std::printf("glm_mmvq_route_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}