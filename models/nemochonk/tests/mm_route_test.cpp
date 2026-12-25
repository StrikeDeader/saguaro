// The NemoChonk dense route's decision (PLAN-nc-ud-fast-routes.md): the pure function
// model/nc_ops_gpu.cu's matmul / matmul_multi take - kernels/mm_route.hpp's route() over
// include/saguaro/kernels/glm_mmvq.hpp's route() (the gl-fast-routes merge's helper, reused not written
// twice) - pinned here with no card and no device.  The device half of the parity (the routed kernels'
// own output) is tests/mm_native_route_device_test.cpp's, labelled nemochonk-device and run on a card.
//
// What is pinned, and why it is the whole decision:
//   * the family's acceptance set - ggml 12 / 13 / 14 (Q4_K / Q5_K / Q6_K) accepted, the set
//     nc-dense-k-types carried; IQ4_XS (23) and Q3_K (11) the named seam (refused, as nc-dense-k-types
//     left them); the element types (F32 0, BF16 30) and Q8_0 (8) NOT here - the family's own kernels
//     are their paths (Q8_0's is the measured 22 tok/s MXFP4 file's path and must not move);
//   * the switch - NEMOCHONK_MMVQ unset or =0 (on=false) forces today's path for every shape, the
//     K-quants included (the route is off until it is measured on a card; the card A/B's old-kernel
//     arm is the unset run);
//   * the types and the rows - every accepted type at rows 0 / -1 / 1..32 / 64: 0 and negative keep
//     today's path; 1 row takes native_mmvq; 2..4 take the interleaved kernel exactly where the
//     card's table has a non-zero cell (the cells transcribed below from glm_mmvq.hpp's
//     kIlRows_75 / kIlRows_61 - QFN's measured cells) and native_mmvq elsewhere; 5..8 and past take
//     native_mmvq's multi-column kernels (the lane carries no cell past 4 columns);
//   * the block alignment - n_in must be a multiple of 256 (the K-quants' block) or the call keeps
//     today's path rather than throwing in native MMVQ's own shape check;
//   * the row groups - route_group()'s tiling (a call past kRouteMaxRows = 4 walks in groups of
//     kRouteMaxGroupRows = 8, the last carrying the remainder) and the two constants;
//   * the consistency with the helper - for an accepted, aligned shape the family's answer IS
//     glm_mmvq::route's (the wrapper adds the gate and nothing else), and for a refused type the
//     family refuses even where glm_mmvq would route (Q8_0 and the covered-but-unaccepted quants).
//
// No fixtures, no device: this runs wherever the library does (the CPU ctest's nemochonk label
// includes it).
#include "nemochonk/kernels/mm_route.hpp"

#include "saguaro/kernels/glm_mmvq.hpp"

#include <cstdio>
#include <cstdint>
#include <initializer_list>

using namespace nemochonk::kernels;
using namespace maya::kernels::glm_mmvq;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                              \
    } while (0)

// ---- the tables the family inherits (glm_mmvq.hpp's kIlRows_75 / kIlRows_61, the Q5_K / Q6_K / Q4_K
// rows transcribed cell for cell: r[ncols - 2][n_out class], classes below 2048 / 4096 / 8192 / 12288
// / more; a non-zero cell is the interleaved kernel's rows a warp, 0 native_mmvq's kernels)
struct Cells {
    int type;
    uint8_t r2[5], r3[5], r4[5];   // 2, 3, 4 columns
};
constexpr Cells kCells75[] = {
    {12, {0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}},   // Q4_K
    {13, {0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}},   // Q5_K
    {14, {0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}},   // Q6_K
};
constexpr Cells kCells61[] = {
    {12, {2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}},   // Q4_K
    {13, {2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}},   // Q5_K
    {14, {0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}},   // Q6_K
};

// the n_out values the sweep uses, by class: 256 / 768 (class 0), 3072 (1), 4096 (2), 8192 (3),
// 12288 / 262144 (4) - the family's shapes land in all five (the k / v projections' and the latent's,
// the 3072 outputs, the 4096, the dense FFN's, the head's)
constexpr int64_t kNOuts[] = {256, 768, 3072, 4096, 8192, 12288, 262144};
constexpr int kCcAll[] = {0, 61, 75, 80, 1201};

// ---- 1. the family's acceptance set
static void test_accepted() {
    CHECK(mm_route::accepted(12), "Q4_K must be accepted");
    CHECK(mm_route::accepted(13), "Q5_K must be accepted");
    CHECK(mm_route::accepted(14), "Q6_K must be accepted");
    // the seam nc-dense-k-types left: covered by native_mmvq, not carried by this family's load path
    CHECK(!mm_route::accepted(11), "Q3_K must stay the named seam");
    CHECK(!mm_route::accepted(23), "IQ4_XS must stay the named seam");
    // Q8_0: the family's own Q8_0 dense path (mm.cu's GEMV under mm_il_table.hpp, the MMQ prompt
    // route) is the measured MXFP4 file's path - the route must not touch it
    CHECK(!mm_route::accepted(8), "Q8_0 must keep the family's own path");
    // the element types native_mmvq does not read (glm_mmvq.hpp's whole fallback list)
    CHECK(!mm_route::accepted(0), "F32 must fall back");
    CHECK(!mm_route::accepted(1), "F16 must fall back");
    CHECK(!mm_route::accepted(30), "BF16 must fall back");
    // the rest of the moe type set and anything else
    for (uint32_t t : {2u, 3u, 4u, 5u, 6u, 7u, 9u, 10u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 24u,
                       29u, 31u, 39u, 42u, 43u, 99u})
        CHECK(!mm_route::accepted(t), "type %u must not be accepted", t);
}

// ---- 2. the switch: off forces today's path for every shape, the accepted ones included
static void test_switch() {
    for (uint32_t t : {12u, 13u, 14u})
        for (int64_t rows = 1; rows <= 32; ++rows)
            for (int cc : kCcAll)
                CHECK(mm_route::route(false, cc, t, rows, 3072, 3072) == kOldKernel,
                      "NEMOCHONK_MMVQ unset or =0 must force today's path (type %u rows %lld cc %d)", t,
                      (long long) rows, cc);
    // 2..4 rows at a cell-bearing card and class: the IL answer the switch must suppress
    CHECK(mm_route::route(false, 75, 13, 2, 3072, 3072) == kOldKernel,
          "the switch must suppress the IL answer at a cell");
    CHECK(mm_route::route(false, 61, 13, 3, 3072, 768) == kOldKernel,
          "the switch must suppress the IL answer at a cell");
}

// ---- 3. the accepted types at every row: the answer per the transcribed cells
static void test_rows_per_type() {
    for (const Cells& c75 : kCells75)
        for (const Cells& c61 : kCells61) {
            if (c75.type != c61.type) continue;
            const int t = c75.type;
            for (int64_t rows : {int64_t(0), int64_t(-1)})
                CHECK(mm_route::route(true, 75, (uint32_t) t, rows, 3072, 3072) == kOldKernel,
                      "type %d rows %lld must keep today's path", t, (long long) rows);
            for (int64_t rows = 1; rows <= 64; ++rows) {
                // 1 row and past the 2..4 window: native_mmvq's kernels (the lane carries no cell
                // past 4 columns; 1 row reads the plain q8_1 blocks)
                if (rows == 1 || rows > 4) {
                    for (int cc : kCcAll)
                        CHECK(mm_route::route(true, cc, (uint32_t) t, rows, 3072, 3072) == kMmvq,
                              "type %d rows %lld cc %d must route to native_mmvq", t, (long long) rows, cc);
                    continue;
                }
                // 2..4 rows: the interleaved kernel exactly where the card's table has a cell
                for (int64_t n_out : kNOuts) {
                    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2
                                             : n_out < 12288                            ? 3
                                                                                        : 4;
                    const uint8_t cell75 = rows == 2 ? c75.r2[cls] : rows == 3 ? c75.r3[cls] : c75.r4[cls];
                    const uint8_t cell61 = rows == 2 ? c61.r2[cls] : rows == 3 ? c61.r3[cls] : c61.r4[cls];
                    CHECK(mm_route::route(true, 75, (uint32_t) t, rows, 3072, n_out) ==
                              (cell75 != 0 ? kMmvqIl : kMmvq),
                          "type %d rows %lld n_out %lld cc 75: cell %u", t, (long long) rows,
                          (long long) n_out, cell75);
                    CHECK(mm_route::route(true, 61, (uint32_t) t, rows, 3072, n_out) ==
                              (cell61 != 0 ? kMmvqIl : kMmvq),
                          "type %d rows %lld n_out %lld cc 61: cell %u", t, (long long) rows,
                          (long long) n_out, cell61);
                    // every other compute capability reads 0 - native_mmvq's kernels (the HIP build
                    // passes 0: no IL kernel there, native_mmvq.hpp's note)
                    for (int cc : {0, 80, 1201})
                        CHECK(mm_route::route(true, cc, (uint32_t) t, rows, 3072, n_out) == kMmvq,
                              "type %d rows %lld n_out %lld cc %d must route to native_mmvq", t,
                              (long long) rows, (long long) n_out, cc);
                }
            }
        }
}

// ---- 4. the block alignment: n_in off 256 keeps today's path whatever the rows
static void test_alignment() {
    for (uint32_t t : {12u, 13u, 14u})
        for (int64_t rows = 1; rows <= 32; ++rows) {
            CHECK(mm_route::route(true, 75, t, rows, 256, 3072) != kOldKernel,
                  "type %u rows %lld n_in 256 must route", t, (long long) rows);
            CHECK(mm_route::route(true, 75, t, rows, 3072, 3072) != kOldKernel,
                  "type %u rows %lld n_in 3072 must route", t, (long long) rows);
            for (int64_t n_in : {int64_t(250), int64_t(255), int64_t(3000)})
                CHECK(mm_route::route(true, 75, t, rows, n_in, 3072) == kOldKernel,
                      "type %u rows %lld n_in %lld must keep today's path", t, (long long) rows,
                      (long long) n_in);
        }
}

// ---- 5. the refused types at every row and card: today's path, even where glm_mmvq would route
static void test_refused_types() {
    // covered by native_mmvq but not carried by this family's load path
    for (uint32_t t : {2u, 6u, 8u, 11u, 20u, 23u, 42u})
        for (int64_t rows = 1; rows <= 32; ++rows)
            for (int cc : kCcAll)
                CHECK(mm_route::route(true, cc, t, rows, 1024, 4096) == kOldKernel,
                      "type %u rows %lld cc %d must keep today's path (the family's gate)", t,
                      (long long) rows, cc);
    // and Q8_0 explicitly at the shapes the family's own path runs (the MXFP4 file's dense rows)
    for (int64_t rows : {int64_t(1), int64_t(4), int64_t(16)})
        CHECK(mm_route::route(true, 75, 8, rows, 3072, 3072) == kOldKernel,
              "Q8_0 rows %lld must keep the family's own Q8_0 path", (long long) rows);
}

// ---- 6. the row groups: route_group()'s tiling and the two constants (gl-fast-routes step 1's
// widening - the backend walks a call past kRouteMaxRows in groups of route_group()'s size)
static void test_route_groups() {
    CHECK(kRouteMaxRows == 4, "the decode window is 1..4 rows");
    CHECK(kRouteMaxGroupRows == 8, "the row group is the native family's column ceiling, 8");
    for (int64_t rows = 1; rows <= 64; ++rows) {
        const int64_t g = route_group(rows);
        CHECK(g == (rows < kRouteMaxGroupRows ? rows : kRouteMaxGroupRows),
              "route_group(%lld) must be min(rows, 8)", (long long) rows);
        CHECK(g >= 1 && g <= 8, "a group must be 1..8 rows");
        // the walk covers the call exactly: groups of g, the last carrying the remainder
        int64_t covered = 0;
        int groups = 0;
        for (int64_t r0 = 0; r0 < rows; r0 += route_group(rows)) {
            const int64_t rc = rows - r0 < route_group(rows) ? rows - r0 : route_group(rows);
            CHECK(rc >= 1 && rc <= 8, "the group at %lld must be 1..8 rows", (long long) r0);
            covered += rc;
            ++groups;
        }
        CHECK(covered == rows, "the groups must cover the call exactly (%lld)", (long long) rows);
        CHECK(groups == (rows + kRouteMaxGroupRows - 1) / kRouteMaxGroupRows,
              "the group count for %lld rows", (long long) rows);
    }
    // a group's own answer: the first group's decides the call (the gates are row-independent), each
    // group's the IL answer at its own rows - 5..8 has no cell, a remainder of 1..4 may
    CHECK(mm_route::route(true, 75, 13, 8, 3072, 3072) == kMmvq, "an 8-row group has no cell");
    CHECK(mm_route::route(true, 75, 13, 4, 3072, 3072) ==
              (kCells75[1].r4[1] != 0 ? kMmvqIl : kMmvq),
          "a 4-row group takes the table's answer");
}

// ---- 7. the consistency with the helper: the family's answer IS glm_mmvq::route's for an accepted,
// aligned shape (the wrapper adds the gate and nothing else - the decision is not written twice)
static void test_consistency() {
    for (uint32_t t : {12u, 13u, 14u})
        for (int64_t rows = 0; rows <= 32; ++rows)
            for (int cc : kCcAll)
                for (int64_t n_out : kNOuts) {
                    CHECK(mm_route::route(true, cc, t, rows, 3072, n_out) ==
                              route(true, cc, (int) t, rows, 3072, n_out),
                          "the family's answer must be glm_mmvq::route's (type %u rows %lld cc %d)", t,
                          (long long) rows, cc);
                    CHECK(mm_route::route(true, cc, t, rows, 250, n_out) ==
                              route(true, cc, (int) t, rows, 250, n_out),
                          "the misaligned answer must be glm_mmvq::route's too (type %u)", t);
                }
    // and the gate's own direction: a refused type keeps today's path whatever glm_mmvq says
    CHECK(route(true, 75, 8, 4, 3072, 3072) == kMmvq, "glm_mmvq routes Q8_0 (the helper's own answer)");
    CHECK(mm_route::route(true, 75, 8, 4, 3072, 3072) == kOldKernel,
          "the family's gate refuses Q8_0 over the helper");
    CHECK(route(true, 75, 23, 2, 3072, 3072) != kOldKernel, "glm_mmvq routes IQ4_XS (the helper's own answer)");
    CHECK(mm_route::route(true, 75, 23, 2, 3072, 3072) == kOldKernel,
          "the family's gate refuses IQ4_XS (the named seam)");
}

// ---- 8. the sweep: every type of the moe set x rows 0..32 x every card x the aligned and the
// misaligned shape - the answer is today's path, native_mmvq or the interleaved kernel, and the three
// are the whole decision (the plan's "CPU tests of the route decision per type x rows")
static void test_sweep() {
    const uint32_t types[] = {0u,  1u,  2u,  6u,  8u,  10u, 11u, 12u, 13u, 14u,
                              16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 30u, 39u, 42u, 99u};
    for (uint32_t t : types)
        for (int64_t rows = 0; rows <= 32; ++rows)
            for (int cc : kCcAll)
                for (int64_t n_in : {int64_t(256), int64_t(3072), int64_t(250)})
                    for (int64_t n_out : kNOuts) {
                        const Route r = mm_route::route(true, cc, t, rows, n_in, n_out);
                        CHECK(r == kOldKernel || r == kMmvq || r == kMmvqIl, "the answer must be one of the three");
                        if (!mm_route::accepted(t))
                            CHECK(r == kOldKernel, "a refused type must keep today's path (type %u)", t);
                        else if (n_in % 256 != 0 || rows < 1)
                            CHECK(r == kOldKernel, "a misaligned shape or past rows must keep today's path (type %u)",
                                  t);
                        else
                            CHECK(r != kOldKernel, "an accepted aligned shape must route (type %u)", t);
                    }
}

int main() {
    test_accepted();
    test_switch();
    test_rows_per_type();
    test_alignment();
    test_refused_types();
    test_route_groups();
    test_consistency();
    test_sweep();
    std::printf("mm_route_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}