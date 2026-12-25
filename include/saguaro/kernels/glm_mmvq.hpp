// include/saguaro/kernels/glm_mmvq.hpp - the Glimmer decode route onto the native MMVQ family (the speed
// track's technique 2, PLAN-gl-speed-mmvq.md step 1).  Pure header - no CUDA, no env: the decision the
// CUDA / HIP backend takes (src/kernels/cuda/glimmer_linear.cu's gemv_q / qkv_gate) and the CPU test that
// pins it (models/glimmer/tests/glm_mmvq_route_test.cpp) are the same function.
//
// The route.  Today's decode GEMV is one thread per (row, output), the whole weight row's dot accumulated
// in double in that thread's order (src/kernels/cuda/glimmer_linear.cu's gemv_q_kernel) - latency-bound,
// the correctness-first shape.  The tree's measured bandwidth-bound family is native_mmvq (the pinned
// llama.cpp 3cf03257 kernels, include/saguaro/kernels/native_mmvq.hpp) plus its interleaved (IL) variant -
// the family QFN's decode runs (the reference call shape: engines/qfn/src/core/layer.cpp:211-213 for one
// column, engines/qfn/src/core/verify.cpp:1812-1825 for a multi-row window: quantize once, then
// native_mmvq, or native_q8_1_interleave + native_mmvq_il where the per-arch table says the interleaved
// kernel takes the shape).  This header decides, per call, which of the four paths a decode GEMV takes:
//
//   kOldKernel - the per-row kernel (the fallback: an uncovered type, a shape native MMVQ's own check
//                would refuse, or SAGUARO_GLM_MMVQ=0 - the one switch, read in the backend and
//                registered in serve/env_switches.py; on by default);
//   kMmvq      - native_mmvq on the caller's q8_1 blocks (the family's plain kernels);
//   kMmvqIl    - native_mmvq_il on an interleaved copy of the same blocks (native_q8_1_interleave),
//                the rows-a-warp table's answer for this card;
//   kMmvqTc    - mmvq_tc (int8 tensor cores, mmvq_tc.hpp) for up to 64 rows at once: a drafted verify
//                window and the prompt reads.  Its outputs match native_mmvq to float rounding, not bitwise.
//
// The window.  The route serves the decode GEMVs: 1..4 rows (PLAN-gl-speed-mmvq.md step 1 - one chat's
// token, two chats' tokens, the small verify heads the tree's decode walks issue; the IL tables'
// measured cells are 1..4 columns).  A wider call - the reads' sub-batches and the wide verifies,
// 5..64 rows - runs on the same family in ROW GROUPS (PLAN-gl-fast-routes.md step 1): the native
// family's own column ceiling is 8 (kRouteMaxGroupRows, below), so a call of more than
// kRouteMaxRows rows is served in groups of at most 8 columns, each group's own route() answer - a
// group of 1..4 rows keeps the interleaved kernel where this card's table has a cell, a wider group
// takes native_mmvq's multi-column kernels.  The IL family's 5..8-column cells are QFN's
// (mmvq_il_table.hpp's kIlRows58*), not this lane's, so this lane carries no cell past 4 columns.
//
// The types.  Every quant type the library accepts is one native_mmvq covers (Q4_0, Q5_0, Q8_0, Q3_K,
// Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0); the two element types fall back (F32, F16 - the f32 path's
// weights, which native_mmvq does not read; glm_model.cpp's bind holds a pack F32-or-quantised
// throughout, so the f32 path is the F32 pack's).
//
// The tables (docs/MMVQ_IL_TABLE.md's rule: a cell is a card-measured fact, and every cell is bitwise
// native_mmvq's output - a table is only speed).  This lane carries the plan's three card classes:
//
//   sm_75 (Tesla T4) - kIlRows_75's cells, read off mmvq_il_parity --bench on an RTX 2080 Ti (the 2080
//     Ti's table is the sm_75 series' measured one; the T4's own cells QFN carries - kIlRows_75_qwen4,
//     kIl1Rows_75 - are Qwen4-35B-A3B's head shapes under a geo gate this family is not, so they do not
//     apply here; a T4 retune is the card A/B's, REPORT-gl-speed-mmvq.md);
//   sm_61 (Tesla P40) - kIlRows_61's cells, measured on the P40 itself (three runs), and kIl1Rows_61's
//     one-column cells.  Q8_0 carries no row here: QFN ships its sm_61 Q8_0 IL row default-off (the
//     p40-nonfinite-136 blocker, docs/MMVQ_IL_TABLE.md:49-52), so the P40's Q8_0 keeps native_mmvq's
//     kernels exactly as QFN ships them, and opting the kernel back in is the engine's switch
//     (SAGUARO_SM61_Q8IL=1), not this table's;
//   gfx1201 (RX 9070 XT) - no row: the IL kernels are CUDA-only in this tree.  One row (and k / v under 5) runs
//     native_mmvq, the rest the matrix cores (tc_takes, cc 1200).
//
// Every other compute capability (sm_60, sm_70, sm_80+, ...) reads 0 here - native_mmvq's kernels, the
// family's plain path - until a measured table is carried; QFN's per-arch tables (mmvq_il_table.hpp's
// kIlRows_60 / _70 / _86 / _120 and the shared one) are the source when that happens.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::glm_mmvq {

/// The decode window the route serves, in rows (PLAN-gl-speed-mmvq.md step 1: 1-4 rows).
inline constexpr int64_t kRouteMaxRows = 4;

/// The row groups a routed call of more than kRouteMaxRows rows runs in (PLAN-gl-fast-routes.md
/// step 1): the native family's own column ceiling - include/saguaro/kernels/native_mmvq.hpp:15-16,
/// "ncols is the activation column/token count, 1..8" - and QFN's own group for a wide window
/// (engines/qfn/src/core/verify.cpp's mmvq_columns, :1386-1395, chunks a window past
/// kVerifyMaxT = 8 rows - engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:22 - into column
/// groups of 8, the same call shape).  A group of 1..4 rows keeps route()'s own answer (the
/// interleaved kernel where the card's table has a cell); a wider group takes native_mmvq's
/// multi-column kernels.  Pure, so the CPU test pins the chunking without a card.
inline constexpr int64_t kRouteMaxGroupRows = 8;

/// The rows one launch takes for a call of `rows` rows on the routed path: `rows` itself up to
/// kRouteMaxGroupRows, else a group of that many (the last group carries the remainder).
inline int64_t route_group(int64_t rows) noexcept {
    return rows < kRouteMaxGroupRows ? rows : kRouteMaxGroupRows;
}

/// True for a type native_mmvq reads - every quant type the linear library accepts (glimmer_linear.hpp's
/// `supported` minus the two element types).  The element types (F32 0, F16 1) fall back to the per-row
/// kernel; that pair is the route's whole fallback list for quantised packs.
inline bool mmvq_type_covered(int type) noexcept {
    switch (type) {
        case 2: case 6: case 8: case 11: case 12: case 13: case 14: case 20: case 23: case 42:
            return true;
        default:
            return false;
    }
}

// ---- the rows-a-warp tables (QFN's measured cells, transcribed; engines/qfn/include/saguaro_qfn/kernels/
// mmvq_il_table.hpp is the source and docs/MMVQ_IL_TABLE.md the measurement record) ----

// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048, 4096, 8192,
// 12288, and more; 0: native_mmvq's kernels.  Glimmer's shapes land in: k/v n_out 256 (class 0), q/gate
// and o_proj n_out 4096 / 6656 (classes 1 / 2), up/gate n_out 19968 (class 4), down n_out 6656 (class 2).
struct IlRows {
    int type;
    uint8_t r[3][5];
};
// sm_75 (RTX 2080 Ti's measured table - the sm_75 series'), Q4_K / Q5_K / Q6_K / IQ4_XS / Q3_K.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
constexpr size_t kIlRows_75_n = sizeof(kIlRows_75) / sizeof(IlRows);
// sm_61 (Tesla P40, three runs).  Q8_0's row is deliberately absent (the header note: QFN ships it
// default-off, p40-nonfinite-136).
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
constexpr size_t kIlRows_61_n = sizeof(kIlRows_61) / sizeof(IlRows);
// One column (the plain q8_1 blocks, no interleaved copy): rows a warp by n_out class, 0 = native_mmvq's
// single-column kernels.  sm_61 only - QFN carries no one-column sm_75 table (its gain measured 0.5%;
// the T4's one-column cells are Qwen4's head's, geo-gated there).
struct Il1Rows {
    int type;
    uint8_t r[5];
};
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};

/// The rows a warp for a card of compute capability `cc` (major * 10 + minor; 0 = none) at (`type`,
/// `ncols`, `n_out`); 0: native_mmvq's kernels.  Pure, so the test pins every card's answer without the
/// card.  ncols is 1..4 here (the route's window); Q8_0 (type 8) never takes a row.
inline int rows_for(int cc, int type, int ncols, int64_t n_out) {
    if (ncols < 1 || ncols > 4) return 0;
    if (type == 8) return 0;   // Q8_0: no IL row on any card (the header note)
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols == 1) {
        if (cc == 61)
            for (const Il1Rows& t : kIl1Rows_61)
                if (t.type == type) return t.r[cls];
        return 0;
    }
    const IlRows* t = nullptr;
    size_t n = 0;
    if (cc == 75) {
        t = kIlRows_75;
        n = kIlRows_75_n;
    } else if (cc == 61) {
        t = kIlRows_61;
        n = kIlRows_61_n;
    }
    if (t == nullptr) return 0;   // every other card: native_mmvq's kernels until a measured table is carried
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}

/// The rows one tensor-core launch pair takes (mmvq_tc.hpp's kMmvqTcMaxRows).
inline constexpr int64_t kRouteMaxTcRows = 64;

/// True where mmvq_tc is the fastest kernel, measured with models/glimmer/tests/glm_rows_bench.cpp over Glimmer's shapes, Q4_K
/// and Q5_K: on a T4 (sm_75, tensor cores) from 2 rows, on a P40 (sm_61, INT8 dot products) from one, on an RX 9070 XT (1200,
/// rdna_device.hpp's kCcRdna4) from 2, 5 for a matrix of few rows (k / v).  No other generation has been measured: none takes it.
inline bool tc_takes(int cc, int type, int64_t rows, int64_t n_in, int64_t n_out) noexcept {
    if ((cc != 75 && cc != 61 && cc != 1200) || (type != 12 && type != 13) || n_in % 256 != 0) return false;
    return rows >= (cc == 61 ? 1 : cc == 1200 && n_out < 1024 ? 5 : 2);
}

/// The rows the next launch of a call takes with `rows` left on this card and shape: up to 64 where the tensor-core
/// kernel runs, else route_group()'s.
inline int64_t route_group(int cc, int type, int64_t rows, int64_t n_in, int64_t n_out) noexcept {
    if (tc_takes(cc, type, rows, n_in, n_out)) return rows < kRouteMaxTcRows ? rows : kRouteMaxTcRows;
    return route_group(rows);
}

/// The route's answer for one GEMV call, or for one ROW GROUP of a wider call (the backend walks a call
/// of more than kRouteMaxRows rows in groups of route_group()'s size and asks per group).  `on` is the
/// SAGUARO_GLM_MMVQ switch's value (the backend reads it; =0 forces the per-row kernel), `cc`
/// the card's compute capability (0 off CUDA - the HIP build has no IL kernel, glimmer_linear.cu's
/// device_cc), `rows` the call's (or the group's) row count, `n_in` / `n_out` the shape.  n_in must
/// also be a multiple of the type's block (the library's min_n_in: 256 / 64 / 32) for native MMVQ's own
/// shape check - a shape that fails it keeps the per-row kernel rather than throwing.
///
/// The gates - the switch, the type, the block alignment - do not depend on the row count, so a call
/// that routes at all routes in every group: only the ANSWER changes with the rows (1..4 may take the
/// interleaved kernel; 5..kRouteMaxGroupRows has no cell in this lane's tables and takes native_mmvq's
/// multi-column kernels).
enum Route : int { kOldKernel = 0, kMmvq = 1, kMmvqIl = 2, kMmvqTc = 3 };

/// `tc`: the caller can launch mmvq_tc (Glimmer's gemv_q); without it kMmvqTc is never the answer.
inline Route route(bool on, int cc, int type, int64_t rows, int64_t n_in, int64_t n_out, bool tc = false) {
    if (!on) return kOldKernel;
    if (rows < 1) return kOldKernel;
    if (!mmvq_type_covered(type)) return kOldKernel;
    int64_t be = 32;
    switch (type) {
        case 11: case 12: case 13: case 14: case 23: be = 256; break;
        case 42: be = 64; break;
        default: break;
    }
    if (n_in % be != 0) return kOldKernel;
    if (tc && tc_takes(cc, type, rows, n_in, n_out)) return kMmvqTc;
    if (rows >= 2 && rows <= kRouteMaxRows && rows_for(cc, type, (int) rows, n_out) != 0) return kMmvqIl;
    return kMmvq;
}

}  // namespace maya::kernels::glm_mmvq