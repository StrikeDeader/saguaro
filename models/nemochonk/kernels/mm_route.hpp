// models/nemochonk/kernels/mm_route.hpp - the NemoChonk dense route onto the native MMVQ family
// (PLAN-nc-ud-fast-routes.md).  Pure header - no CUDA, no env: the decision model/nc_ops_gpu.cu's
// matmul / matmul_multi take and the CPU test that pins it (tests/mm_route_test.cpp) are the same
// function, the glm_mmvq.hpp contract.  The decision itself is NOT written twice: it is
// include/saguaro/kernels/glm_mmvq.hpp's route() / route_group() / rows_for() (the gl-fast-routes merge -
// the plan's base line: "its route helpers are to be reused, not written twice"), and this header adds
// the family's own gate over it and nothing else.
//
// The route.  The UD files' dense rows (unsloth's UD-Q2_K_XL / UD-Q3_K_XL: Q5_K / Q6_K; the head and
// the small parts BF16 / F32) have no kernel on the card dense path today - kernels/mm.cu reads
// F32 / BF16 / Q8_0 only (mm.hpp's MmWeight), so the bind refuses the K-quants by name ("no dense
// matmul on this backend").  The tree's measured bandwidth-bound family is native_mmvq
// (include/saguaro/kernels/native_mmvq.hpp - the pinned llama.cpp 3cf03257 kernels, which read Q4_K /
// Q5_K / Q6_K's GGUF blocks unmodified) plus its interleaved (IL) variant - the family QFN's decode
// runs (the reference call shape: engines/qfn/src/core/layer.cpp:211-213 for one column,
// engines/qfn/src/core/verify.cpp:1784-1804's quant_in and :1812-1826's mm lambda for a multi-row
// window: quantise once, then native_mmvq, or native_q8_1_interleave + native_mmvq_il where the
// rows-a-warp table says the interleaved kernel takes the shape; the wide window's column groups of 8
// are the same file's mmvq_columns :1386-1395, kVerifyMaxT = 8 at
// engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:22).  This header decides, per call, whether a
// dense matmul takes the native family; the backend (nc_ops_gpu.cu) is the wiring - the switch, the
// card's compute capability, the q8_1 image's scratch - and the launches the route's answer names.
//
// The switch.  NEMOCHONK_MMVQ (nc_ops_gpu.cu's mmvq_on, read once per process): unset or =0 keeps
// today's path byte for byte - the K-quants refused at bind as today, the Q8_0 / F32 / BF16 rows on
// the family's own kernels exactly as today.  Any other value routes.  One new switch: none of the
// family's existing ones fits (NEMOCHONK_MMVQ_IL is the family kernels' rows-a-warp table,
// kernels/mm_il_table.hpp; NEMOCHONK_MMQ is the Q8_0 prompt-chunk int8 tensor-core route,
// nc_ops_gpu.cu's mmq_prepare) - the plan's "behind the existing NemoChonk switch if one fits, else
// one new switch, default OFF until measured".  The shape is gl-fast-routes' glm_mmvq_on's
// (src/kernels/cuda/glimmer_linear.cu): off when unset or =0.
//
// The types.  The family's acceptance set is the K-quants native_mmvq reads that this family's load
// path carries - ggml 12 / 13 / 14 (Q4_K / Q5_K / Q6_K), the set nc-dense-k-types accepted on its
// stack (the UD files' dense parts are Q5_K / Q6_K; Q4_K rides the same acceptance, per-type not
// per-name).  IQ4_XS (23) and Q3_K (11) stay the named seam nc-dense-k-types left (UD-IQ2_XXS's one
// IQ4_XS layer refuses by name; no offered file carries a Q3_K dense row).  The element types (F32 0,
// BF16 30) are not here and cannot be: native_mmvq reads no element type - glm_mmvq.hpp's whole
// fallback list - and gl-fast-routes left them on the family's kernels for the same reason (its
// open question 3: routing them would mean quantising the activation first, which changes the
// non-quant path's bits).  Q8_0 (8) is not here either: the family's own Q8_0 dense path (kernels/
// mm.cu's GEMV under kernels/mm_il_table.hpp's table, the MMQ prompt route) is the measured 22 tok/s
// MXFP4 file's path and stays untouched.
//
// The window and the groups.  Every positive row count routes - the decode step's rows, the verify
// window's, the reads' (glm_mmvq.hpp's window, widened by gl-fast-routes step 1: a call past
// kRouteMaxRows = 4 runs in ROW GROUPS of route_group()'s size, kRouteMaxGroupRows = 8, the native
// family's own column ceiling, native_mmvq.hpp:15-16 and QFN's mmvq_columns' group) - each group's
// own route() answer.  The gates (the switch, the type, n_in's block alignment - 256 for the K-quants)
// do not depend on the row count, so a call that routes at all routes in every group; only the ANSWER
// changes with the rows (1..4 may take the interleaved kernel where the card's table has a cell;
// 5..8 and a group's remainder take native_mmvq's multi-column kernels).
//
// The tables (docs/MMVQ_IL_TABLE.md's rule: a cell is a card-measured fact, and every cell is bitwise
// native_mmvq's output - a table is only speed).  glm_mmvq.hpp's kIlRows_75 / kIlRows_61 carry Q5_K
// (13) and Q6_K (14) cells for the sm_75 and sm_61 series (QFN's measured cells, transcribed); Q8_0
// never takes a row and every other compute capability reads 0 - native_mmvq's kernels - until a
// measured table is carried.  The HIP build has no IL kernel (native_mmvq.hpp's note, QFN's own
// rule): the backend passes cc 0 there and the route answers native_mmvq's multi-column kernels -
// the same call QFN's HIP build runs.
#pragma once

#include "saguaro/kernels/glm_mmvq.hpp"

#include <cstdint>

namespace nemochonk::kernels::mm_route {

// The family's acceptance set for the card dense path: the K-quants native_mmvq reads whose GGUF
// blocks the family's load path uploads unmodified (moe_types.hpp's row_bytes covers all three).
// Pure, so the CPU test pins the set without a card.
inline bool accepted(uint32_t type) noexcept { return type == 12 || type == 13 || type == 14; }

// The route's answer for one dense matmul call - or for one ROW GROUP of a wider call (the backend
// walks a call of more than kRouteMaxRows rows in groups of glm_mmvq::route_group()'s size and asks
// per group).  `on` is the NEMOCHONK_MMVQ switch's value (the backend reads it; unset or =0 forces
// today's path), `cc` the card's compute capability (0 on HIP - the IL kernels are CUDA-only),
// `rows` the call's (or the group's) row count, `n_in` / `n_out` the shape.  The family's gate (the
// acceptance set) over glm_mmvq::route's decision (the switch, the type coverage, n_in's block
// alignment, the rows-a-warp tables) - the decision itself is glm_mmvq.hpp's, not written twice.
inline maya::kernels::glm_mmvq::Route route(bool on, int cc, uint32_t type, int64_t rows, int64_t n_in,
                                            int64_t n_out) noexcept {
    if (!on || !accepted(type)) return maya::kernels::glm_mmvq::kOldKernel;
    return maya::kernels::glm_mmvq::route(true, cc, static_cast<int>(type), rows, n_in, n_out);
}

}  // namespace nemochonk::kernels::mm_route