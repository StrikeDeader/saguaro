// include/saguaro_qfn/kernels/qsa_pattn.hpp - SAGUARO_PATTN_SM60: the prompt path's QSA attention on sm_6x, bit for bit
// what prefill.cpp gets today from qsa_decode_attn_batch (attn_chunk_kernel_pre75<1, 2> + attn_merge_kernel or
// attn_merge_v2_kernel, 32 queries a call) with int8 K/V.
//
// On sm_6x qsa_prompt_attn_batch returns false (no tensor cores) and the prompt reads every QSA layer's attention
// through the decode kernels: one CTA per (64-cell chunk, KV head, query), the partials of all 33 chunks written to
// scratch (817 KB a query) and merged by a second kernel.  The kernels here keep every operation of that path in its
// order - each lane's 8-dimension products, warp_sum's tree over the 32 lanes, the chunk softmax (warp_max / __expf /
// warp_sum pairs), the ascending fmaf value fold, the merge's chunk order (fmaxf, __expf(m - M), fmaf(l, w, L),
// fmaf(acc, w, acc), acc / L) - and change only where operands live and which thread does what:
//   - ps_score_x_kernel, one CTA per (chunk, KV head, query): q in registers (loaded once in a per-lane slot order),
//     the chunk's K staged with 16-byte loads, two cells at a time through one reduce-scatter whose 24 sums are
//     warp_sum's tree without reduce12's selects; writes the chunk's probabilities, rows, m and l to the scratch;
//   - ps_value_d4_kernel, one CTA per (KV head, query): four dims x 12 heads a thread, V four bytes a load, the chunks
//     in ascending order, each merged into the output as the merge kernel does (no partial accumulators, no merge
//     kernel).
// The caller's attention scratch holds the blocks of ~100 queries; a prompt chunk runs in batches of that size.
//
// On by default on sm_60 / sm_61 (core/nv_defaults.cpp; SAGUARO_PATTN_SM60=0 turns it off), and compiled only in the
// CUDA build with SAGUARO_PRE75_BUILD (every other build links stubs that answer false, so the usual attention runs).
//
// The setting sm61_pattn_scores, "dp2a" or "dp4a" ("exact" by default; sm_61, Qwen4-35B-A3B's shape) scores with an integer query instead:
// dp4a or dp2a on the int8 keys, one int-to-float conversion per 64 values.  The softmax and the value kernel stay.  It
// is NOT bit for bit the decode path's output (docs/SETTINGS.md has the measured differences).
#pragma once

#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// SAGUARO_PATTN_SM60: 1 on (the sm_6x default, set by nv_defaults), 0 off (and in a build without the sm_6x kernels).
int pattn_mode();

/// qsa_decode_attn_batch for all `n_q` queries of a prompt chunk in one call (int8 K/V, sm_6x, pre-sm_75 build).
/// `scratch` / `scratch_floats`: the caller's attention scratch (prefill.cpp: attn_batch x qsa_decode_attn_scratch_floats).
/// False: not applicable or a launch failed (nothing the caller can rely on was written; it runs the usual loop).
bool qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                     const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                     void* stream);

/// The same without the compute-capability test, for src/kernels/qsa_pattn_parity.cpp (it runs the kernels on any card
/// to compare them with the decode kernels' output). False in a build without the sm_6x kernels.
bool qsa_pattn_batch_any_arch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                              int64_t n_q, void* stream);

/// The same with ps_score_int_kernel, whatever the switch says: `bits` 8 (dp4a) or 16 (dp2a).  For the tests; compute
/// capability 6.1 and newer, Qwen4-35B-A3B's shape, else false.
bool qsa_pattn_batch_int(int bits, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                         void* stream);

}  // namespace strata::kernels
