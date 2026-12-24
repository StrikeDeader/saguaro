// models/glimmer/kernels/glm_tp.hpp - the family's tensor-parallel split (GL0.6, Q7): one layer's
// weights cut over a TP group of 2 or 4 cards, and the group's all-reduce.  The split is the plan's
// (ref/PLAN-glimmer.md §4's GL0.6 row): column-split q / gate / k / v and the FFN gate / up, row-split
// o / down, two all-reduces a layer (after o_proj, after ffn_down).  TP2 gives each card one K/V head;
// TP4 gives each card 8 Q heads with each K/V head on 2 cards (its K/V stored on both) - a K/V head is
// NEVER cut, only replicated whole, so nothing here assumes llama.cpp's shared-head layout (the #28777
// split assert this family's TP must not repeat, ref/PLAN-glimmer.md §8).  The head's vocab split
// (GL0.5) and the drafter (GL0.7) take their row ranges from the same group (glm_tp_vocab_rows).
//
// The Comm behind this is glm_tp_comm.hpp (family-local PeerComm / HostBounce behind the runtime's
// exec::Comm); the sums are the two entries below - one body (glm_tp_sum.inc) both backends run, the
// order fixed in member order so every member lands the same bits (ik2's --tp invariant).
//
// Divisibility: n_heads % tp == 0 (Q heads cut whole), tp % n_kv_heads == 0 (each K/V head whole on
// cards_per_kv = tp / n_kv_heads cards), n_ff % tp == 0.  Glimmer's 30B passes all three at TP2 and
// TP4 (32 Q / 2 KV / 19,968 FFN); the FFN cut at TP4 (4,992 rows) crosses a Q4_K 256-super-block, so
// a quantised weight's re-block at that cut is the loader's (GL0.2) job, ik2's re-blocked-rows
// precedent - this header's arithmetic is over logical rows and columns only.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstddef>

namespace glimmer::kernels {

/// The largest TP group (ik2's kTpMax's bound; the Comm's by-value partials array is sized to it).
constexpr int64_t kGlmTpMax = 8;

/// The model's geometry the split reads (Glimmer 30B: 32 Q / 2 KV heads of 128, n_embd 6,656, n_ff
/// 19,968; the tiny fixture: 2 / 1 of 64, 128, 256).
struct GlmTpGeom {
    int64_t n_heads = 0;
    int64_t n_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
};

/// One member's cut of one layer.  The column splits are row ranges of the (n_out, n_in) row-major
/// projections; the row splits (o, down) are column ranges of theirs.  q and the attention output
/// gate carry the same rows (the gate is per q dimension), so q0 / q_n serves both.
struct GlmTpPlan {
    int64_t tp = 0;
    int64_t rank = 0;
    // attention: q / gate rows [q0, q0 + q_n) of n_heads * head_dim; the member's Q heads
    int64_t q0 = 0;
    int64_t q_n = 0;
    int64_t heads_local = 0;   // n_heads / tp, contiguous from q0 / head_dim
    // k / v: the member's K/V head - one WHOLE head (head_dim rows), replicated over cards_per_kv
    // cards when tp > n_kv_heads (TP4: heads 0 and 1 each on 2 cards; TP2: one head a card)
    int64_t kv_head = 0;       // the global K/V head index
    int64_t cards_per_kv = 0;  // tp / n_kv_heads
    int64_t kv0 = 0;           // k / v rows [kv0, kv0 + kv_n) of n_kv_heads * head_dim
    int64_t kv_n = 0;          // == head_dim
    // o_proj (row split): its input columns are the member's q rows - [q0, q0 + q_n)
    // FFN: gate / up rows [f0, f0 + f_n) of n_ff; ffn_down's input columns the same range
    int64_t f0 = 0;
    int64_t f_n = 0;
};

/// The head's vocab split (GL0.5) and the drafter's (GL0.7): contiguous rows [v0, v0 + v_n) of the
/// (vocab, n) projection, vocab % tp == 0 (the 30B's 202,048 passes at TP2 and TP4).  False otherwise.
MAYA_HD inline bool glm_tp_vocab_rows(int64_t vocab, int64_t tp, int64_t rank, int64_t* v0, int64_t* v_n) {
    if (v0 == nullptr || v_n == nullptr) return false;
    if (tp < 1 || tp > kGlmTpMax || rank < 0 || rank >= tp || vocab <= 0 || vocab % tp != 0) return false;
    *v0 = rank * (vocab / tp);
    *v_n = vocab / tp;
    return true;
}

namespace tp_detail {

MAYA_HD inline bool plan_ok(const GlmTpGeom& g, int64_t tp, int64_t rank) {
    if (tp < 1 || tp > kGlmTpMax || rank < 0 || rank >= tp) return false;
    if (g.n_heads <= 0 || g.n_kv_heads <= 0 || g.head_dim <= 0 || g.n_embd <= 0 || g.n_ff <= 0) return false;
    if (g.n_kv_heads > g.n_heads) return false;
    if (g.n_heads % tp != 0 || tp % g.n_kv_heads != 0 || g.n_ff % tp != 0) return false;
    return true;
}

}  // namespace tp_detail

/// The member's plan, or false when the cut is not whole: rank outside [0, tp), tp outside [1,
/// kGlmTpMax], a zero / negative geometry field, n_heads % tp, tp % n_kv_heads or n_ff % tp nonzero,
/// or n_kv_heads > n_heads (the GQA order the attention assumes).  The caller reports the refusal
/// (PLAT-5); nothing here throws.
MAYA_HD inline bool glm_tp_plan(const GlmTpGeom& g, int64_t tp, int64_t rank, GlmTpPlan* out) {
    if (out == nullptr || !tp_detail::plan_ok(g, tp, rank)) return false;
    GlmTpPlan& p = *out;
    p.tp = tp;
    p.rank = rank;
    p.heads_local = g.n_heads / tp;
    p.q_n = p.heads_local * g.head_dim;
    p.q0 = rank * p.q_n;
    p.cards_per_kv = tp / g.n_kv_heads;
    p.kv_head = rank / p.cards_per_kv;   // whole heads, replicated over the cards that share them
    p.kv0 = p.kv_head * g.head_dim;
    p.kv_n = g.head_dim;
    p.f_n = g.n_ff / tp;
    p.f0 = rank * p.f_n;
    return true;
}

/// One member's share of a column-split (n_out, n_in) row-major weight: rows [row0, row0 + n_rows),
/// contiguous - a plain block copy for every type whose rows are whole (F32 / F16 here; a quantised
/// type's super-block cut is the loader's).  out is n_rows * n_in elements.
MAYA_HD inline void glm_tp_split_rows_f32(const float* w, int64_t n_in, int64_t row0, int64_t n_rows, float* out) {
    for (int64_t r = 0; r < n_rows; ++r)
        for (int64_t c = 0; c < n_in; ++c) out[r * n_in + c] = w[(row0 + r) * n_in + c];
}
MAYA_HD inline void glm_tp_split_rows_f16(const uint16_t* w, int64_t n_in, int64_t row0, int64_t n_rows, uint16_t* out) {
    for (int64_t r = 0; r < n_rows; ++r)
        for (int64_t c = 0; c < n_in; ++c) out[r * n_in + c] = w[(row0 + r) * n_in + c];
}

/// One member's share of a row-split (n_out, n_in) row-major weight (o_proj, ffn_down): columns
/// [col0, col0 + n_cols) of every row - a strided gather, n_out * n_cols elements out.
MAYA_HD inline void glm_tp_split_cols_f32(const float* w, int64_t n_in, int64_t n_out, int64_t col0, int64_t n_cols,
                                   float* out) {
    for (int64_t r = 0; r < n_out; ++r)
        for (int64_t c = 0; c < n_cols; ++c) out[r * n_cols + c] = w[r * n_in + col0 + c];
}
MAYA_HD inline void glm_tp_split_cols_f16(const uint16_t* w, int64_t n_in, int64_t n_out, int64_t col0, int64_t n_cols,
                                   uint16_t* out) {
    for (int64_t r = 0; r < n_out; ++r)
        for (int64_t c = 0; c < n_cols; ++c) out[r * n_cols + c] = w[r * n_in + col0 + c];
}

// ---- the group's sum ------------------------------------------------------------------------------------

/// The members' partials, by value (ik2's TpParts shape: the device kernels take the array with the
/// launch, so no device-side pointer array is needed at a group of at most kGlmTpMax).
struct GlmTpPartsF32 {
    const float* p[kGlmTpMax];
};
struct GlmTpPartsF16 {
    const uint16_t* p[kGlmTpMax];
};

/// The group's all-reduce sum over `nm` members' partials of `n` values, in member order - the order
/// fixed, so every member lands the same bits (the replicated parts stay identical).  F32: the F32
/// sequential add (ik2's tp_sum4_kernel's order).  F16: DS4's host-mapped all-reduce's arithmetic bit
/// for bit (src/ds4/ds4_host_ar.cpp's ar_host_sum: each partial to F32 exactly, the adds in member
/// order, the clamp with NaN to -65504, round-to-nearest-even to FP16).  `out` may be partials p[rank]
/// (the in-place form the Comm runs).  Both backends run glm_tp_sum.inc's one body.
void glm_tp_sum_f32(const GlmTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream);
void glm_tp_sum_f16(const GlmTpPartsF16& parts, int64_t nm, uint16_t* out, int64_t n, void* stream);

}  // namespace glimmer::kernels