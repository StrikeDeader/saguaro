// include/saguaro/kernels/glimmer_prefill.hpp - the shared attention-PREFILL kernels of the gated-attention
// dense families (GL0.3b; DESIGN-glimmer-shared.md's "global K/V store: split-K decode + prefill tiles"
// shared row).  What GL0.3a built is the decode: ONE query position over a conversation's whole window.
// Prefill is the other half: a CHUNK of query positions at once, each attending causally over the keys up
// to its own position - and, on the local (sliding-window) layers, only over the last `window` of them.
// The kernel is the flash-attention tile the plan names (the local layers' 2,048 window mask over the
// prompt scratch + the conversation's ring; the global layers' INT4-g32 / INT8 K/V), and it reads the SAME
// two-span views and the SAME element formats as the decode (glimmer_attn.hpp): the store the chunk's K/V
// was appended to (the same quantise as decode writes) resolves to the views this kernel reads.
//
// The mask is ref.py's - our transcription of llama.cpp 3cf03257's muse-glimmer graph (the goldens hold
// it): a key at position k is valid for a query at position p iff k <= p (causal, every layer) and, on the
// local layers only, p - k < window (llama_hparams::is_masked_swa).  The global layers are NoPE and carry
// no window (window == 0 here means causal-only).  A query always sees at least its own position (k == p
// is causal and p - p == 0 < window), so a prefill row is never empty - the decode's empty-view refusal
// has no prefill twin.
//
// The views: a prefill call's keys for one (row, kv head) are positions [0, len) of that conversation's
// store, the store resolving them to at most TWO strided spans exactly as the decode's do (glimmer_attn.hpp's
// contract); `base` is the chunk's first ABSOLUTE position, so the chunk's queries sit at view positions
// [base, base + chunk) and every view must cover [0, base + chunk) (the chunk's K/V appended before the
// call).  The view's position 0 is absolute position 0 - the ring's unwrap and the host-tier-then-VRAM
// concatenation both resolve to span 0 then span 1 over [0, n), as GL0.3a's glm_store.hpp does.
//
// Numerics: the CPU twin (src/kernels/cpu/glimmer_prefill.cpp) is the reference the goldens hold, in
// ref.py's order - the score is the f64 dot of the f32 q and the record's value times the f32 scale, the
// softmax the f64 online-softmax statistics (m, l, o) of glimmer_splitk.hpp's contract refined per query
// row, rounded to f32 into the output; the device paths' reductions are per backend, as gdp.hpp's note
// says.  head_dim a multiple of 32 in [32, 256], as the decode's.
#pragma once

#include "saguaro/kernels/glimmer_attn.hpp"

#include <cstdint>

namespace maya::kernels {

/// The prefill geometry of one call: `rows` conversations, each prefilling `chunk` query positions in one
/// call.  n_heads / n_kv / head_dim and the gqa() ratio follow GlmAttnShapes' contract (the family's 16 =
/// 32 Q : 2 K/V for the real model, 2 for the tiny fixture); `chunk` is the prompt chunk's query count.
struct GlmPrefillShapes {
    int64_t rows = 0;
    int64_t n_heads = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t chunk = 0;
    int64_t gqa() const { return n_heads / n_kv; }
};

/// The first valid key for a query at absolute position p under the sliding window:
/// window > 0 ? max(0, p - window + 1) : 0 (the global layers' causal-only case).  The query's valid
/// range is [k_lo, p], which always contains p - a prefill query is never empty.  MAYA_HD: the CPU
/// twin, the family's INT4 twin and the device bodies all compute the same range.
MAYA_HD inline int64_t glm_prefill_klo(int64_t p, int64_t window) {
    if (window <= 0) return 0;
    const int64_t lo = p - window + 1;
    return lo > 0 ? lo : 0;
}

/// The prefill tile: for every (row, kv head) unit - views[row * n_kv + kv] - and every query position
/// t in [0, chunk) (absolute position base + t), every q head of the unit's GQA group attends causally
/// over the view's positions through the sliding-window mask, and out[row][t][kv * gqa + r] is the
/// attention output (pre-gate, the caller's gate step - the shared glimmer_out_gate).
///
///   views     [rows * n_kv] per-unit K/V views over [0, len), len >= base + chunk (the chunk's K/V
///             appended before the call, the same quantise as decode writes; the store's resolution)
///   q         [rows][chunk][n_heads][head_dim] f32, post QK-norm and post RoPE (the caller's steps)
///   out       [rows][chunk][n_heads][head_dim] f32
///   fmt       the store's element format (the shared F32 / FP16 / INT8-g32; the family's INT4-g32 goes
///             through its own routing entry, glm_kv_prefill)
///   base      the chunk's first absolute position (the queries sit at view positions [base, base + chunk))
///   window    the local layers' sliding window (> 0: a query at p sees keys [p - window + 1, p]); 0 for
///             the global layers (causal only: a query at p sees keys [0, p])
// Backend choice (kernel-names-143): as glimmer_attn.hpp - the CPU backend's
// entry point lives in maya::kernels::cpu and is forwarded from here only
// when the translation unit links the CPU library alone.
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif
void glimmer_attn_prefill(const GlmKvView* views, const float* q, float* out, const GlmPrefillShapes& shapes,
                          GlmKvFmt fmt, int64_t base, int64_t window, void* stream);
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu

inline void glimmer_attn_prefill(const GlmKvView* views, const float* q, float* out,
                                 const GlmPrefillShapes& shapes, GlmKvFmt fmt, int64_t base, int64_t window,
                                 void* stream) {
    cpu::glimmer_attn_prefill(views, q, out, shapes, fmt, base, window, stream);
}
#endif

}  // namespace maya::kernels