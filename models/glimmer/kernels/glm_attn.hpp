// models/glimmer/kernels/glm_attn.hpp - the family's attention-decode entries (GL0.3a): the steps the
// engine runs per decode step per layer on top of the shared kernels (maya::kernels, in
// include/saguaro/kernels/glimmer_attn.hpp).  The split of labour is DESIGN-glimmer-shared.md's: the QK
// RMS-norm, the split-K decode's policy and the output gate are SHARED (the family routes to them);
// this family's are the RoPE (glm_rope.hpp - the local layers' only), the stores and their view
// resolution (glm_store.hpp - the ring for the local layers, the VRAM-window + host-tier view for the
// global ones) and the trained K/V format (glm_kv_fmt.hpp - Meta's INT4-g32, appended through the
// same two-span views the shared decode reads).
//
// Two entry shapes, same arithmetic:
//   * the steps on their own (glm_rope_step, glm_ring_append, glm_global_append, glm_kv_decode_splitk)
//     - what the golden-parity tests drive, seam by seam, against tools/glimmer's goldens;
//   * the fused step (glm_attn_decode_step): norm -> RoPE (local) -> append -> decode -> gate in one
//     call per layer per step, what the engine runs (GL1 wires it into the decode loop).
//
// Numerics: the CPU twin (models/glimmer/kernels/glm_attn_cpu.cpp) mirrors tools/glimmer/ref.py's order
// and is what the goldens hold; the CUDA/HIP backend (glm_attn.cu - ONE source, the tree's
// nemochonk/hy4 pattern) runs the house's per-backend reductions and the same split-K policy.  The
// record BITS are shared: the INT4 / INT8 quantisers are MAYA_HD (glm_kv_fmt.hpp,
// maya::kernels::glm_int8_quant_value), so an append writes the same bytes on every backend and the
// dequant - and the decode - see the same values.
#pragma once

#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "glimmer/kernels/glm_rope.hpp"
#include "glimmer/kernels/glm_store.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_prefill.hpp"

#include <cstdint>

namespace glimmer::kernels {

/// The RoPE step: in-place rotation of x [rows][heads][head_dim] at each row's position (the local
/// layers' q and k, post QK-norm; consecutive pairs, full head_dim, ref.py's order).  `pos` is [rows];
/// rope_base the layer's freq_base (ts is computed host-side, glm_rope_theta_scale, and walked in f32).
void glm_rope_step(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base,
                   void* stream);

/// The ring append: write k (post-norm, post-RoPE) and v (raw) at each row's position, quantised to
/// the store's format.  k / v are [rows][n_kv * head_dim] f32; stores / pos are per row.  `plan` /
/// `plan_host` are the [rows] resolved-destination staging (the device backend fills plan_host and
/// copies it to plan; the CPU backend resolves inline and ignores both - pass the same array twice,
/// or null on a CPU-only build).
void glm_ring_append(const float* k, const float* v, const GlmRingStore* stores, const int64_t* pos,
                     const maya::kernels::GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host,
                     void* stream);

/// The global append: same into the global stores' regions (glm_global_plan's slot / region; a
/// position with no room is a host-side error - the tier machinery, GL1.3, parks before the window
/// fills).
void glm_global_append(const float* k, const float* v, const GlmGlobalStore* stores, const int64_t* pos,
                       const maya::kernels::GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host,
                       void* stream);

/// The INT4-g32 split-K decode: the shared decode's contract (maya::kernels::glimmer_attn_decode_splitk)
/// over views in Meta's trained format - the family's loader into glimmer_decode_body.cuh's bodies.
void glm_int4_decode_splitk(const maya::kernels::GlmKvView* views, const float* q, float* out,
                            const maya::kernels::GlmAttnShapes& shapes, int64_t splits, float* partials,
                            void* stream);

/// The routing decode: fmt == kGlmKvInt4G32 -> glm_int4_decode_splitk; otherwise the shared kernel
/// (F32 / FP16 / INT8-g32).  One entry for the engine and the tests.
void glm_kv_decode_splitk(const maya::kernels::GlmKvView* views, const float* q, float* out,
                          const maya::kernels::GlmAttnShapes& shapes, int fmt, int64_t splits, float* partials,
                          void* stream);

/// The splits' partials (glimmer_splitk.hpp's layout) merged into out[rows][n_heads][head_dim].  CUDA / HIP only.
void glm_merge_partials(const float* partials, float* out, const maya::kernels::GlmAttnShapes& shapes, int64_t splits,
                        void* stream);

/// The INT4-g32 prefill tile: the shared prefill's contract (maya::kernels::glimmer_attn_prefill) over
/// views in Meta's trained format - the family's loader into glimmer_prefill_body.cuh's bodies.  The
/// mask is ref.py's (causal + is_masked_swa): `window` is the local layers' sliding window (> 0) and 0
/// for the global layers (causal only).
void glm_int4_prefill(const maya::kernels::GlmKvView* views, const float* q, float* out,
                      const maya::kernels::GlmPrefillShapes& shapes, int64_t base, int64_t window,
                      void* stream);

/// The routing prefill: fmt == kGlmKvInt4G32 -> glm_int4_prefill; otherwise the shared kernel (F32 /
/// FP16 / INT8-g32).  One entry for the engine and the tests, mirroring glm_kv_decode_splitk.
void glm_kv_prefill(const maya::kernels::GlmKvView* views, const float* q, float* out,
                    const maya::kernels::GlmPrefillShapes& shapes, int fmt, int64_t base, int64_t window,
                    void* stream);

/// The fused step's scratch (the caller's buffers - no allocation in the entries, the house's rule):
///
///   q_normed   [rows * n_heads * head_dim]  the normed (+ roped) q the decode reads
///   k_normed   [rows * n_kv * head_dim]     the normed (+ roped) k the append writes
///   views      [rows * n_kv]                the resolved views, BACKEND space (the decode reads them)
///   views_host [rows * n_kv]                host staging (the device backend fills it and copies it to
///                                           views; the CPU backend resolves straight into views and
///                                           ignores this - it may equal views)
///   plan       [rows]                       the append destinations, BACKEND space (same staging rule)
///   plan_host  [rows]                       the append staging (CPU backend ignores; may equal plan)
///   partials   glimmer_attn_partials_elems(rows, n_kv, splits, gqa, head_dim) floats
struct GlmStepBufs {
    float* q_normed = nullptr;
    float* k_normed = nullptr;
    maya::kernels::GlmKvView* views = nullptr;
    maya::kernels::GlmKvView* views_host = nullptr;
    GlmAppendPlan* plan = nullptr;
    GlmAppendPlan* plan_host = nullptr;
    float* partials = nullptr;
    /// Set: the positions, `views` and `plan` are already on the card, checked by their maker (glm_ring_plan /
    /// glm_global_plan and the views).  The step then reads no host memory and copies nothing: `pos`, the stores and
    /// the host staging may be null, `splits` must be given.  CUDA / HIP only.
    const int64_t* pos_card = nullptr;
};

/// The fused decode step, one layer, all rows: QK-norm (q and k, the shared kernel) -> RoPE (local
/// layers only) -> append (ring or global, at pos) -> split-K decode (the routing entry over the
/// resolved views) -> output gate (the shared kernel).
///
///   q, gate    [rows][n_heads * head_dim]      the step's projections (f32)
///   k, v       [rows][n_kv * head_dim]
///   q_norm_w, k_norm_w  [head_dim]             the layer's QK-norm weights
///   pos        [rows]                          each row's position (appended at, roped at)
///   is_local   the layer's flag: RoPE + the ring stores; else NoPE + the global stores
///   rope_base  the local layers' freq_base (ignored when !is_local)
///   eps        the QK-norm's epsilon
///   rings / globals  the [rows] store descriptors (the flag picks; every store's fmt must equal fmt).
///                    The step APPENDS at pos and then advances each global store's n to max(n, pos+1)
///                    (the decode loop's depth bookkeeping, in one place); the standalone appends never
///                    mutate their stores.
///   fmt        the stores' element format (kGlmKvInt4G32 for the trained global store)
///   splits     0 -> the policy (glimmer_attn_splits_for over the longest view); else [1, kGlmMaxSplits]
///   attn_out / gated_out  [rows][n_heads * head_dim]; sig_out (nullable) the sigmoid(gate) seam
void glm_attn_decode_step(const float* q, const float* k, const float* v, const float* gate,
                          const float* q_norm_w, const float* k_norm_w, const int64_t* pos, bool is_local,
                          float rope_base, float eps, const GlmRingStore* rings, GlmGlobalStore* globals,
                          const maya::kernels::GlmAttnShapes& shapes, int fmt, int64_t splits, GlmStepBufs& bufs,
                          float* attn_out, float* gated_out, float* sig_out, void* stream);

}  // namespace glimmer::kernels