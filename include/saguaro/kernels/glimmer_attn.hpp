// include/saguaro/kernels/glimmer_attn.hpp - the shared attention-decode kernels of the gated-attention dense
// families (GL0.3a; DESIGN-glimmer-shared.md's three shared GL0.3a rows): the QK RMS-norm, the sigmoid
// output gate, and the split-K decode over a K/V store view.  What is shared is the geometry - head_dim
// (exact for 128 and 256, portable for anything the warp path covers), the GQA ratio, the window and the
// rows dimension; the K/V element formats shared here are the ones no single family trained (F32 - the
// fixtures and the sm_60/61 pass - FP16 - the local ring's production store - and INT8 g32, one FP16 scale
// per (token, head, side), the Q3 setting's stand-in).  The INT4-g32 format a model was TRAINED in stays
// family-local (models/glimmer/kernels/glm_kv_fmt.hpp carries Meta's formula); the family's decode reads
// it through the same view and the same split-K policy (glimmer_splitk.hpp).
//
// The views: a decode step's keys for one (row, kv head) are positions [0, len) of that conversation's
// window - the store (the family's ring, or the global store's VRAM window + host-tier view) resolves them
// to at most TWO strided spans (a ring unwrap, or the host region then the VRAM region), and the kernel
// never sees a page table, a mask or a window: every position of the view is a valid key.  `stride` is
// the byte distance between consecutive positions of this (row, kv head); `base` points at position 0's
// element for this kv head.
//
// Numerics (the CPU twin is the reference the goldens hold; the device paths' reductions are per backend,
// as gdp.hpp's note says): scores are the f32 dot of q and k times scale = 1/sqrt(head_dim), the softmax
// statistics are the online-softmax (m, l, o) triples of glimmer_splitk.hpp, merged in split order; the
// QK-norm follows ggml-cpu's rms_norm order (a double sum of f32 squares, an f32 mean and scale, f32
// (x * scale) * w) and the gate ref.py's sigmoid (f64 inside, f32 out) - tools/glimmer/ref.py is the
// transcription both mirror, and the tiny goldens' bar is 1e-5.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"
#include "saguaro/kernels/glimmer_splitk.hpp"

#include <cstdint>

namespace maya::kernels {

/// The K/V element formats the shared kernels read.  The family's INT4-g32 (kGlmKvInt4G32 = 3, defined in
/// models/glimmer/kernels/glm_attn.hpp) extends this set for the family's own decode entry.
enum GlmKvFmt : int {
    kGlmKvF32 = 0,
    kGlmKvF16 = 1,
    kGlmKvInt8G32 = 2,
};

/// One span of a view: `count` positions from `base`, consecutive positions `stride` bytes apart.
struct GlmKvSpan {
    const void* base = nullptr;
    int64_t stride = 0;
    int64_t count = 0;
};

/// One (row, kv head)'s K and V: positions [0, len), span 0 first then span 1 (either span may be empty).
/// k[0].count == k[1].count == v[0].count == v[1].count == len is the callers' contract; len == 0 is an
/// error at the entry points (a decode step always has the position it just appended).
struct GlmKvView {
    GlmKvSpan k[2];
    GlmKvSpan v[2];
    int64_t len = 0;
};

/// Position p's record base within a two-span view: span 0 covers [0, k0.count), span 1 the rest (the
/// ring unwrap and the host-region-then-VRAM-region concatenation are both "span 0 then span 1").
MAYA_HD inline const void* glm_view_span_ptr(const GlmKvSpan& s0, const GlmKvSpan& s1, int64_t p) {
    return p < s0.count ? (const char*) s0.base + p * s0.stride
                        : (const char*) s1.base + (p - s0.count) * s1.stride;
}
MAYA_HD inline const void* glm_view_kptr(const GlmKvView& v, int64_t p) {
    return glm_view_span_ptr(v.k[0], v.k[1], p);
}
MAYA_HD inline const void* glm_view_vptr(const GlmKvView& v, int64_t p) {
    return glm_view_span_ptr(v.v[0], v.v[1], p);
}

/// The bytes one (token, kv head, side) record takes at head_dim: F32 4*hd, F16 2*hd, INT8 hd codes +
/// one FP16 scale (the plan's 6,760 B/token INT8 figure is 13 layers x 2 sides x 2 heads x (hd + 2)).
inline int64_t glm_kv_record_bytes(GlmKvFmt fmt, int64_t head_dim) {
    switch (fmt) {
        case kGlmKvF32: return 4 * head_dim;
        case kGlmKvF16: return 2 * head_dim;
        case kGlmKvInt8G32: return head_dim + 2;
    }
    return -1;
}

/// The INT8-g32 scale's FP16 bits' offset inside the record (the hd codes come first).
inline int64_t glm_kv_int8_scale_off(int64_t head_dim) { return head_dim; }

/// Meta's rounding, the activation formula's idiom (qat_quantization_spec.json, Apache-2.0): scale =
/// fp16(max(amax / 127.0, 2^-24)), q = rtne(x / scale).clamp(-127, 127), dequant = q * scale.  Symmetric,
/// one scale per record (the Q3 INT8 setting's geometry - the plan's byte figure).  MAYA_HD: the family's
/// append kernel (device) and the CPU reference both use these.
MAYA_HD inline void glm_int8_quant_value(float x, float scale, int8_t* code) {
    const float u = x / scale;
    float r = ::nearbyintf(u);   // round-to-nearest, ties-to-even in the default mode
    if (r > 127.0f) r = 127.0f;
    if (r < -127.0f) r = -127.0f;
    *code = (int8_t) r;
}
MAYA_HD inline float glm_int8_scale_from_amax(float amax) {
    float s = amax / 127.0f;
    if (s < 5.9604644775390625e-08f) s = 5.9604644775390625e-08f;   // 2^-24, exactly
    return f32_from_f16(f16_from_f32(s));
}
MAYA_HD inline float glm_int8_dequant_value(int8_t code, float scale) { return (float) code * scale; }

/// The record's element at dimension d, read per the format (the scale is the record's own for INT8).
MAYA_HD inline float glm_kv_load(const void* rec, GlmKvFmt fmt, int64_t head_dim, int64_t d) {
    switch (fmt) {
        case kGlmKvF32: return ((const float*) rec)[d];
        case kGlmKvF16: return f32_from_f16(((const uint16_t*) rec)[d]);
        case kGlmKvInt8G32: {
            const uint16_t bits = ((const uint16_t*) ((const uint8_t*) rec + head_dim))[0];
            return ((const int8_t*) rec)[d] * f32_from_f16(bits);
        }
    }
    return 0.0f;
}

/// The attention geometry of one decode step.  rows is the conversations dimension (PLAN-glimmer section
/// 4: every kernel takes it from day one); gqa = n_heads / n_kv is the family's 16 (32 Q : 2 K/V) for the
/// real model and 2 for the tiny fixture.
struct GlmAttnShapes {
    int64_t rows = 0;
    int64_t n_heads = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t gqa() const { return n_heads / n_kv; }
};

// Backend choice (kernel-names-143): the three entry points below are declared
// in `maya::kernels::cpu` and forwarded from here only when the translation
// unit links the CPU library alone (MAYA_KERNELS_CPU_IMPL from
// maya_kernels_cpu, with no MAYA_KERNELS_GPU_IMPL from maya_kernels or
// maya_kernels_metal).  The GPU backends declare them directly in
// maya::kernels, so the CPU and GPU implementations never share a symbol
// name and link order cannot pick one silently.
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif

/// The QK RMS-norm over `vecs` head_dim vectors (the rows dimension: vecs = rows * n_heads for Q,
/// rows * n_kv for K), in ggml-cpu's rms_norm order: a double sum of f32 squares, an f32 mean
/// (sum / n), an f32 scale = 1 / sqrt(mean + eps), and (x * scale) * w per element.  `w` is the layer's
/// head_dim-weight norm row (attn_q_norm.weight / attn_k_norm.weight); out may equal x (every element is
/// read before the warp that owns it writes it).
void glimmer_qk_rms_norm(const float* x, const float* w, float* out, int64_t vecs, int64_t head_dim,
                         float eps, void* stream);

/// The sigmoid output gate (the shared row): out = sigmoid(gate) * attn, element-wise over n =
/// rows * n_heads * head_dim values, the sigmoid in ref.py's order (f64 inside, f32 out: the device
/// backend uses expf and the golden bar absorbs it).  `sig_out` (nullable) receives sigmoid(gate) alone -
/// the golden's attn_gate_sig seam - and `out` receives the product that feeds o_proj (GL0.4 fuses the
/// product into o_proj's input quantisation).
void glimmer_out_gate(const float* attn, const float* gate, float* sig_out, float* out, int64_t n,
                      void* stream);

/// The split-K decode: for every (row, kv head) unit - views[row * n_kv + kv] - every q head of the
/// unit's GQA group attends over the view's positions, and out[row][kv * gqa + r] is the attention output
/// (pre-gate), the online-softmax statistics merged in split order (glimmer_splitk.hpp's contract).
///
///   views     [rows * n_kv] per-unit K/V views (the store's resolution; see the header note)
///   q         [rows][n_heads][head_dim] f32, post QK-norm and post RoPE (the caller's steps)
///   out       [rows][n_heads][head_dim] f32
///   fmt       the store's element format
///   splits    glimmer_attn_splits_for(len) per unit - the longest view decides the launch's count, the
///             shorter units' tails are empty ranges (inert in the merge); 1 is the single-pass decode
///   partials  glm_splitk_partials_elems(rows * n_kv, splits, gqa, head_dim) floats of scratch
void glimmer_attn_decode_splitk(const GlmKvView* views, const float* q, float* out,
                                const GlmAttnShapes& shapes, GlmKvFmt fmt, int64_t splits, float* partials,
                                void* stream);

#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu

inline void glimmer_qk_rms_norm(const float* x, const float* w, float* out, int64_t vecs, int64_t head_dim,
                                float eps, void* stream) {
    cpu::glimmer_qk_rms_norm(x, w, out, vecs, head_dim, eps, stream);
}
inline void glimmer_out_gate(const float* attn, const float* gate, float* sig_out, float* out, int64_t n,
                             void* stream) {
    cpu::glimmer_out_gate(attn, gate, sig_out, out, n, stream);
}
inline void glimmer_attn_decode_splitk(const GlmKvView* views, const float* q, float* out,
                                       const GlmAttnShapes& shapes, GlmKvFmt fmt, int64_t splits,
                                       float* partials, void* stream) {
    cpu::glimmer_attn_decode_splitk(views, q, out, shapes, fmt, splits, partials, stream);
}
#endif

/// The partials buffer's float count for a launch (the host-side sizing helper).
inline int64_t glimmer_attn_partials_elems(int64_t rows, int64_t n_kv, int64_t splits, int64_t gqa,
                                           int64_t head_dim) {
    return glm_splitk_partials_elems(rows * n_kv, splits, gqa, head_dim);
}

}  // namespace maya::kernels