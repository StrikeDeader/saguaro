// src/kernels/metal/glimmer_attn.cpp - glimmer_attn.hpp's entries on Metal: the QK-norm, the output gate and the split-K
// decode.  Same names, arguments, formats and split policy as src/kernels/cuda/glimmer_attn.cu.
#include "glimmer_attn_decode.hpp"
#include "launch.hpp"

#include <cmath>

namespace maya::kernels {
namespace {
const char* const kSource =
#include "glimmer_attn_msl.inc"
    ;
constexpr const char* kLib = "glimmer_attn";

// The MSL structs' layouts.
struct NormArgs { const float* x; const float* w; float* out; uint32_t vecs, hd; float eps; };
struct GateArgs { const float* attn; const float* gate; float* sig; float* out; uint32_t n; };
struct DecodeArgs {
    const GlmKvView* views; const float* q; float* partials; float* out;
    uint32_t n_heads, n_kv, hd, gqa, splits; float scale;
};
static_assert(sizeof(GlmKvSpan) == 24 && sizeof(GlmKvView) == 104);
}  // namespace

void glimmer_qk_rms_norm(const float* x, const float* w, float* out, int64_t vecs, int64_t head_dim, float eps, void* stream) {
    if (vecs <= 0) return;
    if (!x || !w || !out || head_dim < 32 || head_dim > 256 || head_dim % 32 != 0 || !std::isfinite(eps) || eps < 0.0f)
        throw std::invalid_argument("glimmer_qk_rms_norm: needs non-null buffers, head_dim a multiple of 32 in [32, 256] and a finite eps");
    metal::launch(kLib, kSource, "qk_norm", NormArgs{x, w, out, (uint32_t) vecs, (uint32_t) head_dim, eps},
                  {(uint32_t) ((vecs + 3) / 4)}, 128, stream);
    metal::sync("glimmer_qk_rms_norm", stream);
}

void glimmer_out_gate(const float* attn, const float* gate, float* sig_out, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!attn || !gate || !out || (sig_out && (sig_out == attn || sig_out == gate)) || out == attn || out == gate)
        throw std::invalid_argument("glimmer_out_gate: needs distinct non-null buffers (sig_out may be null)");
    metal::launch(kLib, kSource, "out_gate", GateArgs{attn, gate, sig_out, out, (uint32_t) n}, {(uint32_t) ((n + 255) / 256)}, 256, stream);
    metal::sync("glimmer_out_gate", stream);
}

void metal::need_views(const GlmKvView* views, int64_t units, int64_t rec) {
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < 1 || v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer attention: a view is empty or its spans do not tile its len");
        for (const GlmKvSpan* s : {&v.k[0], &v.k[1], &v.v[0], &v.v[1]})
            if (s->count > 0 && (!s->base || s->stride < rec))
                throw std::invalid_argument("glimmer attention: a view span is null or its stride is under one record");
    }
}

void metal::decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& s, int fmt, int64_t rec,
                          int64_t splits, float* partials, void* stream) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 || s.head_dim > 256 ||
        (s.head_dim & (s.head_dim - 1)) != 0 || s.gqa() > 64)
        throw std::invalid_argument("glimmer attention: Metal needs rows >= 1, n_heads a multiple of n_kv (at most 64 times) and "
                                    "head_dim 32, 64, 128 or 256");
    if (!views || !q || !out || !partials || splits < 1 || splits > kGlmMaxSplits)
        throw std::invalid_argument("glimmer attention: null views, q, out or partials, or splits outside [1, kGlmMaxSplits]");
    const int64_t units = s.rows * s.n_kv;
    const GlmKvView* gv = gpu_view(views);
    if (!gv) throw std::invalid_argument("glimmer attention: the views are in memory the GPU cannot read");
    if (gv != views) need_views(views, units, rec);   // (device views were checked in their staging)
    const DecodeArgs a{gv, q, partials, out, (uint32_t) s.n_heads, (uint32_t) s.n_kv, (uint32_t) s.head_dim, (uint32_t) s.gqa(),
                       (uint32_t) splits, (float) (1.0 / std::sqrt((double) s.head_dim))};
    launch(kLib, kSource, "decode_f" + std::to_string(fmt) + "_d" + std::to_string(s.head_dim / 32), a,
           {(uint32_t) units, (uint32_t) splits}, (uint32_t) ((s.gqa() + 3) / 4 * 32), stream);
    merge_splitk(partials, out, s, splits, stream);
}

void metal::merge_splitk(float* partials, float* out, const GlmAttnShapes& s, int64_t splits, void* stream) {
    const DecodeArgs a{nullptr, nullptr, partials, out, (uint32_t) s.n_heads, (uint32_t) s.n_kv, (uint32_t) s.head_dim, (uint32_t) s.gqa(),
                       (uint32_t) splits, 0.0f};
    launch(kLib, kSource, "merge", a, {(uint32_t) (s.rows * s.n_kv), (uint32_t) s.gqa()}, 32, stream);
    sync("glimmer attention decode", stream);
}

void glimmer_attn_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes, GlmKvFmt fmt,
                                int64_t splits, float* partials, void* stream) {
    metal::decode_splitk(views, q, out, shapes, fmt, glm_kv_record_bytes(fmt, shapes.head_dim), splits, partials, stream);
}

}  // namespace maya::kernels
