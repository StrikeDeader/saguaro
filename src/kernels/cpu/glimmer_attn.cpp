// src/kernels/cpu/glimmer_attn.cpp - the shared attention-decode kernels' CPU backend (GL0.3a): the same
// API and the same split-K policy (glimmer_splitk.hpp) as src/kernels/cuda/glimmer_attn.cu, run as plain
// host loops.  This is the backend the parity tests run and the one a build without CUDA / HIP gets; the
// API's contracts live in include/saguaro/kernels/glimmer_attn.hpp.
//
// The op order is tools/glimmer/ref.py's, which the tiny goldens hold (the 1e-5 bar): the score is the
// f64 dot of the f32 q and k values times the f32 scale (ref.py's einsum), the per-split softmax
// statistics (m, l, o) are f64 and round to f32 into the partials, the merge is the policy header's f32
// sequential combine, the QK-norm is ggml-cpu's rms_norm order and the gate ref.py's sigmoid.  The
// device backend's reductions are the house's per-backend ones (gdp.hpp's note); the card batch measures
// the gap (the plan's G2 KL bar), the goldens measure this file.
#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

// CPU backend entry points live in maya::kernels::cpu (kernel-names-143);
// glimmer_attn.hpp forwards maya::kernels::* to them when this library is
// the one linked.  No kernel code below changes with the namespace move.
namespace maya::kernels::cpu {
namespace {

void need_dims(const GlmAttnShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0)
        throw std::invalid_argument(
            "glimmer attention: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv and head_dim a "
            "multiple of 32 in [32, 256]");
}

void need_views(const GlmKvView* views, int64_t units, GlmKvFmt fmt, int64_t head_dim) {
    if (!views) throw std::invalid_argument("glimmer attention: null views");
    const int64_t rec = glm_kv_record_bytes(fmt, head_dim);
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < 1) throw std::invalid_argument("glimmer attention: an empty view (a decode step's len is >= 1)");
        if (v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer attention: a view's spans do not tile its len");
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < 2; ++i) {
                const GlmKvSpan& s = side == 0 ? v.k[i] : v.v[i];
                if (s.count > 0 && (!s.base || s.stride < rec))
                    throw std::invalid_argument("glimmer attention: a view span is null or its stride is under one record");
            }
    }
}

}  // namespace

void glimmer_qk_rms_norm(const float* x, const float* w, float* out, int64_t vecs, int64_t head_dim, float eps,
                         void* stream) {
    (void) stream;
    if (vecs <= 0) return;
    if (!x || !w || !out || head_dim < 32 || head_dim > 256 || head_dim % 32 != 0 || !std::isfinite(eps) ||
        eps < 0.0f)
        throw std::invalid_argument(
            "glimmer_qk_rms_norm: needs non-null buffers, head_dim a multiple of 32 in [32, 256] and a finite eps");
    for (int64_t v = 0; v < vecs; ++v) {
        const float* p = x + v * head_dim;
        float* o = out + v * head_dim;
        double acc = 0.0;
        for (int64_t i = 0; i < head_dim; ++i) acc += (double) p[i] * (double) p[i];
        const float mean = (float) (acc / (double) head_dim);
        const float scale = 1.0f / std::sqrt(mean + eps);
        for (int64_t i = 0; i < head_dim; ++i) o[i] = (p[i] * scale) * w[i];
    }
}

void glimmer_out_gate(const float* attn, const float* gate, float* sig_out, float* out, int64_t n, void* stream) {
    (void) stream;
    if (n <= 0) return;
    if (!attn || !gate || !out || (sig_out && sig_out == attn) || (sig_out && sig_out == gate) || out == attn ||
        out == gate)
        throw std::invalid_argument("glimmer_out_gate: needs distinct non-null buffers (sig_out may be null)");
    for (int64_t i = 0; i < n; ++i) {
        // ref.py's sigmoid: f64 inside, f32 out; the gated product is one f32 multiply
        const float s = (float) (1.0 / (1.0 + std::exp(-(double) gate[i])));
        if (sig_out) sig_out[i] = s;
        out[i] = attn[i] * s;
    }
}

void glimmer_attn_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                                GlmKvFmt fmt, int64_t splits, float* partials, void* stream) {
    (void) stream;
    need_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glimmer_attn_decode_splitk: null q or out");
    if (splits < 1 || splits > kGlmMaxSplits)
        throw std::invalid_argument("glimmer_attn_decode_splitk: splits outside [1, kGlmMaxSplits]");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_views(views, units, fmt, shapes.head_dim);
    if (!partials) throw std::invalid_argument("glimmer_attn_decode_splitk: null partials");
    const int64_t hd = shapes.head_dim, gqa = shapes.gqa();
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    const int64_t split_stride = glm_splitk_partial_stride(gqa, hd);
    std::vector<double> sbuf, obuf(hd);
    for (int64_t unit = 0; unit < units; ++unit) {
        const GlmKvView& view = views[unit];
        const int64_t row = unit / shapes.n_kv, kv = unit % shapes.n_kv;
        for (int64_t split = 0; split < splits; ++split) {
            int64_t c0 = 0, c1 = 0;
            glm_splitk_chunk_range(view.len, splits, split, &c0, &c1);
            for (int64_t r = 0; r < gqa; ++r) {
                float* part = partials + (unit * splits + split) * split_stride + r * (2 + hd);
                if (c1 <= c0) {
                    part[0] = -INFINITY;
                    part[1] = 0.0f;
                    std::memset(part + 2, 0, (size_t) hd * sizeof(float));
                    continue;
                }
                const float* qrow = q + (row * shapes.n_heads + kv * gqa + r) * hd;
                sbuf.resize((size_t) (c1 - c0));
                double m = -INFINITY;
                for (int64_t p = c0; p < c1; ++p) {
                    const void* krec = glm_view_kptr(view, p);
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double) qrow[d] * (double) glm_kv_load(krec, fmt, hd, d);
                    const double s = dot * (double) scale;
                    sbuf[(size_t) (p - c0)] = s;
                    if (s > m) m = s;
                }
                double l = 0.0;
                std::fill(obuf.begin(), obuf.end(), 0.0);
                for (int64_t p = c0; p < c1; ++p) {
                    const double pw = std::exp(sbuf[(size_t) (p - c0)] - m);
                    l += pw;
                    const void* vrec = glm_view_vptr(view, p);
                    for (int64_t d = 0; d < hd; ++d)
                        obuf[(size_t) d] += pw * (double) glm_kv_load(vrec, fmt, hd, d);
                }
                part[0] = (float) m;
                part[1] = (float) l;
                for (int64_t d = 0; d < hd; ++d) part[2 + d] = (float) obuf[(size_t) d];
            }
        }
        for (int64_t r = 0; r < gqa; ++r) {
            const float* p = partials + unit * splits * split_stride + r * (2 + hd);
            float* o = out + (row * shapes.n_heads + kv * gqa + r) * hd;
            glm_splitk_merge_row(p, split_stride, splits, hd, o);
        }
    }
}

}  // namespace maya::kernels::cpu