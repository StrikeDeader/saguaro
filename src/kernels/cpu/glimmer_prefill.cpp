// src/kernels/cpu/glimmer_prefill.cpp - the shared attention-PREFILL kernels' CPU backend (GL0.3b): the
// same API and the same mask / view contract as src/kernels/cuda/glimmer_prefill.cu, run as plain host
// loops.  This is the backend the parity tests run and the one a build without CUDA / HIP gets; the API's
// contracts live in include/saguaro/kernels/glimmer_prefill.hpp.
//
// The op order is tools/glimmer/ref.py's, which the tiny goldens hold (the 1e-5 bar): the score is the f64
// dot of the f32 q and the record's value (read per the format, glm_kv_load) times the f32 scale
// (1/sqrt(head_dim)), and the softmax is the f64 online-softmax statistics (m, l, o) of
// glimmer_splitk.hpp's contract refined per query row - one pass over the query's valid key range, the
// running maximum rescaling l and o, the output o / l rounded to f32.  The mask is ref.py's: a key at
// position k is valid for a query at position p iff k <= p (causal) and, on the local layers only,
// p - k < window (llama_hparams::is_masked_swa); window == 0 is the global layers' causal-only case.
// The valid range is therefore [k_lo, p] with k_lo = window > 0 ? max(0, p - window + 1) : 0, which always
// contains p itself - a prefill query is never empty.
#include "saguaro/kernels/glimmer_prefill.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

// CPU backend entry points live in maya::kernels::cpu (kernel-names-143);
// glimmer_prefill.hpp forwards maya::kernels::* to them when this library is
// the one linked.  No kernel code below changes with the namespace move.
namespace maya::kernels::cpu {
namespace {

void need_prefill_dims(const GlmPrefillShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0 || s.chunk < 1)
        throw std::invalid_argument(
            "glimmer prefill: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv, head_dim a multiple "
            "of 32 in [32, 256] and chunk >= 1");
}

void need_prefill_views(const GlmKvView* views, int64_t units, GlmKvFmt fmt, int64_t head_dim, int64_t base,
                        int64_t chunk) {
    if (!views) throw std::invalid_argument("glimmer prefill: null views");
    const int64_t rec = glm_kv_record_bytes(fmt, head_dim);
    const int64_t need = base + chunk;
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < need)
            throw std::invalid_argument(
                "glimmer prefill: a view does not cover the chunk (len < base + chunk: the chunk's K/V "
                "must be appended before the call)");
        if (v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer prefill: a view's spans do not tile its len");
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < 2; ++i) {
                const GlmKvSpan& s = side == 0 ? v.k[i] : v.v[i];
                if (s.count > 0 && (!s.base || s.stride < rec))
                    throw std::invalid_argument(
                        "glimmer prefill: a view span is null or its stride is under one record");
            }
    }
}

}  // namespace

void glimmer_attn_prefill(const GlmKvView* views, const float* q, float* out, const GlmPrefillShapes& shapes,
                          GlmKvFmt fmt, int64_t base, int64_t window, void* stream) {
    (void) stream;
    need_prefill_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glimmer_attn_prefill: null q or out");
    if (base < 0) throw std::invalid_argument("glimmer_attn_prefill: a negative base position");
    if (window < 0) throw std::invalid_argument("glimmer_attn_prefill: a negative window (0 is causal-only)");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_prefill_views(views, units, fmt, shapes.head_dim, base, shapes.chunk);
    const int64_t hd = shapes.head_dim, gqa = shapes.gqa(), chunk = shapes.chunk;
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    for (int64_t unit = 0; unit < units; ++unit) {
        const GlmKvView& view = views[unit];
        const int64_t row = unit / shapes.n_kv, kv = unit % shapes.n_kv;
        for (int64_t t = 0; t < chunk; ++t) {
            const int64_t p = base + t;                       // the query's absolute position
            const int64_t k_lo = glm_prefill_klo(p, window);
            for (int64_t r = 0; r < gqa; ++r) {
                const int64_t h = kv * gqa + r;
                const float* qrow = q + ((row * chunk + t) * shapes.n_heads + h) * hd;
                float* orow = out + ((row * chunk + t) * shapes.n_heads + h) * hd;
                double m = -INFINITY, l = 0.0;
                double o[256];   // o accumulates in a fixed-size buffer (hd <= 256)
                for (int64_t d = 0; d < hd; ++d) o[d] = 0.0;
                for (int64_t k = k_lo; k <= p; ++k) {
                    const void* krec = glm_view_kptr(view, k);
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double) qrow[d] * (double) glm_kv_load(krec, fmt, hd, d);
                    const double s = dot * (double) scale;
                    const double m_new = m > s ? m : s;
                    const double rescale = exp(m - m_new);
                    const double pw = exp(s - m_new);
                    m = m_new;
                    l = l * rescale + pw;
                    const void* vrec = glm_view_vptr(view, k);
                    for (int64_t d = 0; d < hd; ++d)
                        o[d] = o[d] * rescale + pw * (double) glm_kv_load(vrec, fmt, hd, d);
                }
                const double inv = l > 0.0 ? 1.0 / l : 0.0;
                for (int64_t d = 0; d < hd; ++d) orow[d] = (float) (o[d] * inv);
            }
        }
    }
}

}  // namespace maya::kernels::cpu