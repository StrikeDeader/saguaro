// models/glimmer/kernels/glm_attn_cpu.cpp - the family's attention entries' CPU backend (GL0.3a): the
// same API as models/glimmer/kernels/glm_attn.cu (ONE source for CUDA / HIP), run as plain host loops.
// This is the backend the golden-parity tests and the fake-host test run, and the one a build without
// CUDA / HIP gets; the API's contracts live in glm_attn.hpp.
//
// The op order is tools/glimmer/ref.py's (the goldens hold it, the 1e-5 bar): the score is the f64 dot
// of the f32 q and the DEQUANTISED record times the f32 scale, the per-split softmax statistics are f64
// and round to f32 into the partials (the shared decode's CPU twin, src/kernels/cpu/glimmer_attn.cpp,
// with Meta's loader swapped in), the merge is the policy header's f32 sequential combine, the RoPE is
// ref.py's incremental f32 theta walk with the f64 cos / sin, and the record BITS are the shared MAYA_HD
// quantisers (glm_kv_fmt.hpp, maya::kernels::glm_int8_quant_value) - so an append here writes the same
// bytes the device append writes and the decode sees the same values on every backend.
#include "glimmer/kernels/glm_attn.hpp"

#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace glimmer::kernels {
namespace {

using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvSpan;
using maya::kernels::GlmKvView;
using maya::kernels::kGlmKvF16;
using maya::kernels::kGlmKvF32;
using maya::kernels::kGlmKvInt8G32;

void need_dims(const GlmAttnShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0)
        throw std::invalid_argument(
            "glimmer attention: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv and head_dim a "
            "multiple of 32 in [32, 256]");
}

void need_fmt(int fmt) {
    if (fmt < kGlmKvF32 || fmt > kGlmKvInt4G32)
        throw std::invalid_argument("glimmer attention: unknown K/V format");
}

void need_pos(const int64_t* pos, int64_t rows, const char* what) {
    if (!pos) throw std::invalid_argument(std::string(what) + ": null pos");
    for (int64_t r = 0; r < rows; ++r)
        if (pos[r] < 0) throw std::invalid_argument(std::string(what) + ": a negative position");
}

void need_views(const GlmKvView* views, int64_t units, int fmt, int64_t head_dim) {
    if (!views) throw std::invalid_argument("glimmer attention: null views");
    const int64_t rec = fmt == kGlmKvInt4G32 ? glm_int4_record_bytes(head_dim)
                                             : maya::kernels::glm_kv_record_bytes((maya::kernels::GlmKvFmt) fmt,
                                                                                  head_dim);
    for (int64_t u = 0; u < units; ++u) {
        const GlmKvView& v = views[u];
        if (v.len < 1)
            throw std::invalid_argument("glimmer attention: an empty view (a decode step's len is >= 1)");
        if (v.k[0].count + v.k[1].count != v.len || v.v[0].count + v.v[1].count != v.len)
            throw std::invalid_argument("glimmer attention: a view's spans do not tile its len");
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < 2; ++i) {
                const GlmKvSpan& s = side == 0 ? v.k[i] : v.v[i];
                if (s.count > 0 && (!s.base || s.stride < rec))
                    throw std::invalid_argument(
                        "glimmer attention: a view span is null or its stride is under one record");
            }
    }
}

/// One record's bytes from the f32 source, per the format (the record layouts: glm_kv_fmt.hpp for the
/// INT4's, maya::kernels::glimmer_attn.hpp for the INT8's, the shared header's note for the FP16 / F32).
void glm_write_record(const float* x, void* rec, int fmt, int64_t hd) {
    switch (fmt) {
        case kGlmKvF32:
            std::memcpy(rec, x, (size_t) hd * sizeof(float));
            return;
        case kGlmKvF16: {
            uint16_t* o = (uint16_t*) rec;
            for (int64_t d = 0; d < hd; ++d) o[d] = maya::kernels::f16_from_f32(x[d]);
            return;
        }
        case kGlmKvInt8G32: {
            float amax = 0.0f;
            for (int64_t d = 0; d < hd; ++d) amax = fmaxf(amax, fabsf(x[d]));
            const uint16_t bits = glm_int8_scale_bits(amax);
            const float scale = maya::kernels::f32_from_f16(bits);
            int8_t* codes = (int8_t*) rec;
            for (int64_t d = 0; d < hd; ++d) maya::kernels::glm_int8_quant_value(x[d], scale, codes + d);
            ((uint16_t*) ((uint8_t*) rec + hd))[0] = bits;
            return;
        }
        case kGlmKvInt4G32: {
            const int64_t ng = glm_int4_groups(hd);
            uint8_t* r = (uint8_t*) rec;
            for (int64_t g = 0; g < ng; ++g)
                glm_int4_quant_group(x + g * 32, r + g * 16, glm_int4_meta(r, hd, g));
            return;
        }
    }
    throw std::invalid_argument("glimmer attention: unknown K/V format");
}

/// The append's write loop over the resolved plans (both store kinds, every format).
void glm_append_rows(const float* k, const float* v, const GlmAppendPlan* plans, const GlmAttnShapes& s, int fmt,
                     int64_t rows) {
    const int64_t rec = glm_span_stride(s, fmt) / s.n_kv;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t kv = 0; kv < s.n_kv; ++kv) {
            glm_write_record(k + (r * s.n_kv + kv) * s.head_dim, (char*) plans[r].k + kv * rec, fmt,
                             s.head_dim);
            glm_write_record(v + (r * s.n_kv + kv) * s.head_dim, (char*) plans[r].v + kv * rec, fmt,
                             s.head_dim);
        }
}

}  // namespace

void glm_rope_step(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base,
                   void* stream) {
    (void) stream;
    if (rows <= 0) return;
    if (!x || head_dim < 32 || head_dim > 256 || head_dim % 32 != 0 || heads < 1 ||
        !std::isfinite(rope_base) || rope_base <= 0.0f)
        throw std::invalid_argument(
            "glm_rope_step: needs non-null x, heads >= 1, head_dim a multiple of 32 in [32, 256] and a "
            "positive finite rope_base");
    need_pos(pos, rows, "glm_rope_step");
    const float ts = glm_rope_theta_scale(rope_base, head_dim);
    float ct[128], st[128];   // head_dim / 2 <= 128 pairs
    for (int64_t r = 0; r < rows; ++r) {
        glm_rope_table(ct, st, head_dim, ts, (float) pos[r]);
        for (int64_t h = 0; h < heads; ++h) glm_rope_rotate(x + (r * heads + h) * head_dim, ct, st, head_dim);
    }
}

void glm_ring_append(const float* k, const float* v, const GlmRingStore* stores, const int64_t* pos,
                     const GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    (void) plan;
    (void) plan_host;
    (void) stream;
    need_dims(shapes);
    if (!k || !v || !stores) throw std::invalid_argument("glm_ring_append: null buffers");
    need_pos(pos, shapes.rows, "glm_ring_append");
    for (int64_t r = 0; r < shapes.rows; ++r) {
        const GlmRingStore& st = stores[r];
        if (!st.k || !st.v || st.capacity < 1 || st.window < 1 || st.window > st.capacity)
            throw std::invalid_argument(
                "glm_ring_append: a ring store needs non-null k / v, capacity >= 1 and window in [1, capacity]");
        if (r == 0) need_fmt(st.fmt);
        else if (st.fmt != stores[0].fmt)
            throw std::invalid_argument("glm_ring_append: every store must carry the same format");
    }
    std::vector<GlmAppendPlan> local((size_t) shapes.rows);
    for (int64_t r = 0; r < shapes.rows; ++r)
        if (!glm_ring_plan(stores[r], shapes, pos[r], &local[(size_t) r]))
            throw std::invalid_argument("glm_ring_append: a position has no ring slot");
    glm_append_rows(k, v, local.data(), shapes, stores[0].fmt, shapes.rows);
}

void glm_global_append(const float* k, const float* v, const GlmGlobalStore* stores, const int64_t* pos,
                       const GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    (void) plan;
    (void) plan_host;
    (void) stream;
    need_dims(shapes);
    if (!k || !v || !stores) throw std::invalid_argument("glm_global_append: null buffers");
    need_pos(pos, shapes.rows, "glm_global_append");
    for (int64_t r = 0; r < shapes.rows; ++r) {
        const GlmGlobalStore& st = stores[r];
        if (!st.host_k || !st.host_v || !st.vram_k || !st.vram_v || st.host_cap < 0 || st.vram_cap < 0 ||
            st.split < 0 || st.split > st.host_cap || st.n < 0 || st.n > st.host_cap + st.vram_cap)
            throw std::invalid_argument(
                "glm_global_append: a global store needs the four region bases, split <= host_cap and "
                "n <= host_cap + vram_cap");
        if (r == 0) need_fmt(st.fmt);
        else if (st.fmt != stores[0].fmt)
            throw std::invalid_argument("glm_global_append: every store must carry the same format");
    }
    std::vector<GlmAppendPlan> local((size_t) shapes.rows);
    for (int64_t r = 0; r < shapes.rows; ++r)
        if (!glm_global_plan(stores[r], shapes, pos[r], &local[(size_t) r]))
            throw std::invalid_argument(
                "glm_global_append: a position has no room (the tier machinery, GL1.3, parks before the "
                "window fills)");
    glm_append_rows(k, v, local.data(), shapes, stores[0].fmt, shapes.rows);
}

void glm_int4_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                            int64_t splits, float* partials, void* stream) {
    (void) stream;
    need_dims(shapes);
    if (!q || !out || !partials) throw std::invalid_argument("glm_int4_decode_splitk: null q, out or partials");
    if (splits < 1 || splits > maya::kernels::kGlmMaxSplits)
        throw std::invalid_argument("glm_int4_decode_splitk: splits outside [1, kGlmMaxSplits]");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_views(views, units, kGlmKvInt4G32, shapes.head_dim);
    const int64_t hd = shapes.head_dim, gqa = shapes.gqa();
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    const int64_t split_stride = maya::kernels::glm_splitk_partial_stride(gqa, hd);
    std::vector<double> sbuf, obuf(hd);
    for (int64_t unit = 0; unit < units; ++unit) {
        const GlmKvView& view = views[unit];
        const int64_t row = unit / shapes.n_kv, kv = unit % shapes.n_kv;
        for (int64_t split = 0; split < splits; ++split) {
            int64_t c0 = 0, c1 = 0;
            maya::kernels::glm_splitk_chunk_range(view.len, splits, split, &c0, &c1);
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
                    const void* krec = maya::kernels::glm_view_kptr(view, p);
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double) qrow[d] * (double) glm_int4_g32_load(krec, hd, d);
                    const double s = dot * (double) scale;
                    sbuf[(size_t) (p - c0)] = s;
                    if (s > m) m = s;
                }
                double l = 0.0;
                std::fill(obuf.begin(), obuf.end(), 0.0);
                for (int64_t p = c0; p < c1; ++p) {
                    const double pw = std::exp(sbuf[(size_t) (p - c0)] - m);
                    l += pw;
                    const void* vrec = maya::kernels::glm_view_vptr(view, p);
                    for (int64_t d = 0; d < hd; ++d)
                        obuf[(size_t) d] += pw * (double) glm_int4_g32_load(vrec, hd, d);
                }
                part[0] = (float) m;
                part[1] = (float) l;
                for (int64_t d = 0; d < hd; ++d) part[2 + d] = (float) obuf[(size_t) d];
            }
        }
        for (int64_t r = 0; r < gqa; ++r) {
            const float* p = partials + unit * splits * split_stride + r * (2 + hd);
            float* o = out + (row * shapes.n_heads + kv * gqa + r) * hd;
            maya::kernels::glm_splitk_merge_row(p, split_stride, splits, hd, o);
        }
    }
}

void glm_kv_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                          int fmt, int64_t splits, float* partials, void* stream) {
    need_fmt(fmt);
    if (fmt == kGlmKvInt4G32) {
        glm_int4_decode_splitk(views, q, out, shapes, splits, partials, stream);
        return;
    }
    maya::kernels::glimmer_attn_decode_splitk(views, q, out, shapes, (maya::kernels::GlmKvFmt) fmt, splits,
                                              partials, stream);
}

namespace {

void need_prefill_dims(const maya::kernels::GlmPrefillShapes& s) {
    if (s.rows < 1 || s.n_kv < 1 || s.n_heads < s.n_kv || s.n_heads % s.n_kv != 0 || s.head_dim < 32 ||
        s.head_dim > 256 || s.head_dim % 32 != 0 || s.chunk < 1)
        throw std::invalid_argument(
            "glimmer prefill: needs rows >= 1, n_kv >= 1, n_heads a multiple of n_kv, head_dim a multiple "
            "of 32 in [32, 256] and chunk >= 1");
}

void need_prefill_views_int4(const GlmKvView* views, int64_t units, int64_t head_dim, int64_t base,
                             int64_t chunk) {
    if (!views) throw std::invalid_argument("glimmer prefill: null views");
    const int64_t rec = glm_int4_record_bytes(head_dim);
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

void glm_int4_prefill(const GlmKvView* views, const float* q, float* out, const maya::kernels::GlmPrefillShapes& shapes,
                      int64_t base, int64_t window, void* stream) {
    (void) stream;
    need_prefill_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glm_int4_prefill: null q or out");
    if (base < 0) throw std::invalid_argument("glm_int4_prefill: a negative base position");
    if (window < 0) throw std::invalid_argument("glm_int4_prefill: a negative window (0 is causal-only)");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_prefill_views_int4(views, units, shapes.head_dim, base, shapes.chunk);
    const int64_t hd = shapes.head_dim, gqa = shapes.gqa(), chunk = shapes.chunk;
    const float scale = (float) (1.0 / std::sqrt((double) hd));
    for (int64_t unit = 0; unit < units; ++unit) {
        const GlmKvView& view = views[unit];
        const int64_t row = unit / shapes.n_kv, kv = unit % shapes.n_kv;
        for (int64_t t = 0; t < chunk; ++t) {
            const int64_t p = base + t;
            const int64_t k_lo = maya::kernels::glm_prefill_klo(p, window);
            for (int64_t r = 0; r < gqa; ++r) {
                const int64_t h = kv * gqa + r;
                const float* qrow = q + ((row * chunk + t) * shapes.n_heads + h) * hd;
                float* orow = out + ((row * chunk + t) * shapes.n_heads + h) * hd;
                double m = -INFINITY, l = 0.0;
                double o[256];
                for (int64_t d = 0; d < hd; ++d) o[d] = 0.0;
                for (int64_t k = k_lo; k <= p; ++k) {
                    const void* krec = maya::kernels::glm_view_kptr(view, k);
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double) qrow[d] * (double) glm_int4_g32_load(krec, hd, d);
                    const double s = dot * (double) scale;
                    const double m_new = m > s ? m : s;
                    const double rescale = exp(m - m_new);
                    const double pw = exp(s - m_new);
                    m = m_new;
                    l = l * rescale + pw;
                    const void* vrec = maya::kernels::glm_view_vptr(view, k);
                    for (int64_t d = 0; d < hd; ++d)
                        o[d] = o[d] * rescale + pw * (double) glm_int4_g32_load(vrec, hd, d);
                }
                const double inv = l > 0.0 ? 1.0 / l : 0.0;
                for (int64_t d = 0; d < hd; ++d) orow[d] = (float) (o[d] * inv);
            }
        }
    }
}

void glm_kv_prefill(const GlmKvView* views, const float* q, float* out, const maya::kernels::GlmPrefillShapes& shapes,
                    int fmt, int64_t base, int64_t window, void* stream) {
    need_fmt(fmt);
    if (fmt == kGlmKvInt4G32) {
        glm_int4_prefill(views, q, out, shapes, base, window, stream);
        return;
    }
    maya::kernels::glimmer_attn_prefill(views, q, out, shapes, (maya::kernels::GlmKvFmt) fmt, base, window,
                                        stream);
}

void glm_attn_decode_step(const float* q, const float* k, const float* v, const float* gate,
                          const float* q_norm_w, const float* k_norm_w, const int64_t* pos, bool is_local,
                          float rope_base, float eps, const GlmRingStore* rings, GlmGlobalStore* globals,
                          const GlmAttnShapes& shapes, int fmt, int64_t splits, GlmStepBufs& bufs,
                          float* attn_out, float* gated_out, float* sig_out, void* stream) {
    (void) stream;
    need_dims(shapes);
    need_fmt(fmt);
    if (!q || !k || !v || !gate || !q_norm_w || !k_norm_w || !attn_out || !gated_out)
        throw std::invalid_argument("glm_attn_decode_step: null buffer");
    if (!bufs.q_normed || !bufs.k_normed || !bufs.views || !bufs.partials)
        throw std::invalid_argument("glm_attn_decode_step: null scratch (q_normed / k_normed / views / partials)");
    need_pos(pos, shapes.rows, "glm_attn_decode_step");
    if (!std::isfinite(eps) || eps < 0.0f)
        throw std::invalid_argument("glm_attn_decode_step: needs a finite eps >= 0");
    if (is_local && (!rings || !std::isfinite(rope_base) || rope_base <= 0.0f))
        throw std::invalid_argument("glm_attn_decode_step: a local layer needs the ring stores and a positive rope_base");
    if (!is_local && !globals)
        throw std::invalid_argument("glm_attn_decode_step: a global layer needs the global stores");
    if (splits != 0 && (splits < 1 || splits > maya::kernels::kGlmMaxSplits))
        throw std::invalid_argument("glm_attn_decode_step: splits outside [1, kGlmMaxSplits] (0 is the policy)");
    for (int64_t r = 0; r < shapes.rows; ++r) {
        const int st_fmt = is_local ? rings[r].fmt : globals[r].fmt;
        if (st_fmt != fmt) throw std::invalid_argument("glm_attn_decode_step: a store's format != fmt");
    }
    // the scratch is the step's own: it may not alias an input or an output
    const void* scratch[] = {bufs.q_normed, bufs.k_normed, bufs.views, bufs.partials};
    const void* io[] = {q, k, v, gate, attn_out, gated_out, sig_out};
    for (const void* s : scratch)
        for (const void* p : io)
            if (s && p && s == p) throw std::invalid_argument("glm_attn_decode_step: scratch aliases an input / output");

    // 1. the QK-norm (the shared kernel), q and k into the step's scratch
    maya::kernels::glimmer_qk_rms_norm(q, q_norm_w, bufs.q_normed, shapes.rows * shapes.n_heads, shapes.head_dim,
                                       eps, stream);
    maya::kernels::glimmer_qk_rms_norm(k, k_norm_w, bufs.k_normed, shapes.rows * shapes.n_kv, shapes.head_dim,
                                       eps, stream);

    // 2. the RoPE (the local layers only), in place on the scratch
    if (is_local) {
        glm_rope_step(bufs.q_normed, pos, shapes.rows, shapes.n_heads, shapes.head_dim, rope_base, stream);
        glm_rope_step(bufs.k_normed, pos, shapes.rows, shapes.n_kv, shapes.head_dim, rope_base, stream);
    }

    // 3. the append (the ring or the global store), then the depth bookkeeping
    if (is_local) {
        glm_ring_append(bufs.k_normed, v, rings, pos, shapes, bufs.plan, bufs.plan_host, stream);
    } else {
        glm_global_append(bufs.k_normed, v, globals, pos, shapes, bufs.plan, bufs.plan_host, stream);
        for (int64_t r = 0; r < shapes.rows; ++r) {
            const int64_t n = pos[r] + 1;
            if (globals[r].n < n) globals[r].n = n;
        }
    }

    // 4. the views (the CPU backend resolves straight into views; views_host stays unused)
    if (is_local)
        glm_ring_views(rings, pos, shapes, shapes.rows, bufs.views);
    else
        glm_global_views(globals, shapes, shapes.rows, bufs.views);

    // 5. the split count: given, or the policy over the longest view
    int64_t nsplits = splits;
    if (nsplits == 0) {
        nsplits = 1;
        for (int64_t u = 0; u < shapes.rows * shapes.n_kv; ++u)
            nsplits = std::max(nsplits, maya::kernels::glimmer_attn_splits_for(bufs.views[u].len));
    }

    // 6. the decode over the resolved views (the routing entry: INT4 -> the family's, else shared)
    glm_kv_decode_splitk(bufs.views, bufs.q_normed, attn_out, shapes, fmt, nsplits, bufs.partials, stream);

    // 7. the output gate (the shared kernel)
    maya::kernels::glimmer_out_gate(attn_out, gate, sig_out, gated_out, shapes.rows * shapes.n_heads * shapes.head_dim,
                                    stream);
}

}  // namespace glimmer::kernels