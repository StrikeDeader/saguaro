// models/glimmer/kernels/glm_attn_metal.cpp - glm_attn.hpp's entries on Metal: the RoPE, the appends, the INT4 decode and
// the attention step, with glm_attn.cu's arguments, store layouts and record bits.  The plans, the views and the
// positions are read from pinned staging in place (launch.hpp's staged()).  The prompt entries are not here yet.
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_read.hpp"

#include "../../../src/kernels/metal/glimmer_attn_decode.hpp"
#include "../../../src/kernels/metal/launch.hpp"

#include <algorithm>
#include <cmath>

namespace glimmer::kernels {
namespace {
namespace mt = maya::kernels::metal;
using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvView;

const char* const kSource =
#include "glm_attn_msl.inc"
    ;
constexpr const char* kLib = "glm_attn";

struct RopeArgs { float* x; const int64_t* pos; uint32_t heads, hd; float ts; };
struct AppendArgs { const float* k; const float* v; const GlmAppendPlan* plan; uint32_t rows, n_kv, hd, rec; int fmt; };

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}
void need_step(const GlmAttnShapes& s, const int64_t* pos) {
    need(s.rows >= 1 && s.n_kv >= 1 && s.n_heads >= s.n_kv && s.n_heads % s.n_kv == 0 && s.head_dim >= 32 && s.head_dim <= 256 &&
             s.head_dim % 32 == 0,
         "glimmer attention: needs rows >= 1, n_heads a multiple of n_kv and head_dim a multiple of 32 in [32, 256]");
    need(pos != nullptr, "glimmer attention: null pos");
    for (int64_t r = 0; r < s.rows; ++r) need(pos[r] >= 0, "glimmer attention: a negative position");
}

void append(const float* k, const float* v, const GlmAttnShapes& s, int fmt, const GlmAppendPlan* plan, void* stream) {
    const AppendArgs a{k, v, plan, (uint32_t) s.rows, (uint32_t) s.n_kv,
                       (uint32_t) s.head_dim, (uint32_t) (glm_span_stride(s, fmt) / s.n_kv), fmt};
    mt::launch(kLib, kSource, "append", a, {(uint32_t) ((s.rows * s.n_kv * 2 + 3) / 4)}, 128, stream);
    mt::sync("glimmer attention append", stream);
}
void rope(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base, void* stream) {
    mt::launch(kLib, kSource, "rope", RopeArgs{x, pos, (uint32_t) heads, (uint32_t) head_dim, glm_rope_theta_scale(rope_base, head_dim)},
               {(uint32_t) rows}, 32, stream);
}
}  // namespace

void glm_rope_step(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base, void* stream) {
    if (rows <= 0) return;
    need(x && pos && heads >= 1 && head_dim >= 32 && head_dim <= 256 && head_dim % 32 == 0 && std::isfinite(rope_base) && rope_base > 0.0f,
         "glm_rope_step: needs non-null x and pos, heads >= 1, head_dim a multiple of 32 in [32, 256] and a positive finite rope_base");
    const int64_t* gp = mt::gpu_view(pos);
    need(gp != nullptr, "glm_rope_step: the positions must be in pinned memory (glm_mem's pinned_alloc)");
    rope(x, gp, rows, heads, head_dim, rope_base, stream);
    mt::sync("glm_rope_step", stream);
}

void glm_ring_append(const float* k, const float* v, const GlmRingStore* stores, const int64_t* pos, const GlmAttnShapes& shapes,
                     GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    need_step(shapes, pos);
    need(k && v && stores && plan && plan_host, "glm_ring_append: null buffers (the device backend needs the plan staging)");
    for (int64_t r = 0; r < shapes.rows; ++r) {
        const GlmRingStore& st = stores[r];
        need(st.k && st.v && st.window >= 1 && st.window <= st.capacity && st.fmt >= 0 && st.fmt <= kGlmKvInt4G32 && st.fmt == stores[0].fmt,
             "glm_ring_append: a ring store needs k / v, a window in [1, capacity] and one known format for every row");
        need(glm_ring_plan(st, shapes, pos[r], &plan_host[r]), "glm_ring_append: a position has no ring slot");
    }
    append(k, v, shapes, stores[0].fmt, mt::staged(plan_host, plan, (size_t) shapes.rows, stream), stream);
}

void glm_global_append(const float* k, const float* v, const GlmGlobalStore* stores, const int64_t* pos, const GlmAttnShapes& shapes,
                       GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    need_step(shapes, pos);
    need(k && v && stores && plan && plan_host, "glm_global_append: null buffers (the device backend needs the plan staging)");
    for (int64_t r = 0; r < shapes.rows; ++r) {
        const GlmGlobalStore& st = stores[r];
        need(st.vram_k && st.vram_v && st.vram_cap >= 0 && st.n >= 0 && st.n <= st.host_cap + st.vram_cap && st.fmt >= 0 &&
                 st.fmt <= kGlmKvInt4G32 && st.fmt == stores[0].fmt,
             "glm_global_append: a global store needs its regions, n within them and one known format for every row");
        need(st.split == 0, "glm_global_append: there is no host tier on unified memory (split must be 0)");
        need(glm_global_plan(st, shapes, pos[r], &plan_host[r]), "glm_global_append: a position has no room");
    }
    append(k, v, shapes, stores[0].fmt, mt::staged(plan_host, plan, (size_t) shapes.rows, stream), stream);
}

void glm_int4_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes, int64_t splits,
                            float* partials, void* stream) {
    static_assert(mt::kInt4G32 == kGlmKvInt4G32);
    mt::decode_splitk(views, q, out, shapes, kGlmKvInt4G32, glm_int4_record_bytes(shapes.head_dim), splits, partials, stream);
}

void glm_kv_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes, int fmt, int64_t splits,
                          float* partials, void* stream) {
    need(fmt >= 0 && fmt <= kGlmKvInt4G32, "glimmer attention: unknown K/V format");
    if (glm_decode_supported(shapes, fmt)) {
        need(views && q && out && partials && shapes.rows >= 1 && splits >= 1 && splits <= maya::kernels::kGlmMaxSplits,
             "glm_kv_decode_splitk: null views, q, out or partials, or splits outside [1, kGlmMaxSplits]");
        const GlmKvView* gv = mt::gpu_view(views);
        need(gv != nullptr, "glimmer attention: the views are in memory the GPU cannot read");
        if (gv != views) mt::need_views(views, shapes.rows * shapes.n_kv, glm_span_stride(shapes, fmt) / shapes.n_kv);
        glm_decode_partials(gv, q, partials, shapes, fmt, splits, stream);
        mt::merge_splitk(partials, out, shapes, splits, stream);
    } else if (fmt == kGlmKvInt4G32) glm_int4_decode_splitk(views, q, out, shapes, splits, partials, stream);
    else maya::kernels::glimmer_attn_decode_splitk(views, q, out, shapes, (maya::kernels::GlmKvFmt) fmt, splits, partials, stream);
}

void glm_int4_prefill(const GlmKvView*, const float*, float*, const maya::kernels::GlmPrefillShapes&, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_int4_prefill is not on Metal yet");
}
void glm_kv_prefill(const GlmKvView*, const float*, float*, const maya::kernels::GlmPrefillShapes&, int, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_kv_prefill is not on Metal yet");
}

void glm_attn_decode_step(const float* q, const float* k, const float* v, const float* gate, const float* q_norm_w,
                          const float* k_norm_w, const int64_t* pos, bool is_local, float rope_base, float eps,
                          const GlmRingStore* rings, GlmGlobalStore* globals, const GlmAttnShapes& s, int fmt, int64_t splits,
                          GlmStepBufs& bufs, float* attn_out, float* gated_out, float* sig_out, void* stream) {
    const bool staged = bufs.pos_card != nullptr;   // the positions, the plans and the views are on the card already
    const int64_t units = s.rows * s.n_kv;
    need(q && k && v && gate && q_norm_w && k_norm_w && attn_out && gated_out, "glm_attn_decode_step: null buffer");
    need(bufs.q_normed && bufs.k_normed && bufs.views && bufs.plan && bufs.partials && (staged || (bufs.views_host && bufs.plan_host)),
         "glm_attn_decode_step: null scratch (the device backend needs the views / plan staging)");
    need(splits >= (staged ? 1 : 0) && splits <= maya::kernels::kGlmMaxSplits,
         "glm_attn_decode_step: splits outside [1, kGlmMaxSplits] (0 is the policy, for a step that is not staged)");
    if (!staged) {
        need_step(s, pos);
        need(is_local ? rings != nullptr : globals != nullptr, "glm_attn_decode_step: the layer's stores are missing");
        for (int64_t r = 0; r < s.rows; ++r)
            need((is_local ? rings[r].fmt : globals[r].fmt) == fmt, "glm_attn_decode_step: a store's format != fmt");
    }

    maya::kernels::glimmer_qk_rms_norm(q, q_norm_w, bufs.q_normed, s.rows * s.n_heads, s.head_dim, eps, stream);
    maya::kernels::glimmer_qk_rms_norm(k, k_norm_w, bufs.k_normed, s.rows * s.n_kv, s.head_dim, eps, stream);
    const GlmKvView* views = bufs.views;
    if (staged) {
        if (is_local) {
            rope(bufs.q_normed, bufs.pos_card, s.rows, s.n_heads, s.head_dim, rope_base, stream);
            rope(bufs.k_normed, bufs.pos_card, s.rows, s.n_kv, s.head_dim, rope_base, stream);
        }
        append(bufs.k_normed, v, s, fmt, bufs.plan, stream);
    } else {
        if (is_local) {
            glm_rope_step(bufs.q_normed, pos, s.rows, s.n_heads, s.head_dim, rope_base, stream);
            glm_rope_step(bufs.k_normed, pos, s.rows, s.n_kv, s.head_dim, rope_base, stream);
            glm_ring_append(bufs.k_normed, v, rings, pos, s, bufs.plan, bufs.plan_host, stream);
            glm_ring_views(rings, pos, s, s.rows, bufs.views_host);
        } else {
            glm_global_append(bufs.k_normed, v, globals, pos, s, bufs.plan, bufs.plan_host, stream);
            for (int64_t r = 0; r < s.rows; ++r) globals[r].n = std::max(globals[r].n, pos[r] + 1);
            glm_global_views(globals, s, s.rows, bufs.views_host);
        }
        mt::need_views(bufs.views_host, units, glm_span_stride(s, fmt) / s.n_kv);
        for (int64_t u = 0, own = splits; own == 0 && u < units; ++u)
            splits = std::max(splits, maya::kernels::glimmer_attn_splits_for(bufs.views_host[u].len));
        views = mt::staged(bufs.views_host, bufs.views, (size_t) units, stream);
    }
    glm_kv_decode_splitk(views, bufs.q_normed, attn_out, s, fmt, splits, bufs.partials, stream);
    maya::kernels::glimmer_out_gate(attn_out, gate, sig_out, gated_out, s.rows * s.n_heads * s.head_dim, stream);
}

}  // namespace glimmer::kernels
