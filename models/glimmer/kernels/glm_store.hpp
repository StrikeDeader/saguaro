// models/glimmer/kernels/glm_store.hpp - the family's K/V stores and the view resolution over them
// (GL0.3a).  The stores are plain host descriptors of backend-space buffers; EVERYTHING here is inline
// host logic - the fake-backend test (models/glimmer/tests/glm_fake_host_test.cpp) runs a whole decode
// step over it without a GPU, and the device backends resolve the same slots and spans (the append
// kernels take the resolved plan; the decode kernels take the resolved views).  Two stores, one per
// layer kind (the family's is_local flag):
//
//   * the ring (local / SWA layers): a ring of `capacity` positions, slot = pos % capacity, the layout
//     [slot][n_kv][head_dim] per side.  The plan's capacity is window + 16 (2,064 at the real model's
//     2,048): the +16 is the prefill chunk's slack, so a chunked prefill never overwrites a position a
//     still-decoding conversation reads.  Production format FP16; the fixtures' golden path runs F32.
//   * the global (NoPE layers): the trained INT4-g32 format over the FULL context - a host-tier region
//     for positions [0, split) and a VRAM window for [split, n), [pos][n_kv][head_dim] per side.  The
//     tier machinery (who copies what when the context outgrows the window, the eviction policy) is
//     GL1.3's; here the store is the VIEW: append writes the newest position, view resolves the two
//     spans the decode reads, and a view's two spans are exactly the shared kernels' two-span contract.
//
// The view math (glm_ring_view / glm_global_view) is the only place a slot becomes a pointer; the
// stride is n_kv * record bytes (consecutive positions of one kv head), the base carries the kv head's
// offset.  A ring view wraps at most once (window <= capacity), so a view is one or two spans.
#pragma once

#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <algorithm>
#include <cstdint>

namespace glimmer::kernels {

/// The plan's ring capacity: window + 16 (the prefill chunk's slack).  Pinned by glm_ring_test.
inline int64_t glm_ring_capacity(int64_t window) { return window + 16; }

/// One conversation row's local-layer state: the ring, both sides, in the store's format.  `k` / `v`
/// are backend-space bases of [capacity][n_kv][head_dim] blocks; `window` is the most positions a
/// decode view may span (<= capacity); `fmt` a maya::kernels::GlmKvFmt (the family's INT4-g32 never
/// lands here - the ring is the local layers', whose trained format is the FP16 / F32 the plan stores).
struct GlmRingStore {
    void* k = nullptr;
    void* v = nullptr;
    int64_t capacity = 0;
    int64_t window = 0;
    int fmt = maya::kernels::kGlmKvF16;
};

/// One conversation row's global-layer state: the trained format over the full context.  The host tier
/// holds positions [0, split) ([pos][n_kv][head_dim], slot = pos), the VRAM window [split, n) (slot =
/// pos - split); `n` is the conversation's depth (positions written).  `fmt` is normally the family's
/// kGlmKvInt4G32; the INT8 / FP16 / F32 settings (the plan's byte figures) run through the same view.
struct GlmGlobalStore {
    void* host_k = nullptr;
    void* host_v = nullptr;
    void* vram_k = nullptr;
    void* vram_v = nullptr;
    int64_t host_cap = 0;
    int64_t vram_cap = 0;
    int64_t split = 0;
    int64_t n = 0;
    int fmt = kGlmKvInt4G32;
};

/// One row's resolved append destinations (the append kernels' input; backend space): the K and V bases
/// of this row's slot / region, records for consecutive kv heads contiguous (stride n_kv * rec).
struct GlmAppendPlan {
    const void* k = nullptr;
    const void* v = nullptr;
};

/// The record stride of a view span: n_kv * the format's record bytes (glm_kv_fmt.hpp for the INT4).
inline int64_t glm_span_stride(const maya::kernels::GlmAttnShapes& s, int fmt) {
    const int64_t rec = fmt == kGlmKvInt4G32 ? glm_int4_record_bytes(s.head_dim)
                                             : maya::kernels::glm_kv_record_bytes((maya::kernels::GlmKvFmt) fmt,
                                                                                 s.head_dim);
    return s.n_kv * rec;
}

/// The ring's slot for a position.  False for a negative position.
inline bool glm_ring_slot(int64_t pos, int64_t capacity, int64_t* slot) {
    if (pos < 0 || capacity < 1) return false;
    *slot = pos % capacity;
    return true;
}

/// The global store's region + slot for a position: region 0 = the host tier (slot = pos, needs
/// pos < host_cap), region 1 = the VRAM window (slot = pos - split, needs slot < vram_cap).  False
/// when the position has no room (the tier machinery - GL1.3 - must park before the window fills).
inline bool glm_global_slot(const GlmGlobalStore& st, int64_t pos, int64_t* region, int64_t* slot) {
    if (pos < 0) return false;
    if (pos < st.split) {
        if (pos >= st.host_cap) return false;
        *region = 0;
        *slot = pos;
        return true;
    }
    const int64_t s = pos - st.split;
    if (s >= st.vram_cap) return false;
    *region = 1;
    *slot = s;
    return true;
}

/// One (row, kv head)'s ring view: the window ending at pos (count = min(window, pos + 1)), the ring's
/// wrap splitting it into span 0 ([slot0, capacity)) then span 1 (from slot 0).
inline maya::kernels::GlmKvView glm_ring_view(const GlmRingStore& st, const maya::kernels::GlmAttnShapes& s,
                                              int64_t pos, int64_t kv) {
    const int64_t stride = glm_span_stride(s, st.fmt);
    const int64_t count = std::min(st.window, pos + 1);
    const int64_t slot0 = (pos + 1 - count) % st.capacity;
    const int64_t n0 = std::min(count, st.capacity - slot0);
    maya::kernels::GlmKvView v;
    v.len = count;
    for (int side = 0; side < 2; ++side) {
        char* const buf = (char*) (side == 0 ? st.k : st.v);
        maya::kernels::GlmKvSpan* const spans = side == 0 ? v.k : v.v;
        spans[0].base = buf + slot0 * stride + kv * (stride / s.n_kv);
        spans[0].stride = stride;
        spans[0].count = n0;
        spans[1].base = buf + kv * (stride / s.n_kv);
        spans[1].stride = stride;
        spans[1].count = count - n0;
    }
    return v;
}

/// One (row, kv head)'s global view: the host tier's [0, min(split, n)) then the VRAM window's
/// [split, n) - the two-span contract the shared decode kernels read.
inline maya::kernels::GlmKvView glm_global_view(const GlmGlobalStore& st, const maya::kernels::GlmAttnShapes& s,
                                                int64_t kv) {
    const int64_t stride = glm_span_stride(s, st.fmt);
    const int64_t host_count = std::min(st.split, st.n);
    const int64_t vram_count = st.n - host_count > 0 ? st.n - host_count : 0;
    maya::kernels::GlmKvView v;
    v.len = st.n;
    for (int side = 0; side < 2; ++side) {
        char* const hbuf = (char*) (side == 0 ? st.host_k : st.host_v);
        char* const vbuf = (char*) (side == 0 ? st.vram_k : st.vram_v);
        maya::kernels::GlmKvSpan* const spans = side == 0 ? v.k : v.v;
        spans[0].base = hbuf + kv * (stride / s.n_kv);
        spans[0].stride = stride;
        spans[0].count = host_count;
        spans[1].base = vbuf + kv * (stride / s.n_kv);
        spans[1].stride = stride;
        spans[1].count = vram_count;
    }
    return v;
}

/// The batch's ring views: views[row * n_kv + kv] (pos per row).
inline void glm_ring_views(const GlmRingStore* stores, const int64_t* pos, const maya::kernels::GlmAttnShapes& s,
                           int64_t rows, maya::kernels::GlmKvView* views) {
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t kv = 0; kv < s.n_kv; ++kv) views[r * s.n_kv + kv] = glm_ring_view(stores[r], s, pos[r], kv);
}

/// The batch's global views: views[row * n_kv + kv].
inline void glm_global_views(const GlmGlobalStore* stores, const maya::kernels::GlmAttnShapes& s, int64_t rows,
                             maya::kernels::GlmKvView* views) {
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t kv = 0; kv < s.n_kv; ++kv) views[r * s.n_kv + kv] = glm_global_view(stores[r], s, kv);
}

/// One row's append plan: the resolved slot / region bases for K and V (the append kernels write
/// n_kv records per side from each base, kv-contiguous).  False when the position has no room.
inline bool glm_ring_plan(const GlmRingStore& st, const maya::kernels::GlmAttnShapes& s, int64_t pos,
                          GlmAppendPlan* plan) {
    int64_t slot = 0;
    if (!glm_ring_slot(pos, st.capacity, &slot)) return false;
    const int64_t stride = glm_span_stride(s, st.fmt);
    plan->k = (const char*) st.k + slot * stride;
    plan->v = (const char*) st.v + slot * stride;
    return true;
}

inline bool glm_global_plan(const GlmGlobalStore& st, const maya::kernels::GlmAttnShapes& s, int64_t pos,
                            GlmAppendPlan* plan) {
    int64_t region = 0, slot = 0;
    if (!glm_global_slot(st, pos, &region, &slot)) return false;
    const int64_t stride = glm_span_stride(s, st.fmt);
    void* const kb = region == 0 ? st.host_k : st.vram_k;
    void* const vb = region == 0 ? st.host_v : st.vram_v;
    plan->k = (const char*) kb + slot * stride;
    plan->v = (const char*) vb + slot * stride;
    return true;
}

}  // namespace glimmer::kernels