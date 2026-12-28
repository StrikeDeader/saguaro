// models/glimmer/kernels/glm_read.hpp - the prompt read's attention over a wide chunk of ONE conversation (tensor-core
// cards, compute capability 7.5+): the K/V append and the causal / sliding-window attention.
//
// A chunk is wider than the ring's slack, so a local layer cannot append first and read its views after: the chunk's
// records go to a side buffer in the ring's own format, the attention reads the ring's old positions and then the
// side buffer, and the append into the ring comes last.  Every query sees the same record bits the one-position
// decode reads.  Descriptors travel by value with the launch (nothing for the host to keep alive), and every call
// only enqueues on the caller's stream.
#pragma once

#include "glimmer/kernels/glm_read_split.hpp"
#include "glimmer/kernels/glm_store.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace glimmer::kernels {

/// Where a chunk's records go: position p at `a` + slot * stride (slot = p % ring, or p - base with ring 0) for
/// p < split, else `b` + (p - split) * stride.
struct GlmReadDst {
    void *ka = nullptr, *va = nullptr, *kb = nullptr, *vb = nullptr;
    int64_t ring = 0, base = 0, split = INT64_MAX, stride = 0;
    int fmt = 0;
};

/// The records of positions [pos0, pos0 + len) in order, up to three runs.
struct GlmReadKv {
    const void *k[3] = {}, *v[3] = {};
    int64_t end[3] = {};   // the runs' cumulative counts
    int64_t pos0 = 0, len = 0, stride = 0;
    int fmt = 0;
};

inline GlmReadDst glm_read_ring_dst(const GlmRingStore& st, int64_t stride) {
    GlmReadDst d;
    d.ka = st.k, d.va = st.v, d.ring = st.capacity, d.stride = stride, d.fmt = st.fmt;
    return d;
}
inline GlmReadDst glm_read_side_dst(void* k, void* v, int64_t pos0, int64_t stride, int fmt) {
    GlmReadDst d;
    d.ka = k, d.va = v, d.base = pos0, d.stride = stride, d.fmt = fmt;
    return d;
}
inline GlmReadDst glm_read_global_dst(const GlmGlobalStore& st, int64_t stride) {
    GlmReadDst d;
    d.ka = st.host_k, d.va = st.host_v, d.kb = st.vram_k, d.vb = st.vram_v;
    d.split = st.split, d.stride = stride, d.fmt = st.fmt;
    return d;
}

/// A local layer's keys for the chunk [pos0, pos0 + m): the ring's last window - 1 positions, then the side buffer.
inline GlmReadKv glm_read_ring_kv(const GlmRingStore& st, const void* side_k, const void* side_v, int64_t pos0,
                                  int64_t m, int64_t stride) {
    GlmReadKv r;
    const int64_t old = pos0 < st.window - 1 ? pos0 : st.window - 1;
    const int64_t s0 = (pos0 - old) % st.capacity, n0 = old < st.capacity - s0 ? old : st.capacity - s0;
    r.k[0] = (const char*) st.k + s0 * stride, r.v[0] = (const char*) st.v + s0 * stride;
    r.k[1] = st.k, r.v[1] = st.v, r.k[2] = side_k, r.v[2] = side_v;
    r.end[0] = n0, r.end[1] = old, r.end[2] = old + m;
    r.pos0 = pos0 - old, r.len = old + m, r.stride = stride, r.fmt = st.fmt;
    return r;
}
/// A global layer's keys for a chunk ending at `n` positions (its own records appended): the host tier, then VRAM.
inline GlmReadKv glm_read_global_kv(const GlmGlobalStore& st, int64_t n, int64_t stride) {
    GlmReadKv r;
    r.k[0] = st.host_k, r.v[0] = st.host_v, r.k[1] = r.k[2] = st.vram_k, r.v[1] = r.v[2] = st.vram_v;
    r.end[0] = st.split < n ? st.split : n, r.end[1] = r.end[2] = n;
    r.len = n, r.stride = stride, r.fmt = st.fmt;
    return r;
}

/// True when the current device and this geometry run the read kernels (16 query heads a K/V head, head_dim 128; the
/// FP16 and INT4-g32 stores).
bool glm_read_supported(int64_t gqa, int64_t head_dim, int fmt_ring, int fmt_global);

/// The chunk's records: k (post norm + RoPE) and v, [m][n_kv][head_dim] f32, written at positions pos0 ...
void glm_read_append(const float* k, const float* v, const GlmReadDst& dst, int64_t pos0, int64_t m, int64_t n_kv,
                     int64_t head_dim, void* stream);

/// One contiguous run of a side buffer's records to copy into the ring: the ring's slot the run lands at
/// and how many positions it covers.  The side buffer is linear from pos0, so a run's source offset is
/// the counts of the runs before it.
struct GlmRingCopySeg {
    int64_t dst_slot = 0;
    int64_t count = 0;
};

/// The runs that move a chunk's side records [pos0, pos0 + m) into a ring of `capacity` slots (slot =
/// pos % capacity), one run per wrap.  The side records are already in the ring's format, so copying
/// them moves the same bytes the append's second quantisation would write, without re-quantising.
/// Returns the run count (1 or 2), or 0 when the chunk cannot be moved this way (bad inputs, or m
/// past the capacity, where the runs would wrap twice).
inline int64_t glm_ring_copy_segments(int64_t pos0, int64_t m, int64_t capacity, GlmRingCopySeg out[2]) {
    if (pos0 < 0 || m <= 0 || capacity < 1 || m > capacity) return 0;
    const int64_t first = pos0 % capacity;
    const int64_t first_count = m < capacity - first ? m : capacity - first;
    out[0] = GlmRingCopySeg{first, first_count};
    if (m <= first_count) return 1;
    out[1] = GlmRingCopySeg{0, m - first_count};
    return 2;
}

/// GLM_READ_TIMING's predicate: on only for the value "1" (the switch's one-time load line is
/// glm_model.cpp's, which reads the environment).
inline bool glm_read_timing_on(const char* v) { return v != nullptr && v[0] == '1'; }

/// The per-chunk timing line GLM_READ_TIMING prints from read_end: the chunk's positions, the passes
/// it took, the wall clock over the chunk and the tokens/second that comes out of it.
inline std::string glm_read_chunk_timing_line(int64_t pos0, int64_t n, int64_t passes, double ms) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "glimmer read: pos %lld n %lld passes %lld %.1f ms %.0f tok/s", (long long) pos0,
                  (long long) n, (long long) passes, ms, n > 0 && ms > 0.0 ? 1000.0 * (double) n / ms : 0.0);
    return std::string(buf);
}

/// out[m][n_heads][head_dim]: position pos0 + t over the keys at positions (p - window, p] (window 0: every p' <= p).
void glm_read_attn(const GlmReadKv& kv, const float* q, float* out, int64_t pos0, int64_t m, int64_t n_heads,
                   int64_t n_kv, int64_t head_dim, int64_t window, void* stream);

/// A global layer's glm_read_attn over ranges of its keys, then the merge (compute capability 7.5+, INT4-g32; the same
/// answer up to rounding).  partials: glm_split_bytes for the widest pass, `room` its glm_split_room.
bool glm_read_split_supported(int fmt_ring, int fmt_global);
void glm_read_attn_split(const GlmReadKv& kv, const float* q, float* out, float* partials, int64_t room, int64_t pos0,
                         int64_t m, int64_t n_heads, int64_t n_kv, int64_t head_dim, void* stream);

/// The decode step's split-K partials (glimmer_splitk.hpp) over its views, where glm_decode_supported: the same split
/// statistics as glm_kv_decode_splitk's other kernels over ranges of whole key tiles; the caller merges.
bool glm_decode_supported(const maya::kernels::GlmAttnShapes& s, int fmt);
void glm_decode_partials(const maya::kernels::GlmKvView* views, const float* q, float* partials,
                         const maya::kernels::GlmAttnShapes& s, int fmt, int64_t splits, void* stream);

/// silu(gate) * up as q8_1 blocks, [rows][n / 32]: the walk's silu_mul + quantize_q8_1, the silu in f32.
void glm_read_swiglu(const float* gate, const float* up, void* xq, int64_t n, int64_t rows, void* stream);

/// The chunk's weight multiply (maya::kernels::mmq_tc behind the family's backend seam): one activation copy a q8_1
/// buffer, then any number of matrices over it.
bool glm_read_mm_supported(int type, const void* w, int64_t n_in);
size_t glm_read_mm_bytes(int64_t n_in, int64_t rows);
void glm_read_mm_prepare(const void* xq, void* xt, int64_t n_in, int64_t rows, void* stream);
void glm_read_mm(int type, const void* w, const void* xt, float* y, int64_t n_in, int64_t n_out, int64_t rows,
                 void* stream);

}  // namespace glimmer::kernels
