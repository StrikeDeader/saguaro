// models/glimmer/kernels/glm_read_metal.cpp - glm_read.hpp's entries on Metal (glm_read_msl.inc; the append shares
// glm_attn_msl.inc's record writer).
#include "glimmer/kernels/glm_read.hpp"

#include "../../../src/kernels/metal/launch.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>

namespace glimmer::kernels {
namespace {
namespace mt = maya::kernels::metal;

const char* const kAttnSource =
#include "glm_attn_msl.inc"
    ;
const char* const kReadSource =
#include "glm_read_msl.inc"
    ;
constexpr int64_t kHeads = 16, kHd = 128, kXtBlock = 64;

// the MSL structs' layouts
struct AppendArgs { const float* k; const float* v; GlmReadDst d; int64_t pos0; uint32_t rows, n_kv, hd; };
struct AttnArgs { GlmReadKv kv; const float* q; float* out; int64_t pos0, window; uint32_t m, n_heads, n_kv; float scale; float* state; int64_t from, to; };
struct DecodeArgs { const maya::kernels::GlmKvView* views; const float* q; float* partials; uint32_t rows, n_heads, n_kv, splits; float scale; };
struct PrepArgs { const void* xq; void* xt; uint32_t blocks; };
struct MmArgs { const void* w; const void* xt; float* y; uint64_t wrow, xrow; uint32_t n_in, n_out, rows; };
static_assert(sizeof(GlmReadDst) == 72 && sizeof(GlmReadKv) == 104);

constexpr int64_t kSliceKeys = 512;   // a slice's keys at least

/// A stream's room for the rows' max and sums between two slices (8 floats a row and head); streams are few and stay.
float* slice_state(void* stream, int64_t rows) {
    struct Room { float* p = nullptr; int64_t rows = 0; };
    static std::mutex mu;
    static std::map<void*, Room> rooms;
    std::lock_guard lk(mu);
    Room& r = rooms[stream];
    if (r.rows < rows) {   // (a smaller one may still be in use: it is left)
        void* p = nullptr;
        mt::check("glm_read_attn: state", mt::gpu::malloc_device(&p, (size_t) rows * 8 * sizeof(float)));
        r = {(float*) p, rows};
    }
    return r.p;
}
}  // namespace

bool glm_read_supported(int64_t gqa, int64_t head_dim, int fmt_ring, int fmt_global) {
    const auto ok = [](int f) { return f == maya::kernels::kGlmKvF16 || f == kGlmKvInt4G32; };
    return gqa == kHeads && head_dim == kHd && ok(fmt_ring) && ok(fmt_global);
}

void glm_read_append(const float* k, const float* v, const GlmReadDst& dst, int64_t pos0, int64_t m, int64_t n_kv, int64_t head_dim,
                     void* stream) {
    const AppendArgs a{k, v, dst, pos0, (uint32_t) m, (uint32_t) n_kv, (uint32_t) head_dim};
    mt::launch("glm_attn", kAttnSource, "read_append", a, {(uint32_t) ((m * n_kv * 2 + 3) / 4)}, 128, stream);
    mt::sync("glm_read_append", stream);
}

void glm_read_attn(const GlmReadKv& kv, const float* q, float* out, int64_t pos0, int64_t m, int64_t n_heads, int64_t n_kv,
                   int64_t head_dim, int64_t window, void* stream) {
    if (n_heads != n_kv * kHeads || head_dim != kHd) throw std::invalid_argument("glm_read_attn: 16 heads of 128");
    AttnArgs a{kv, q, out, pos0, window, (uint32_t) m, (uint32_t) n_heads, (uint32_t) n_kv, (float) (1.0 / std::sqrt((double) head_dim)), nullptr, 0, kv.len};
    const auto go = [&] {
        mt::launch("glm_read", kReadSource, kv.fmt == kGlmKvInt4G32 ? "read_attn_int4" : "read_attn_f16", a,
                   {(uint32_t) ((m + 7) / 8), (uint32_t) (2 * n_kv)}, 256, stream);
    };
    const auto st = (mt::gpu::Stream) stream;
    if (window > 0 || kv.len <= 4 * kSliceKeys) go();
    else {   // every earlier position is read: slices of keys, a command buffer each, the same bits at any cut
        const double rows = (double) ((m + 7) / 8 * 8 * n_kv);
        a.state = slice_state(stream, std::max<int64_t>(m, 256) * n_heads);
        mt::check("glm_read_attn", mt::gpu::metal::submit(st));
        for (a.from = 0; a.from < kv.len; a.from = a.to) {
            const int64_t keys = std::max(kSliceKeys, (int64_t) (mt::gpu::metal::units_per_buffer(st) / rows) / 32 * 32);
            a.to = kv.len - a.from <= keys + keys / 4 ? kv.len : a.from + keys;
            go();
            mt::check("glm_read_attn", mt::gpu::metal::submit(st, rows * (double) (a.to - a.from)));
        }
    }
    mt::sync("glm_read_attn", stream);
}

bool glm_read_split_supported(int, int) { return false; }
void glm_read_attn_split(const GlmReadKv&, const float*, float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_attn_split: no Metal form");
}
void glm_read_swiglu(const float* gate, const float* up, void* xq, int64_t n, int64_t rows, void* stream) {
    if (n % 32 != 0) throw std::invalid_argument("glm_read_swiglu: whole blocks of 32");
    maya::kernels::swiglu(gate, up, nullptr, xq, n, rows, stream);
}

bool glm_decode_supported(const maya::kernels::GlmAttnShapes& s, int fmt) {
    return s.gqa() == kHeads && s.head_dim == kHd && (fmt == maya::kernels::kGlmKvF16 || fmt == kGlmKvInt4G32);
}
void glm_decode_partials(const maya::kernels::GlmKvView* views, const float* q, float* partials, const maya::kernels::GlmAttnShapes& s,
                         int fmt, int64_t splits, void* stream) {
    const DecodeArgs a{views, q, partials, (uint32_t) s.rows, (uint32_t) s.n_heads, (uint32_t) s.n_kv, (uint32_t) splits,
                       (float) (1.0 / std::sqrt((double) kHd))};
    mt::launch("glm_read", kReadSource, fmt == kGlmKvInt4G32 ? "decode_partials_int4" : "decode_partials_f16", a,
               {(uint32_t) ((s.rows + 7) / 8 * s.n_kv), (uint32_t) splits}, (uint32_t) (64 * std::min<int64_t>(8, s.rows)), stream);
}

bool glm_read_mm_supported(int type, const void*, int64_t n_in) { return type == maya::kernels::kQ4_K && n_in % 256 == 0; }
size_t glm_read_mm_bytes(int64_t n_in, int64_t rows) { return (size_t) (n_in / 32 * kXtBlock * rows); }
void glm_read_mm_prepare(const void* xq, void* xt, int64_t n_in, int64_t rows, void* stream) {
    const int64_t blocks = n_in / 32 * rows;
    mt::launch("glm_read", kReadSource, "read_prepare", PrepArgs{xq, xt, (uint32_t) blocks}, {(uint32_t) ((blocks + 255) / 256)}, 256, stream);
    mt::sync("glm_read_mm_prepare", stream);
}
void glm_read_mm(int type, const void* w, const void* xt, float* y, int64_t n_in, int64_t n_out, int64_t rows, void* stream) {
    if (!glm_read_mm_supported(type, w, n_in)) throw std::invalid_argument("glm_read_mm: Q4_K only on Metal");
    const MmArgs a{w, xt, y, maya::kernels::weight_bytes(type, n_in, 1), (uint64_t) (n_in / 32 * kXtBlock), (uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows};
    mt::launch("glm_read", kReadSource, "read_mm_q4k", a, {(uint32_t) ((n_out + 63) / 64), (uint32_t) ((rows + 31) / 32)}, 128, stream);
    mt::sync("glm_read_mm", stream);
}

}  // namespace glimmer::kernels
