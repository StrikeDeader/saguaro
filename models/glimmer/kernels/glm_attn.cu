// models/glimmer/kernels/glm_attn.cu - the family's attention entries' CUDA / HIP backend (GL0.3a), ONE
// source for nvcc and hipcc (the tree's nemochonk gdp.cu / hy4_kernels.cu pattern): the RoPE step, the
// ring and global appends in every format (Meta's INT4-g32 through the shared MAYA_HD quantisers), the
// INT4-g32 split-K decode (glimmer_decode_body.cuh's bodies instantiated with the family's loader) and
// the fused step that chains them with the shared kernels (maya::kernels: the QK-norm, the routing
// decode's non-INT4 formats, the output gate).  The CPU twin (glm_attn_cpu.cpp) carries the same API
// and the ref.py op order; the API's contracts live in glm_attn.hpp.
//
// The record BITS are shared: every quantiser here is the MAYA_HD one (glm_kv_fmt.hpp's INT4 group
// quantiser, maya::kernels::glm_int8_quant_value + glm_int8_scale_bits), and the RoPE's theta walk
// multiplies the host-computed ts bits - so an append writes the same bytes on every backend and the
// decode sees the same values.  The reductions are the house's per-backend ones (the warp-summed f32
// dot, the f32 online softmax, the TC path's FP16-staged operands with F32 sums); the goldens hold the
// CPU twin, the card batch (G2's KL) measures this file's gap.
//
// The INT4 decode routes like the shared one (glm_decode_tc_ok's shape, duplicated here because the
// shared TU's copy is internal to it): the warp path on every class, the FP16-TC path where the device
// has the matrix cores and the format stages (Meta's codes dequantise to FP16-staged operands like any
// other format).  Unknown capability = the portable kernel + the engine's one log line (D-005).
//
// No llama.cpp source is lifted here, so this file carries no MIT notice (the native_flash_attn.cu
// rule: a lifted kernel keeps its notice).
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_read.hpp"

#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_decode_body.cuh"
#include "saguaro/kernels/glimmer_prefill_body.cuh"
#include "saguaro/kernels/rdna_device.hpp"
#if defined(MAYA_USE_HIP)
#include "glm_rdna4.cuh"
#endif

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace glimmer::kernels {
namespace {

using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvSpan;
using maya::kernels::GlmKvView;
using maya::kernels::kGlmKvF16;
using maya::kernels::kGlmKvF32;
using maya::kernels::kGlmKvInt8G32;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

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

// The views array is checked host-side only where the host can read it: a caller that staged its views in
// device memory (glm_attn_decode_step's backend copy) checked the host staging it copied from, and a host
// read of device memory faults.  Pinned, managed and plain host memory read fine (the tests' vectors).
bool views_host_readable(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();   // an unregistered host pointer on an older runtime: host memory
        return true;
    }
    return a.type != cudaMemoryTypeDevice;
}

void need_views(const GlmKvView* views, int64_t units, int fmt, int64_t head_dim) {
    if (!views) throw std::invalid_argument("glimmer attention: null views");
    if (!views_host_readable(views)) return;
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
    if (!views_host_readable(views)) return;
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

// The FP16-matrix-core devices, once per device (the shared TU's tc_device_ok's shape, duplicated because
// that copy is internal to it): CUDA takes the compute capability, HIP the gcnArchName against the
// gfx11 / gfx12 lists the WMMA bodies exist for.
bool tc_device_ok() {
#if defined(MAYA_USE_HIP)
#if !defined(MAYA_HAS_WMMA) || !MAYA_HAS_WMMA
    return false;   // (an RDNA2-only build: no WMMA bodies compiled)
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        c = 2;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            for (const char* arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"})
                if (std::strncmp(prop.gcnArchName, arch, 7) == 0 &&
                    (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':'))
                    c = 1;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 1;
#endif
#else
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;
#endif
}

/// The family's loader: Meta's INT4-g32 record (glm_kv_fmt.hpp) into glimmer_decode_body.cuh's
/// templated decode bodies.  The fmt argument the kernels carry is kGlmKvInt4G32; the loader ignores it.
struct Int4Loader {
    MAYA_HD static float load(const void* rec, maya::kernels::GlmKvFmt, int64_t head_dim, int64_t d) {
#if defined(__CUDA_ARCH__)
        // glm_int4_g32_load with the group's two FP16 fields read as one word and converted in hardware
        const uint8_t* r = (const uint8_t*) rec;
        const int g = (int) d >> 5, i = (int) d & 31;
        const uint32_t q = (r[g * 16 + (i >> 1)] >> (4 * (i & 1))) & 0xFu;
        const uint32_t meta = *(const uint32_t*) (r + (head_dim >> 1) + 4 * g);
        return ((float) q + __half2float(__ushort_as_half((unsigned short) (meta >> 16)))) *
               __half2float(__ushort_as_half((unsigned short) meta));
#elif defined(__HIP_DEVICE_COMPILE__)
        const uint8_t* r = (const uint8_t*) rec;
        const int g = (int) d >> 5, i = (int) d & 31;
        const uint32_t q = (r[g * 16 + (i >> 1)] >> (4 * (i & 1))) & 0xFu;
        const uint32_t meta = *(const uint32_t*) (r + (head_dim >> 1) + 4 * g);
        return ((float) q + (float) __builtin_bit_cast(_Float16, (unsigned short) (meta >> 16))) *
               (float) __builtin_bit_cast(_Float16, (unsigned short) meta);
#else
        return glm_int4_g32_load(rec, head_dim, d);
#endif
    }
};

__device__ __forceinline__ float glm_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ---- the RoPE: one warp per row; a lane takes pairs lane, lane+32, ... and walks theta to them in
// f32 (ref.py's sequential order - never pos*ts^i), rotating every head's consecutive pair in place.
// The CPU twin's numerics (review S2 / F1): each pair's cos / sin is the f64 trig of the f32 theta rounded
// once (glm_rope_table - cosf / sinf differ by an ulp or two, and take their slow path at 1M positions;
// the device f64 trig is not correctly rounded either, so a value may land 1 f32 ulp from the host's), and
// the products are rounded on their own before the add (nvcc / hipcc contract them into an FMA; the CPU
// backend builds -ffp-contract=off) - the rotation on a cos / sin is the twin's bit for bit ----
__global__ void glm_rope_kernel(float* __restrict__ x, const int64_t* __restrict__ pos, int64_t rows,
                                int64_t heads, int64_t hd, float ts) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const int64_t lane = threadIdx.x & 31;
    const int64_t npairs = hd / 2;
    float theta = (float) pos[row];
    for (int64_t s = 0; s < lane; ++s) theta = theta * ts;   // walk to pair `lane`
    for (int64_t j = 0; lane + 32 * j < npairs; ++j) {
        if (j > 0)
            for (int64_t s = 0; s < 32; ++s) theta = theta * ts;   // the walk's next 32 pairs
#if defined(MAYA_USE_HIP)
        double sd, cd;
        sincos((double) theta, &sd, &cd);   // one range reduction for both
        const float c = (float) cd, sn = (float) sd;
#else
        const float c = (float) cos((double) theta), sn = (float) sin((double) theta);
#endif
        const int64_t pair = lane + 32 * j;
        for (int64_t h = 0; h < heads; ++h) {
            float* rh = x + (row * heads + h) * hd;
            const float v0 = rh[2 * pair], v1 = rh[2 * pair + 1];
            rh[2 * pair] = __fmul_rn(v0, c) - __fmul_rn(v1, sn);
            rh[2 * pair + 1] = __fmul_rn(v0, sn) + __fmul_rn(v1, c);
        }
    }
}

// ---- the append: one warp per (row, kv head, side) record, the format's quantiser over the lane's
// values (the INT4's one lane per group - the group's 32 values stay in the lane that writes them, so
// the record's bits are the CPU twin's bits) ----
__global__ void glm_append_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                  const GlmAppendPlan* __restrict__ plan, int64_t rows, int64_t n_kv, int64_t hd,
                                  int fmt, int64_t rec) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (w >= rows * n_kv * 2) return;
    const int64_t lane = threadIdx.x & 31;
    const int64_t row = w / (n_kv * 2), rem = w % (n_kv * 2);
    const int64_t kv = rem / 2, side = rem % 2;
    const float* src = (side ? v : k) + (row * n_kv + kv) * hd;
    char* dst = (char*) (side ? plan[row].v : plan[row].k) + kv * rec;
    switch (fmt) {
        case kGlmKvF32:
            for (int64_t d = lane; d < hd; d += 32) ((float*) dst)[d] = src[d];
            break;
        case kGlmKvF16:
            for (int64_t d = lane; d < hd; d += 32) ((uint16_t*) dst)[d] = maya::kernels::f16_from_f32(src[d]);
            break;
        case kGlmKvInt8G32: {
            float amax = 0.0f;
            for (int64_t d = lane; d < hd; d += 32) amax = fmaxf(amax, fabsf(src[d]));
            amax = glm_warp_max(amax);
            const uint16_t bits = glm_int8_scale_bits(amax);
            const float scale = maya::kernels::f32_from_f16(bits);
            int8_t* codes = (int8_t*) dst;
            for (int64_t d = lane; d < hd; d += 32) maya::kernels::glm_int8_quant_value(src[d], scale, codes + d);
            if (lane == 0) ((uint16_t*) ((uint8_t*) dst + hd))[0] = bits;
            break;
        }
        case kGlmKvInt4G32: {
            const int64_t ng = glm_int4_groups(hd);
            for (int64_t g = lane; g < ng; g += 32)
                glm_int4_quant_group(src + g * 32, (uint8_t*) dst + g * 16,
                                     glm_int4_meta((uint8_t*) dst, hd, g));
            break;
        }
        default:
            break;   // (the host entry refuses an unknown fmt before the launch)
    }
}

// ---- the INT4 decode's merge: one q row per thread, the splits in order (the policy header's; each TU
// carries its own copy - glimmer_decode_body.cuh's note) ----
__global__ void glm_int4_merge_kernel(const float* __restrict__ partials, float* __restrict__ out,
                                      int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa, int64_t splits) {
    // one warp per q row, the lanes over its dimensions: glm_splitk_merge_row's operations in its order
    const int64_t unit = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const int64_t stride = maya::kernels::glm_splitk_partial_stride(gqa, hd);
    const float* p = partials + unit * splits * stride + r * (2 + hd);
    float* o = out + (row * n_heads + kv * gqa + r) * hd;
    __shared__ float wt[maya::kernels::kGlmMaxSplits];
    float m = p[0];
    for (int64_t s = 1; s < splits; ++s) m = fmaxf(m, p[s * stride]);
    for (int64_t s = lane; s < splits; s += 32) wt[s] = expf(p[s * stride] - m);
    __syncthreads();
    float l = 0.0f;
    for (int64_t s = 0; s < splits; ++s) l += p[s * stride + 1] * wt[s];
    for (int64_t d = lane; d < hd; d += 32) {
        float a = 0.0f;
        for (int64_t s = 0; s < splits; ++s) a += p[s * stride + 2 + d] * wt[s];
        o[d] = l > 0.0f ? a / l : 0.0f;
    }
}

#if defined(MAYA_USE_HIP)
#include "glm_decode_rdna4.cuh"
#endif

/// The split-K decode on gfx12's matrix cores, where the card, the shape and the format have it.
bool decode_rdna4(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes, int fmt,
                  int64_t splits, float* partials, void* stream) {
#if defined(MAYA_USE_HIP)
    if (shapes.head_dim != 128 || shapes.gqa() != 16 || (fmt != kGlmKvF16 && fmt != kGlmKvInt4G32) ||
        !maya::kernels::rdna4_device())
        return false;
    const int64_t units = shapes.rows * shapes.n_kv;
    if (!q || !out || !partials) throw std::invalid_argument("glm_kv_decode_splitk: null q, out or partials");
    if (splits < 1 || splits > maya::kernels::kGlmMaxSplits || units > 2147483647LL)
        throw std::invalid_argument("glm_kv_decode_splitk: splits outside [1, kGlmMaxSplits], or the grid too large");
    need_views(views, units, fmt, shapes.head_dim);
    const float scale = (float) (1.0 / std::sqrt((double) shapes.head_dim));
    const dim3 grid((unsigned) units, (unsigned) splits);
    if (fmt == kGlmKvInt4G32)
        glm_decode_rdna4_kernel<true><<<grid, 32, 0, (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, splits, scale);
    else
        glm_decode_rdna4_kernel<false><<<grid, 32, 0, (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, splits, scale);
    check("glm_kv_decode_splitk");
    glm_int4_merge_kernel<<<dim3((unsigned) units, (unsigned) shapes.gqa()), 32, 0, (cudaStream_t) stream>>>(
        partials, out, shapes.n_heads, shapes.n_kv, shapes.head_dim, shapes.gqa(), splits);
    check("glm_kv_decode_splitk:merge");
    sync("glm_kv_decode_splitk", stream);
    return true;
#else
    (void) views; (void) q; (void) out; (void) shapes; (void) fmt; (void) splits; (void) partials; (void) stream;
    return false;
#endif
}

}  // namespace

namespace {
// `pos` as the kernel reads it: on the card, or pinned
void rope_launch(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base, void* stream) {
    const float ts = glm_rope_theta_scale(rope_base, head_dim);
    if (rows > 2147483647LL) throw std::invalid_argument("glm_rope_step: too many rows");
    glm_rope_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, pos, rows, heads, head_dim, ts);
    check("glm_rope_step");
    sync("glm_rope_step", stream);
}
// `plan` on the card
void append_launch(const float* k, const float* v, const GlmAppendPlan* plan, const GlmAttnShapes& shapes, int fmt,
                   const char* what, void* stream) {
    const int64_t blocks = (shapes.rows * shapes.n_kv * 2 + 3) / 4;
    if (blocks > 2147483647LL) throw std::invalid_argument(std::string(what) + ": too many records");
    glm_append_kernel<<<(unsigned) blocks, 128, 0, (cudaStream_t) stream>>>(
        k, v, plan, shapes.rows, shapes.n_kv, shapes.head_dim, fmt, glm_span_stride(shapes, fmt) / shapes.n_kv);
    check(what);
    sync(what, stream);
}
void merge_launch(const float* partials, float* out, const GlmAttnShapes& s, int64_t splits, void* stream) {
    glm_int4_merge_kernel<<<dim3((unsigned) (s.rows * s.n_kv), (unsigned) s.gqa()), 32, 0, (cudaStream_t) stream>>>(
        partials, out, s.n_heads, s.n_kv, s.head_dim, s.gqa(), splits);
    check("glm_decode_splitk:merge");
}
}  // namespace

void glm_merge_partials(const float* partials, float* out, const GlmAttnShapes& shapes, int64_t splits, void* stream) {
    if (splits < 1 || splits > maya::kernels::kGlmMaxSplits) throw std::invalid_argument("glm_merge_partials: splits");
    merge_launch(partials, out, shapes, splits, stream);
}

void glm_rope_step(float* x, const int64_t* pos, int64_t rows, int64_t heads, int64_t head_dim, float rope_base,
                   void* stream) {
    if (rows <= 0) return;
    if (!x || head_dim < 32 || head_dim > 256 || head_dim % 32 != 0 || heads < 1 ||
        !std::isfinite(rope_base) || rope_base <= 0.0f)
        throw std::invalid_argument(
            "glm_rope_step: needs non-null x, heads >= 1, head_dim a multiple of 32 in [32, 256] and a "
            "positive finite rope_base");
    need_pos(pos, rows, "glm_rope_step");
    rope_launch(x, pos, rows, heads, head_dim, rope_base, stream);
}

void glm_ring_append(const float* k, const float* v, const GlmRingStore* stores, const int64_t* pos,
                     const GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    need_dims(shapes);
    if (!k || !v || !stores || !plan || !plan_host)
        throw std::invalid_argument("glm_ring_append: null buffers (the device backend needs the plan staging)");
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
    for (int64_t r = 0; r < shapes.rows; ++r)
        if (!glm_ring_plan(stores[r], shapes, pos[r], &plan_host[r]))
            throw std::invalid_argument("glm_ring_append: a position has no ring slot");
    cudaMemcpyAsync(plan, plan_host, (size_t) shapes.rows * sizeof(GlmAppendPlan), cudaMemcpyHostToDevice,
                    (cudaStream_t) stream);
    check("glm_ring_append:plan");
    append_launch(k, v, plan, shapes, stores[0].fmt, "glm_ring_append", stream);
}

void glm_global_append(const float* k, const float* v, const GlmGlobalStore* stores, const int64_t* pos,
                       const GlmAttnShapes& shapes, GlmAppendPlan* plan, GlmAppendPlan* plan_host, void* stream) {
    need_dims(shapes);
    if (!k || !v || !stores || !plan || !plan_host)
        throw std::invalid_argument(
            "glm_global_append: null buffers (the device backend needs the plan staging)");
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
    for (int64_t r = 0; r < shapes.rows; ++r)
        if (!glm_global_plan(stores[r], shapes, pos[r], &plan_host[r]))
            throw std::invalid_argument(
                "glm_global_append: a position has no room (the tier machinery, GL1.3, parks before the "
                "window fills)");
    cudaMemcpyAsync(plan, plan_host, (size_t) shapes.rows * sizeof(GlmAppendPlan), cudaMemcpyHostToDevice,
                    (cudaStream_t) stream);
    check("glm_global_append:plan");
    append_launch(k, v, plan, shapes, stores[0].fmt, "glm_global_append", stream);
}

void glm_int4_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                            int64_t splits, float* partials, void* stream) {
    need_dims(shapes);
    if (!q || !out || !partials) throw std::invalid_argument("glm_int4_decode_splitk: null q, out or partials");
    if (splits < 1 || splits > maya::kernels::kGlmMaxSplits)
        throw std::invalid_argument("glm_int4_decode_splitk: splits outside [1, kGlmMaxSplits]");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_views(views, units, kGlmKvInt4G32, shapes.head_dim);
    const float scale = (float) (1.0 / std::sqrt((double) shapes.head_dim));
    if (units > 2147483647LL || splits > 65535)
        throw std::invalid_argument("glm_int4_decode_splitk: grid too large");
    if (tc_device_ok()) {
        if (shapes.head_dim <= 128)
            maya::kernels::glm_decode_tc_kernel<Int4Loader, 128><<<dim3((unsigned) units, (unsigned) splits), 32, 0,
                (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                         shapes.gqa(), splits, scale, (maya::kernels::GlmKvFmt) kGlmKvInt4G32);
        else
            maya::kernels::glm_decode_tc_kernel<Int4Loader, 256><<<dim3((unsigned) units, (unsigned) splits), 32, 0,
                (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                         shapes.gqa(), splits, scale, (maya::kernels::GlmKvFmt) kGlmKvInt4G32);
    } else {
        const int64_t rows_units = units * shapes.gqa();
        if (rows_units > 2147483647LL)
            throw std::invalid_argument("glm_int4_decode_splitk: grid too large");
        maya::kernels::glm_decode_warp_kernel<Int4Loader><<<dim3((unsigned) rows_units, (unsigned) splits), 32, 0,
            (cudaStream_t) stream>>>(views, q, partials, shapes.n_heads, shapes.n_kv, shapes.head_dim,
                                     shapes.gqa(), splits, scale, (maya::kernels::GlmKvFmt) kGlmKvInt4G32);
    }
    check("glm_int4_decode_splitk");
    merge_launch(partials, out, shapes, splits, stream);
    sync("glm_int4_decode_splitk", stream);
}

void glm_kv_decode_splitk(const GlmKvView* views, const float* q, float* out, const GlmAttnShapes& shapes,
                          int fmt, int64_t splits, float* partials, void* stream) {
    need_fmt(fmt);
    if (decode_rdna4(views, q, out, shapes, fmt, splits, partials, stream)) return;
    if (glm_decode_supported(shapes, fmt)) {
        need_dims(shapes);
        if (!q || !out || !partials) throw std::invalid_argument("glm_kv_decode_splitk: null q, out or partials");
        if (splits < 1 || splits > maya::kernels::kGlmMaxSplits)
            throw std::invalid_argument("glm_kv_decode_splitk: splits outside [1, kGlmMaxSplits]");
        need_views(views, shapes.rows * shapes.n_kv, fmt, shapes.head_dim);
        glm_decode_partials(views, q, partials, shapes, fmt, splits, stream);
        merge_launch(partials, out, shapes, splits, stream);
        sync("glm_kv_decode_splitk", stream);
        return;
    }
    if (fmt == kGlmKvInt4G32) {
        glm_int4_decode_splitk(views, q, out, shapes, splits, partials, stream);
        return;
    }
    maya::kernels::glimmer_attn_decode_splitk(views, q, out, shapes, (maya::kernels::GlmKvFmt) fmt, splits,
                                              partials, stream);
}

void glm_int4_prefill(const GlmKvView* views, const float* q, float* out,
                      const maya::kernels::GlmPrefillShapes& shapes, int64_t base, int64_t window,
                      void* stream) {
    need_prefill_dims(shapes);
    if (!q || !out) throw std::invalid_argument("glm_int4_prefill: null q or out");
    if (base < 0) throw std::invalid_argument("glm_int4_prefill: a negative base position");
    if (window < 0) throw std::invalid_argument("glm_int4_prefill: a negative window (0 is causal-only)");
    const int64_t units = shapes.rows * shapes.n_kv;
    need_prefill_views_int4(views, units, shapes.head_dim, base, shapes.chunk);
    const float scale = (float) (1.0 / std::sqrt((double) shapes.head_dim));
    const int64_t gqa = shapes.gqa();
    // the TC path needs the FP16 matrix cores and a GQA group that fits the 16-row tile; Meta's codes
    // dequantise to FP16-staged operands like any other format (the decode's INT4 routing's shape)
    const bool tc = gqa <= 16 && tc_device_ok();
    if (tc) {
        if (units > 2147483647LL || shapes.chunk > 65535)
            throw std::invalid_argument("glm_int4_prefill: grid too large");
        maya::kernels::glm_prefill_tc_kernel<Int4Loader>
            <<<dim3((unsigned) units, (unsigned) shapes.chunk), 32, 0, (cudaStream_t) stream>>>(
                views, q, out, shapes.n_heads, shapes.n_kv, shapes.head_dim, gqa, shapes.chunk, base, window,
                scale, (maya::kernels::GlmKvFmt) kGlmKvInt4G32);
    } else {
        const int64_t qrows = units * shapes.chunk * gqa;
        if (qrows > 2147483647LL)
            throw std::invalid_argument("glm_int4_prefill: grid too large");
        maya::kernels::glm_prefill_warp_kernel<Int4Loader>
            <<<dim3((unsigned) qrows), 32, 0, (cudaStream_t) stream>>>(
                views, q, out, shapes.n_heads, shapes.n_kv, shapes.head_dim, gqa, shapes.chunk, base, window,
                scale, (maya::kernels::GlmKvFmt) kGlmKvInt4G32);
    }
    check("glm_int4_prefill");
    sync("glm_int4_prefill", stream);
}

void glm_kv_prefill(const GlmKvView* views, const float* q, float* out,
                    const maya::kernels::GlmPrefillShapes& shapes, int fmt, int64_t base, int64_t window,
                    void* stream) {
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
    need_dims(shapes);
    need_fmt(fmt);
    if (!q || !k || !v || !gate || !q_norm_w || !k_norm_w || !attn_out || !gated_out)
        throw std::invalid_argument("glm_attn_decode_step: null buffer");
    const bool staged = bufs.pos_card != nullptr;
    if (!bufs.q_normed || !bufs.k_normed || !bufs.views || !bufs.plan || !bufs.partials ||
        (!staged && (!bufs.views_host || !bufs.plan_host)))
        throw std::invalid_argument(
            "glm_attn_decode_step: null scratch (the device backend needs the views / plan staging)");
    if (staged && splits == 0) throw std::invalid_argument("glm_attn_decode_step: a staged step needs its split count");
    if (!staged) need_pos(pos, shapes.rows, "glm_attn_decode_step");
    if (!std::isfinite(eps) || eps < 0.0f)
        throw std::invalid_argument("glm_attn_decode_step: needs a finite eps >= 0");
    if (is_local && ((!staged && !rings) || !std::isfinite(rope_base) || rope_base <= 0.0f))
        throw std::invalid_argument(
            "glm_attn_decode_step: a local layer needs the ring stores and a positive rope_base");
    if (!is_local && !staged && !globals)
        throw std::invalid_argument("glm_attn_decode_step: a global layer needs the global stores");
    if (splits != 0 && (splits < 1 || splits > maya::kernels::kGlmMaxSplits))
        throw std::invalid_argument("glm_attn_decode_step: splits outside [1, kGlmMaxSplits] (0 is the policy)");
    for (int64_t r = 0; !staged && r < shapes.rows; ++r) {
        const int st_fmt = is_local ? rings[r].fmt : globals[r].fmt;
        if (st_fmt != fmt) throw std::invalid_argument("glm_attn_decode_step: a store's format != fmt");
    }
    const void* scratch[] = {bufs.q_normed, bufs.k_normed, bufs.views, bufs.partials};
    const void* io[] = {q, k, v, gate, attn_out, gated_out, sig_out};
    for (const void* s : scratch)
        for (const void* p : io)
            if (s && p && s == p)
                throw std::invalid_argument("glm_attn_decode_step: scratch aliases an input / output");

    // 1. the QK-norm (the shared kernel), q and k into the step's scratch
    maya::kernels::glimmer_qk_rms_norm(q, q_norm_w, bufs.q_normed, shapes.rows * shapes.n_heads, shapes.head_dim,
                                       eps, stream);
    maya::kernels::glimmer_qk_rms_norm(k, k_norm_w, bufs.k_normed, shapes.rows * shapes.n_kv, shapes.head_dim,
                                       eps, stream);

    // 2. the RoPE (the local layers only), in place on the scratch
    if (is_local && staged) {
        rope_launch(bufs.q_normed, bufs.pos_card, shapes.rows, shapes.n_heads, shapes.head_dim, rope_base, stream);
        rope_launch(bufs.k_normed, bufs.pos_card, shapes.rows, shapes.n_kv, shapes.head_dim, rope_base, stream);
    } else if (is_local) {
        glm_rope_step(bufs.q_normed, pos, shapes.rows, shapes.n_heads, shapes.head_dim, rope_base, stream);
        glm_rope_step(bufs.k_normed, pos, shapes.rows, shapes.n_kv, shapes.head_dim, rope_base, stream);
    }

    // 3. the append (the ring or the global store), then the depth bookkeeping
    if (staged) {
        append_launch(bufs.k_normed, v, bufs.plan, shapes, fmt, "glm_attn_decode_step:append", stream);
    } else if (is_local) {
        glm_ring_append(bufs.k_normed, v, rings, pos, shapes, bufs.plan, bufs.plan_host, stream);
    } else {
        glm_global_append(bufs.k_normed, v, globals, pos, shapes, bufs.plan, bufs.plan_host, stream);
        for (int64_t r = 0; r < shapes.rows; ++r) {
            const int64_t n = pos[r] + 1;
            if (globals[r].n < n) globals[r].n = n;
        }
    }

    // 4. the views: resolved host-side, staged, copied to the backend space the decode reads
    if (!staged) {
        if (is_local)
            glm_ring_views(rings, pos, shapes, shapes.rows, bufs.views_host);
        else
            glm_global_views(globals, shapes, shapes.rows, bufs.views_host);
        need_views(bufs.views_host, shapes.rows * shapes.n_kv, fmt, shapes.head_dim);   // the decode's checks, on the staging
        cudaMemcpyAsync(bufs.views, bufs.views_host, (size_t) shapes.rows * shapes.n_kv * sizeof(GlmKvView),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream);
        check("glm_attn_decode_step:views");
    }

    // 5. the split count: given, or the policy over the longest view
    int64_t nsplits = splits;
    if (nsplits == 0) {
        nsplits = 1;
        for (int64_t u = 0; u < shapes.rows * shapes.n_kv; ++u)
            nsplits = std::max(nsplits, maya::kernels::glimmer_attn_splits_for(bufs.views_host[u].len));
    }

    // 6. the decode over the resolved views (the routing entry: INT4 -> the family's, else shared)
    glm_kv_decode_splitk(bufs.views, bufs.q_normed, attn_out, shapes, fmt, nsplits, bufs.partials, stream);

    // 7. the output gate (the shared kernel)
    maya::kernels::glimmer_out_gate(attn_out, gate, sig_out, gated_out,
                                    shapes.rows * shapes.n_heads * shapes.head_dim, stream);
}

}  // namespace glimmer::kernels