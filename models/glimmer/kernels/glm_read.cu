// models/glimmer/kernels/glm_read.cu - see glm_read.hpp.  One warp takes one position's 16 query heads (the mma's 16
// rows) and streams the keys in tiles of 32 that its block shares; online softmax in the registers.  A HIP
// build takes the attention from glm_read_rdna4.cuh and shares the rest.
#include "glimmer/kernels/glm_read.hpp"

#include "glimmer/kernels/glm_attn.hpp"

#include "saguaro/kernels/mmvq_tc.hpp"
#include "saguaro/kernels/rdna_device.hpp"
#include "saguaro/kernels/rdna_wmma.hpp"
#include "glm_rdna4.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

namespace glimmer::kernels {

namespace {

using maya::kernels::GlmKvView;

constexpr int kHd = 128, kHeads = 16;
constexpr int kTile = 32;      // keys a step
constexpr int kBlockPos = 8;   // positions (warps) a block; two blocks of 128 registers a thread fill a T4's SM

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- the append: a warp a record (position, K/V head, side), the store's own quantisers
__global__ void read_append_kernel(const float* __restrict__ k, const float* __restrict__ v, GlmReadDst d,
                                   int64_t pos0, int64_t m, int64_t n_kv, int64_t hd) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (w >= m * n_kv * 2) return;
    const int64_t lane = threadIdx.x & 31, row = w / (n_kv * 2), kv = (w / 2) % n_kv, side = w & 1;
    const float* src = (side ? v : k) + (row * n_kv + kv) * hd;
    const int64_t p = pos0 + row;
    char* dst = p < d.split ? (char*) (side ? d.va : d.ka) + (d.ring > 0 ? p % d.ring : p - d.base) * d.stride
                            : (char*) (side ? d.vb : d.kb) + (p - d.split) * d.stride;
    dst += kv * (d.stride / n_kv);
    if (d.fmt == kGlmKvInt4G32) {
        const int64_t ng = glm_int4_groups(hd);
        for (int64_t g = lane; g < ng; g += 32)
            glm_int4_quant_group(src + g * 32, (uint8_t*) dst + g * 16, glm_int4_meta((uint8_t*) dst, hd, g));
    } else {
        for (int64_t i = lane; i < hd; i += 32) ((uint16_t*) dst)[i] = maya::kernels::f16_from_f32(src[i]);
    }
}

#if defined(__HIPCC__)
#include "glm_read_rdna4.cuh"
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ uint32_t bits(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// d (16 x 8 f32) += A (16 x 16 f16) * B (16 x 8 f16), as two k8 halves: the k16 form starts at compute capability 8.0
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const uint32_t b[2] = {b0, b1};
#pragma unroll
    for (int h = 0; h < 2; ++h)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[2 * h]), "r"(a[2 * h + 1]), "r"(b[h]));
}

__device__ __forceinline__ const char* rec(const void* r0, const void* r1, const void* r2, const GlmReadKv& kv,
                                           int64_t i) {
    const int64_t e0 = kv.end[0], e1 = kv.end[1];
    const void* const r = i < e0 ? r0 : i < e1 ? r1 : r2;
    return (const char*) r + (i - (i < e0 ? 0 : i < e1 ? e0 : e1)) * kv.stride;
}
__device__ __forceinline__ const char* rec_k(const GlmReadKv& kv, int64_t i) { return rec(kv.k[0], kv.k[1], kv.k[2], kv, i); }
__device__ __forceinline__ const char* rec_v(const GlmReadKv& kv, int64_t i) { return rec(kv.v[0], kv.v[1], kv.v[2], kv, i); }

// Eight values of an INT4-g32 record from d8 on, as FP16 (the loader's (q + offset) * scale)
__device__ __forceinline__ void int4_eight(const char* r, int d8, half (&h)[8]) {
    const uint32_t c = *(const uint32_t*) (r + d8 / 2), meta = *(const uint32_t*) (r + kHd / 2 + 4 * (d8 / 32));
    const float sc = __half2float(__ushort_as_half((unsigned short) meta));
    const float off = __half2float(__ushort_as_half((unsigned short) (meta >> 16)));
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = __float2half(((float) ((c >> (4 * j)) & 15u) + off) * sc);
}

// Four 8 x 8 FP16 tiles into mma B fragments: lane l gives the address of tile l / 8's row l % 8.  Trans: the rows
// are the mma's k (V: keys down), else its n (K).
template <bool Trans>
__device__ __forceinline__ void ldmatrix(uint32_t (&b)[4], const int4* row) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(row);
    if (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}

// Where a tile keeps 8 values (16 bytes): the 8 keys an ldmatrix reads together stand in 8 different bank groups.
// Unskewed, every load is an 8-way bank conflict (3-4x the whole kernel's time on a T4).
__device__ __forceinline__ int slot(int key, int o) { return key * (kHd / 8) + (o ^ (key & 7)); }

// The tile's K and V, [key][dim] FP16 through slot(), a thread 8 values at a time; keys past the end are zero
template <bool Int4>
__device__ __forceinline__ void stage(const GlmReadKv& kv, int64_t i0, int64_t kvo, int4* sk, int4* sv, int t) {
    for (int u = t; u < kTile * (kHd / 8) * 2; u += 32 * kBlockPos) {
        const int o = u % (kHd / 8), key = (u / (kHd / 8)) % kTile, side = u / (kTile * (kHd / 8));
        int4 x = make_int4(0, 0, 0, 0);
        if (i0 + key < kv.len) {
            const char* const r = (side ? rec_v(kv, i0 + key) : rec_k(kv, i0 + key)) + kvo;
            if (Int4) {
                half h[8];
                int4_eight(r, 8 * o, h);
                x = make_int4((int) bits(make_half2(h[0], h[1])), (int) bits(make_half2(h[2], h[3])),
                              (int) bits(make_half2(h[4], h[5])), (int) bits(make_half2(h[6], h[7])));
            } else {
                x = ((const int4*) r)[o];
            }
        }
        (side ? sv : sk)[slot(key, o)] = x;
    }
}

// One warp over one staged tile: the keys at [lo, hi] scored, the online softmax, the values summed into o.
__device__ __forceinline__ void tile_attend(const int4* smem_k, const int4* smem_v, const uint32_t (&aq)[kHd / 16][4],
                                            int64_t i0, int64_t lo, int64_t hi, float scale, int l,
                                            float (&o)[kHd / 8][4], float (&mx)[2], float (&sum)[2]) {
    const int c2 = 2 * (l & 3);
    float s[kTile / 8][4];
    float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < kTile / 8; ++n) {
        s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < kHd / 16; k += 2) {
            uint32_t b[4];
            ldmatrix<false>(b, smem_k + slot(8 * n + (l & 7), 2 * k + (l >> 3)));
            mma(s[n], aq[k], b[0], b[1]);
            mma(s[n], aq[k + 1], b[2], b[3]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t i = i0 + 8 * n + c2 + (c & 1);
            s[n][c] = i >= lo && i <= hi ? s[n][c] * scale : -INFINITY;
            top[c >> 1] = fmaxf(top[c >> 1], s[n][c]);
        }
    }
    float re[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
        top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
        top[r] = fmaxf(top[r], mx[r]);
        re[r] = mx[r] == top[r] ? 1.0f : expf(mx[r] - top[r]);   // equal covers -inf twice
        mx[r] = top[r];
        sum[r] *= re[r];
    }
    if (__any_sync(0xffffffffu, re[0] != 1.0f || re[1] != 1.0f)) {
#pragma unroll
        for (int n = 0; n < kHd / 8; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) o[n][c] *= re[c >> 1];
    }
    // P stands in the A order already: a score tile's two row halves, two tiles of 8 keys a k step
#pragma unroll
    for (int k = 0; k < kTile / 16; ++k) {
        uint32_t ap[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float* f = &s[2 * k + (i >> 1)][2 * (i & 1)];
            const float x = f[0] == -INFINITY ? 0.0f : expf(f[0] - mx[i & 1]);
            const float y = f[1] == -INFINITY ? 0.0f : expf(f[1] - mx[i & 1]);
            sum[i & 1] += x + y;
            ap[i] = bits(__float22half2_rn(make_float2(x, y)));
        }
#pragma unroll
        for (int n = 0; n < kHd / 8; n += 2) {
            uint32_t b[4];
            ldmatrix<true>(b, smem_v + slot(16 * k + 8 * ((l >> 3) & 1) + (l & 7), n + (l >> 4)));
            mma(o[n], ap, b[0], b[1]);
            mma(o[n + 1], ap, b[2], b[3]);
        }
    }
}
#endif

/// A block takes kBlockPos positions, a warp each; grid (position tiles, n_kv).
template <bool Int4>
__global__ __launch_bounds__(32 * kBlockPos, 2) void read_attn_kernel(GlmReadKv kv, const float* __restrict__ q, float* __restrict__ out, int64_t pos0,
                                 int64_t m, int64_t n_heads, int64_t n_kv, int64_t window, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ int4 smem_k[kTile * kHd / 8], smem_v[kTile * kHd / 8];
    const int t = (int) threadIdx.x, l = t & 31, r4 = l >> 2, c2 = 2 * (l & 3);
    const int64_t first = (int64_t) blockIdx.x * kBlockPos, row = first + (t >> 5);
    const bool live = row < m;
    const int64_t kvh = blockIdx.y, kvo = kvh * (kv.stride / n_kv);
    // the warp's queries: A fragments, kept in registers
    uint32_t aq[kHd / 16][4];
    const float* const q0 = q + ((live ? row : m - 1) * n_heads + kvh * kHeads) * kHd;
#pragma unroll
    for (int k = 0; k < kHd / 16; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = *reinterpret_cast<const float2*>(q0 + (r4 + 8 * (i & 1)) * kHd + k * 16 + 8 * (i >> 1) + c2);
            aq[k][i] = bits(__float22half2_rn(f));
        }
    float o[kHd / 8][4];
#pragma unroll
    for (int n = 0; n < kHd / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    // index i of the keys is position kv.pos0 + i; this row sees [lo, hi]
    const int64_t p = pos0 + row, hi = p - kv.pos0;
    const auto low = [&](int64_t at) { return window > 0 && at - window + 1 > kv.pos0 ? at - window + 1 - kv.pos0 : (int64_t) 0; };
    const int64_t lo = low(p);
    const int64_t last = min(first + kBlockPos, m) - 1 + pos0 - kv.pos0;
    for (int64_t i0 = low(pos0 + first); i0 <= last; i0 += kTile) {
        __syncthreads();
        stage<Int4>(kv, i0, kvo, smem_k, smem_v, t);
        __syncthreads();
        if (!live || i0 > hi) continue;
        tile_attend(smem_k, smem_v, aq, i0, lo, hi, scale, l, o, mx, sum);
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
        const float inv = sum[r] > 0.0f ? 1.0f / sum[r] : 0.0f;
        float* const y = out + ((row * n_heads + kvh * kHeads) + r4 + 8 * r) * kHd;
#pragma unroll
        for (int n = 0; n < kHd / 8; ++n)
            *reinterpret_cast<float2*>(y + 8 * n + c2) = make_float2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
    }
#endif
}

// Views over one buffer (a step's cells of one chat) as one run of keys: key i stands at k0 + i * stride below `wrap`,
// from there on at k1.  `at` is each member's own first key in the run.
struct DecodeRun {
    const char *k0, *v0, *k1, *v1;
    int64_t stride, wrap, len;
};

// Which run each of a block's rows reads: lead[w] is the row its run starts at
__device__ __forceinline__ void decode_runs(const GlmKvView* views, int n, DecodeRun* run, int* lead, int64_t* at) {
    for (int w = 0; w < n; ++w) {
        const GlmKvView& x = views[w];
        lead[w] = w, at[w] = 0;
        for (int g = 0; g < w; ++g) {
            const GlmKvView& y = views[g];
            const int64_t st = y.k[0].stride;
            if (lead[g] != g || st <= 0 || x.k[0].stride != st || x.k[1].base != y.k[1].base || x.v[1].base != y.v[1].base) continue;
            const int64_t dk = (const char*) x.k[0].base - (const char*) y.k[0].base;
            const int64_t dv = (const char*) x.v[0].base - (const char*) y.v[0].base;
            if (dk != dv || dk % st != 0) continue;
            int64_t d = dk / st;   // behind the first row: past the ring's end
            if (d < 0 && y.k[1].count > 0) d += ((const char*) y.k[0].base - (const char*) y.k[1].base) / st + y.k[0].count;
            if (d < 0 || d > 64) continue;
            lead[w] = g, at[w] = d;
            break;
        }
        DecodeRun& r = run[lead[w]];
        if (lead[w] == w)
            r = {(const char*) x.k[0].base, (const char*) x.v[0].base, (const char*) x.k[1].base, (const char*) x.v[1].base,
                 x.k[0].stride, INT64_MAX, 0};
        r.len = max(r.len, at[w] + x.len);
        if (x.k[1].count > 0) r.wrap = at[w] + x.k[0].count;
    }
}

/// The decode step's split-K partials (glimmer_splitk.hpp's layout) for up to kBlockPos rows a block, a warp each: rows
/// of one chat share the key tiles, so eight cells unpack the store once.  Grid (row tiles x n_kv, splits).
template <bool Int4>
__global__ __launch_bounds__(32 * kBlockPos, 2) void decode_attn_kernel(const GlmKvView* __restrict__ views,
                                                                        const float* __restrict__ q,
                                                                        float* __restrict__ partials, int64_t rows,
                                                                        int64_t n_heads, int64_t n_kv, int64_t splits,
                                                                        float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ int4 smem_k[kTile * kHd / 8], smem_v[kTile * kHd / 8];
    __shared__ GlmKvView sview[kBlockPos];
    __shared__ DecodeRun srun[kBlockPos];
    __shared__ int slead[kBlockPos];
    __shared__ int64_t sat[kBlockPos];
    const int t = (int) threadIdx.x, l = t & 31, w = t >> 5, r4 = l >> 2, c2 = 2 * (l & 3);
    const int64_t kvh = blockIdx.x % n_kv, first = (int64_t) (blockIdx.x / n_kv) * kBlockPos, split = blockIdx.y;
    const int n = (int) min((int64_t) kBlockPos, rows - first);
    const bool live = w < n;
    if (live && l == 0) sview[w] = views[(first + w) * n_kv + kvh];
    __syncthreads();
    if (t == 0) decode_runs(sview, n, srun, slead, sat);
    __syncthreads();
    uint32_t aq[kHd / 16][4];
    const float* const q0 = q + ((live ? first + w : first) * n_heads + kvh * kHeads) * kHd;
#pragma unroll
    for (int k = 0; k < kHd / 16; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = *reinterpret_cast<const float2*>(q0 + (r4 + 8 * (i & 1)) * kHd + k * 16 + 8 * (i >> 1) + c2);
            aq[k][i] = bits(__float22half2_rn(f));
        }
    float o[kHd / 8][4];
#pragma unroll
    for (int j = 0; j < kHd / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    const int lead = live ? slead[w] : -1;
    const int64_t lo = live ? sat[w] : 0, hi = live ? lo + sview[w].len - 1 : -1;
    for (int g = 0; g < n; ++g) {
        if (slead[g] != g) continue;
        const DecodeRun& run = srun[g];
        const int64_t tiles = (run.len + kTile - 1) / kTile;
        const int64_t end = (split + 1) * tiles / splits;
        for (int64_t tile = split * tiles / splits; tile < end; ++tile) {
            const int64_t i0 = tile * kTile;
            __syncthreads();
            for (int u = t; u < kTile * (kHd / 8) * 2; u += 32 * kBlockPos) {
                const int e = u % (kHd / 8), key = (u / (kHd / 8)) % kTile, side = u / (kTile * (kHd / 8));
                const int64_t i = i0 + key;
                int4 x = make_int4(0, 0, 0, 0);
                if (i < run.len) {
                    const char* const r = i < run.wrap ? (side ? run.v0 : run.k0) + i * run.stride
                                                       : (side ? run.v1 : run.k1) + (i - run.wrap) * run.stride;
                    if (Int4) {
                        half h[8];
                        int4_eight(r, 8 * e, h);
                        x = make_int4((int) bits(make_half2(h[0], h[1])), (int) bits(make_half2(h[2], h[3])),
                                      (int) bits(make_half2(h[4], h[5])), (int) bits(make_half2(h[6], h[7])));
                    } else {
                        x = ((const int4*) r)[e];
                    }
                }
                (side ? smem_v : smem_k)[slot(key, e)] = x;
            }
            __syncthreads();
            if (lead == g && i0 <= hi) tile_attend(smem_k, smem_v, aq, i0, lo, hi, scale, l, o, mx, sum);
        }
    }
    if (!live) return;
    float* const part = partials + (((first + w) * n_kv + kvh) * splits + split) * (kHeads * (2 + kHd));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
        float* const y = part + (r4 + 8 * r) * (2 + kHd);
        if ((l & 3) == 0) *reinterpret_cast<float2*>(y) = make_float2(mx[r], sum[r]);
#pragma unroll
        for (int j = 0; j < kHd / 8; ++j)
            *reinterpret_cast<float2*>(y + 2 + 8 * j + c2) = make_float2(o[j][2 * r], o[j][2 * r + 1]);
    }
#endif
}
#include "glm_read_fp32.cuh"
#include "glm_read_split.cuh"
#endif   // __HIPCC__

/// A warp a 32-value block; native_mmvq's activation block (d, the code-free sum, 32 codes), quantize_q8_1's rule.
__global__ void read_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   uint8_t* __restrict__ xq, int64_t blocks) {
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (b >= blocks) return;
    const int l = threadIdx.x & 31;
    const float g = gate[b * 32 + l], x = g / (1.0f + expf(-g)) * up[b * 32 + l];
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    uint8_t* const o = xq + b * 36;
    const float d = fminf(amax / 127.0f, 65504.0f);
    if (l == 0) {
        ((uint16_t*) o)[0] = maya::kernels::f16_from_f32(d);
        ((uint16_t*) o)[1] = maya::kernels::f16_from_f32(fmaxf(-65504.0f, fminf(65504.0f, sum)));
    }
    ((int8_t*) o + 4)[l] = amax == 0.0f ? (int8_t) 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(x / d)));
}

}  // namespace

void glm_read_swiglu(const float* gate, const float* up, void* xq, int64_t n, int64_t rows, void* stream) {
    if (n % 32 != 0) throw std::invalid_argument("glm_read_swiglu: whole blocks of 32");
    const int64_t blocks = rows * (n / 32);
    read_swiglu_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(gate, up, (uint8_t*) xq, blocks);
    check("glm_read_swiglu");
}

#if !defined(__HIPCC__)
static int device_cc() {
    int dev = 0, maj = 0, mnr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return 0;
    return maj * 10 + mnr;
}
#endif

bool glm_read_supported(int64_t gqa, int64_t head_dim, int fmt_ring, int fmt_global) {
    const auto ok = [](int f) { return f == maya::kernels::kGlmKvF16 || f == kGlmKvInt4G32; };
#if defined(__HIPCC__)
    const bool card = maya::kernels::rdna4_device();
#else
    const bool card = device_cc() >= 61;
#endif
    return card && gqa == kHeads && head_dim == kHd && ok(fmt_ring) && ok(fmt_global);
}

void glm_read_append(const float* k, const float* v, const GlmReadDst& dst, int64_t pos0, int64_t m, int64_t n_kv,
                     int64_t head_dim, void* stream) {
    read_append_kernel<<<(unsigned) ((m * n_kv * 2 + 3) / 4), 128, 0, (cudaStream_t) stream>>>(k, v, dst, pos0, m,
                                                                                              n_kv, head_dim);
    check("glm_read_append");
}

void glm_read_attn(const GlmReadKv& kv, const float* q, float* out, int64_t pos0, int64_t m, int64_t n_heads,
                   int64_t n_kv, int64_t head_dim, int64_t window, void* stream) {
    if (n_heads != n_kv * kHeads || head_dim != kHd) throw std::invalid_argument("glm_read_attn: 16 heads of 128");
    const float scale = (float) (1.0 / std::sqrt((double) head_dim));
#if !defined(__HIPCC__)
    if (device_cc() < 75) {   // no FP16 matrix cores for the kernel below
        const auto go = [&]<bool Int4>() {
            constexpr int P = 8, kKeys = 32;
            const dim3 grid((unsigned) ((m + P - 1) / P), (unsigned) n_kv);
            fp32::attn_kernel<Int4, P, kKeys><<<grid, 32 * P, 0, (cudaStream_t) stream>>>(kv, q, out, pos0, m, n_heads, n_kv, window, scale);
        };
        if (kv.fmt == kGlmKvInt4G32) go.template operator()<true>();
        else go.template operator()<false>();
        return check("glm_read_attn");
    }
#endif
    const dim3 grid((unsigned) ((m + kBlockPos - 1) / kBlockPos), (unsigned) n_kv);
    const auto go = [&]<bool Int4>() {
        read_attn_kernel<Int4><<<grid, 32 * kBlockPos, 0, (cudaStream_t) stream>>>(kv, q, out, pos0, m, n_heads, n_kv,
                                                                                  window, scale);
    };
    if (kv.fmt == kGlmKvInt4G32) go.template operator()<true>();
    else go.template operator()<false>();
    check("glm_read_attn");
}

#if defined(__HIPCC__)
bool glm_read_split_supported(int, int) { return false; }
void glm_read_attn_split(const GlmReadKv&, const float*, float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::runtime_error("glm_read_attn_split: not in this build");
}
#else
static int device_units() {
    int dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 1;
    return n > 0 ? n : 1;
}
bool glm_read_split_supported(int fmt_ring, int fmt_global) {
    return glm_read_supported(kHeads, kHd, fmt_ring, fmt_global) && fmt_global == kGlmKvInt4G32 && device_cc() >= 75;
}
void glm_read_attn_split(const GlmReadKv& kv, const float* q, float* out, float* partials, int64_t room, int64_t pos0,
                         int64_t m, int64_t n_heads, int64_t n_kv, int64_t head_dim, void* stream) {
    if (n_heads != n_kv * kHeads || head_dim != kHd) throw std::invalid_argument("glm_read_attn_split: 16 heads of 128");
    if (kv.fmt != kGlmKvInt4G32 || kv.pos0 != 0 || kv.end[1] != kv.len || kv.len != pos0 + m)
        throw std::invalid_argument("glm_read_attn_split: a global INT4-g32 store that ends at the chunk's last position");
    const int64_t blocks = (m + kSplitPos - 1) / kSplitPos * n_kv;
    if (m < 1 || !partials || blocks > room) throw std::invalid_argument("glm_read_attn_split: the partials' room");
    const int64_t splits = glm_split_count(kv.len, m, n_kv, device_units(), room);
    const float scale = (float) (1.4426950408889634 / std::sqrt((double) head_dim));
    read_split_kernel<<<dim3((unsigned) blocks, (unsigned) splits), 32 * kSplitPos, 0, (cudaStream_t) stream>>>(
        kv, q, partials, pos0, m, n_heads, n_kv, splits, scale);
    check("glm_read_attn_split");
    glm_merge_partials(partials, out, maya::kernels::GlmAttnShapes{m, n_heads, n_kv, head_dim}, splits, stream);
}
#endif

#if defined(__HIPCC__)   // (glm_decode_rdna4.cuh has the step's attention, routed in glm_attn.cu)
bool glm_decode_supported(const maya::kernels::GlmAttnShapes&, int) { return false; }
void glm_decode_partials(const GlmKvView*, const float*, float*, const maya::kernels::GlmAttnShapes&, int, int64_t, void*) {
    throw std::runtime_error("glm_decode_partials: not in this build");
}
#else
bool glm_decode_supported(const maya::kernels::GlmAttnShapes& s, int fmt) {
    return glm_read_supported(s.gqa(), s.head_dim, fmt, fmt);
}

void glm_decode_partials(const GlmKvView* views, const float* q, float* partials, const maya::kernels::GlmAttnShapes& s,
                         int fmt, int64_t splits, void* stream) {
    const float scale = (float) (1.0 / std::sqrt((double) s.head_dim));
    if (device_cc() < 75) {
        const auto go = [&]<int P, int kKeys>() {
            const dim3 grid((unsigned) ((s.rows + P - 1) / P * s.n_kv), (unsigned) splits);
            if (fmt == kGlmKvInt4G32)
                fp32::decode_kernel<true, P, kKeys><<<grid, 32 * P, 0, (cudaStream_t) stream>>>(views, q, partials, s.rows, s.n_heads, s.n_kv, splits, scale);
            else
                fp32::decode_kernel<false, P, kKeys><<<grid, 32 * P, 0, (cudaStream_t) stream>>>(views, q, partials, s.rows, s.n_heads, s.n_kv, splits, scale);
        };
        if (s.rows == 1) go.template operator()<1, 8>();
        else if (s.rows == 2) go.template operator()<2, 8>();
        else if (s.rows <= 4) go.template operator()<4, 16>();
        else go.template operator()<8, 32>();
        return check("glm_decode_partials");
    }
    const dim3 grid((unsigned) ((s.rows + kBlockPos - 1) / kBlockPos * s.n_kv), (unsigned) splits);
    if (fmt == kGlmKvInt4G32)
        decode_attn_kernel<true><<<grid, 32 * kBlockPos, 0, (cudaStream_t) stream>>>(views, q, partials, s.rows, s.n_heads,
                                                                                    s.n_kv, splits, scale);
    else
        decode_attn_kernel<false><<<grid, 32 * kBlockPos, 0, (cudaStream_t) stream>>>(views, q, partials, s.rows, s.n_heads,
                                                                                     s.n_kv, splits, scale);
    check("glm_decode_partials");
}

#endif

bool glm_read_mm_supported(int type, const void* w, int64_t n_in) {
    return maya::kernels::mmq_tc_supported(type, w, (int) n_in);
}
size_t glm_read_mm_bytes(int64_t n_in, int64_t rows) { return maya::kernels::mmq_tc_act_bytes((int) n_in, (int) rows); }
void glm_read_mm_prepare(const void* xq, void* xt, int64_t n_in, int64_t rows, void* stream) {
    maya::kernels::mmq_tc_prepare(xq, xt, (int) n_in, (int) rows, stream);
}
void glm_read_mm(int type, const void* w, const void* xt, float* y, int64_t n_in, int64_t n_out, int64_t rows,
                 void* stream) {
    maya::kernels::mmq_tc(type, w, xt, y, (int) n_in, (int) n_out, (int) rows, stream);
}

}  // namespace glimmer::kernels
