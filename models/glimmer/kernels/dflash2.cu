// models/glimmer/kernels/dflash2.cu - the DFlash-2 drafter's CUDA / HIP backend: ONE source for nvcc
// (sm_61+) and hipcc (wave32).  Same formulas and selection order as the CPU backend (dflash2_body.inc),
// but the sums run in f32 (f64 is 1/32 rate on Turing), so values agree to rounding, not bit for bit; the
// top-k's order and the rope table are exact.
//
// The launch shapes are QFN's drafter's (engines/qfn's dflash2.cu) for this geometry: the attention in
// 32-query x 32-key tiles, one block a head for the norms and the ring, the top-k in slices then a merge,
// the walk in one block, the float projections read once for 16 rows.  A shape a tile does not take keeps
// the plain f64 kernel.  The class runs a round on its own stream and syncs once an entry.
//
// THE ROUTE (PLAN-gl-fast-routes.md step 2, under SAGUARO_GLM_MMVQ - off by default, off being today's
// path byte for byte).  The drafter's matrices are quantised and their GEMVs were one thread per
// (row, output) with the weight row's dot in that thread's double - the shape the trunk's gemv_q
// already routes away from.  Now each input is quantised ONCE (q8_1) into the round's scratch and
// every projection reading it goes through maya::kernels::gemv_q (the trunk's routed entry, which
// walks a wide call in row groups); the F32 conv projections and the selector's gate keep the GEMV
// form but run 16 rows a warp in float; and the head call goes through head_q, whose dot is
// routed the same way (step 3).  The drafter only proposes, so the q8_1 rounding is fine (the plan).
//
// Pointer space: device pointers throughout, EXCEPT the target's embedding - df2_embed dequantises
// its rows on the HOST on every backend (linear.hpp's embd_norm precedent, the plan's "Q4_K row
// dequant on the host"; the plan keeps the embedding in host RAM), so it takes host pointers for
// the weights and the tokens here too and copies the gathered rows to the device.  The context's
// taps arrive on the device (the runtime stages and converts them), as do the head's window and
// the round's drafts / probabilities; the class's ring and scratch are cudaMalloc'd.
#include "dflash2.hpp"

#include "head.hpp"

#include "dflash2_body.inc"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::kernels {
namespace {

constexpr int64_t kThreads = 256;    ///< threads per block (the linear / head kernels' shape)
constexpr int64_t kTopkMax = 256;    ///< the gate's top-k ceiling (the top-k kernel's local lists)
constexpr int64_t kRankMax = 256;    ///< the gate's rank ceiling (the walk's local vectors)

}  // namespace

#include "dflash2_host.inc"

namespace {

// ---- the route (PLAN-gl-fast-routes.md step 2).  The drafter's matrices are quantised, so each of
// their inputs is quantised ONCE (q8_1) into the round's scratch and every projection reading that
// input goes through maya::kernels::gemv_q - the trunk's routed entry, which walks a call wider than
// the decode window in row groups (step 1).  The drafter only proposes, so the q8_1 rounding the route
// brings is fine (the plan).  The switch off (its default) is today's path, byte for byte:
// maya::kernels::gemv on the f32 activations, the weight row's dot in that thread's double.  The F32
// weights keep the GEMV form but run whole row blocks a warp (df2_gemv_wide below) instead of
// a double per thread.

/// The drafter's float matrices (the convolutions' projections, the selector's gate): BF16 as the file
/// holds them, or F32.  A warp owns kWideOut outputs for up to kWideRows rows at once, so the weights - far
/// larger than the L2 - are read once for the whole block of rows and each row's x feeds every output.
constexpr int kWideOut = 8, kWideRows = 16;

__device__ __forceinline__ float bf16_dev(uint32_t hi) { return __uint_as_float(hi); }
__device__ __forceinline__ void wide_w4(const float* w, float (&v)[4]) {
    const float4 f = *(const float4*) w;
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}
__device__ __forceinline__ void wide_w4(const uint16_t* w, float (&v)[4]) {
    const uint2 u = *(const uint2*) w;
    v[0] = bf16_dev(u.x << 16); v[1] = bf16_dev(u.x & 0xFFFF0000u);
    v[2] = bf16_dev(u.y << 16); v[3] = bf16_dev(u.y & 0xFFFF0000u);
}

template <typename W>
__global__ void df2_gemv_wide_kernel(const W* w, const float* x, float* y, int n_in, int n_out, int rows) {
    const int lane = threadIdx.x & 31;
    const int out0 = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * kWideOut;
    const int row0 = blockIdx.y * kWideRows;
    if (out0 >= n_out) return;
    float acc[kWideOut][kWideRows];
    const W* wp[kWideOut];
#pragma unroll
    for (int o = 0; o < kWideOut; ++o) {
        wp[o] = w + (size_t) (out0 + o < n_out ? out0 + o : n_out - 1) * (size_t) n_in;
#pragma unroll
        for (int r = 0; r < kWideRows; ++r) acc[o][r] = 0.0f;
    }
    const float* const xb = x + (size_t) row0 * (size_t) n_in;
    const int last = rows - row0 - 1;   // a row past the call re-reads the last one and is not written
    for (int i = lane * 4; i < n_in; i += 128) {
        float wv[kWideOut][4];
#pragma unroll
        for (int o = 0; o < kWideOut; ++o) wide_w4(wp[o] + i, wv[o]);
#pragma unroll
        for (int r = 0; r < kWideRows; ++r) {
            const float4 xv = *(const float4*) (xb + (size_t) (r < last ? r : last) * (size_t) n_in + i);
#pragma unroll
            for (int o = 0; o < kWideOut; ++o)
                acc[o][r] += wv[o][0] * xv.x + wv[o][1] * xv.y + wv[o][2] * xv.z + wv[o][3] * xv.w;
        }
    }
#pragma unroll
    for (int o = 0; o < kWideOut; ++o)
#pragma unroll
        for (int r = 0; r < kWideRows; ++r) {
            float s = acc[o][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0 && out0 + o < n_out && r <= last)
                y[(size_t) (row0 + r) * (size_t) n_out + (size_t) (out0 + o)] = s;
        }
}

#ifndef __HIPCC__
/// The same product on FP16 matrix cores (sm_75+), for BF16 weights: a block is two tiles of 16 outputs by four parts of
/// the inputs over G groups of 8 rows.  x goes through shared memory as FP16 once a block; a lane reads 8 weights (16
/// bytes) of its two rows and spends them over four steps - the inputs' order inside a sum is free.
constexpr int kTcTiles = 2, kTcParts = 4, kTcStep = 32 * kTcParts;   // inputs a block takes at a time

__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    const auto h = [](float v) { return (uint32_t) __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f))); };
    return h(a) | h(b) << 16;
}
__device__ __forceinline__ uint32_t bf16_pair_half(uint32_t u) {
    const half2 h = __floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int G>
__global__ __launch_bounds__(kTcTiles * kTcParts * 32, 2) void df2_gemv_tc_kernel(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ uint4 s_x[kTcParts][G * 8 * 4];   // [part][row][lane & 3]: 8 inputs
    __shared__ float s_sum[kTcTiles * (kTcParts - 1)][G * 4][32];
    const int t = threadIdx.x, l = t & 31, q = l & 3, wid = t >> 5, part = wid % kTcParts, tile = wid / kTcParts;
    const int out0 = (blockIdx.x * kTcTiles + tile) * 16, row0 = blockIdx.y * 8 * G;
    const uint16_t* wp[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) wp[r] = w + (size_t) (out0 + 8 * r + l / 4 < n_out ? out0 + 8 * r + l / 4 : n_out - 1) * n_in + 32 * part + 8 * q;
    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    for (int i = 0; i < n_in; i += kTcStep) {
        const uint4 v[2] = {*reinterpret_cast<const uint4*>(wp[0] + i), *reinterpret_cast<const uint4*>(wp[1] + i)};
        __syncthreads();
        for (int k = t; k < kTcParts * G * 8 * 4; k += kTcTiles * kTcParts * 32) {   // k: 8 inputs of one row
            const int p = k / (G * 32), r = (k / 4) % (G * 8), row = row0 + r;
            uint4 o = make_uint4(0, 0, 0, 0);
            if (row < rows) {
                const float4* const f = reinterpret_cast<const float4*>(x + (size_t) row * n_in + i + 32 * p + 8 * (k & 3));
                const float4 a = f[0], b = f[1];
                o = make_uint4(half_pair(a.x, a.y), half_pair(a.z, a.w), half_pair(b.x, b.y), half_pair(b.z, b.w));
            }
            s_x[p][r * 4 + (k & 3)] = o;
        }
        __syncthreads();
        const uint32_t a[4][2] = {{bf16_pair_half(v[0].x), bf16_pair_half(v[1].x)}, {bf16_pair_half(v[0].y), bf16_pair_half(v[1].y)},
                                  {bf16_pair_half(v[0].z), bf16_pair_half(v[1].z)}, {bf16_pair_half(v[0].w), bf16_pair_half(v[1].w)}};
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const uint4 b4 = s_x[part][g * 32 + l];
            const uint32_t b[4] = {b4.x, b4.y, b4.z, b4.w};
            float(&d)[4] = acc[g];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[s][0]), "r"(a[s][1]), "r"(b[s]));
        }
    }
    if (part != 0) {
#pragma unroll
        for (int k = 0; k < G * 4; ++k) s_sum[tile * (kTcParts - 1) + part - 1][k][l] = acc[k / 4][k % 4];
    }
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int k = 0; k < G * 4; ++k) {
        float s = acc[k / 4][k % 4];
#pragma unroll
        for (int p = 0; p < kTcParts - 1; ++p) s += s_sum[tile * (kTcParts - 1) + p][k][l];
        const int out = out0 + 8 * ((k >> 1) & 1) + l / 4, row = row0 + 8 * (k / 4) + 2 * q + (k & 1);
        if (out < n_out && row < rows) y[(size_t) row * n_out + out] = s;
    }
#endif
}

/// The launch, where the card and the shape take it.  T4, 1664 outputs of 6656 inputs: 90 us for 16 rows against 172,
/// 140 for 32 against 268, 158 for 60 against 456; the inputs' rounding to FP16 is ~8e-4 of the output's RMS.
bool df2_gemv_tc(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows, cudaStream_t s) {
    int dev = 0;
    static int cc[16] = {};
    if (n_in % kTcStep != 0 || (uintptr_t) w % 16 != 0 || (uintptr_t) x % 16 != 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        cc[dev] = maj * 10 + mnr;
    }
    if (cc[dev] < 75) return false;
    const auto go = [&]<int G>() {
        const dim3 grid((unsigned) ((n_out + 16 * kTcTiles - 1) / (16 * kTcTiles)), (unsigned) ((rows + 8 * G - 1) / (8 * G)));
        df2_gemv_tc_kernel<G><<<grid, kTcTiles * kTcParts * 32, 0, s>>>(w, x, y, n_in, n_out, rows);
    };
    if (rows <= 16) go.template operator()<2>();
    else go.template operator()<4>();
    return true;
}
#endif

/// n_in is a multiple of 32 (the gate's), so every four-value read is aligned.
void df2_gemv_wide(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out,
                   int64_t rows, void* stream) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    constexpr int warps = 4;
    const dim3 grid((unsigned) ((n_out + kWideOut * warps - 1) / (kWideOut * warps)),
                    (unsigned) ((rows + kWideRows - 1) / kWideRows));
#ifndef __HIPCC__
    if (type == maya::kernels::kBF16 &&
        df2_gemv_tc((const uint16_t*) w, x, y, (int) n_in, (int) n_out, (int) rows, (cudaStream_t) stream)) {
        check("glimmer::kernels::df2_gemv_wide");
        return sync("glimmer::kernels::df2_gemv_wide", stream);
    }
#endif
    if (type == maya::kernels::kBF16)
        df2_gemv_wide_kernel<<<grid, warps * 32, 0, (cudaStream_t) stream>>>(
            (const uint16_t*) w, x, y, (int) n_in, (int) n_out, (int) rows);
    else
        df2_gemv_wide_kernel<<<grid, warps * 32, 0, (cudaStream_t) stream>>>(
            (const float*) w, x, y, (int) n_in, (int) n_out, (int) rows);
    check("glimmer::kernels::df2_gemv_wide");
    sync("glimmer::kernels::df2_gemv_wide", stream);
}

}  // namespace

namespace {

// ---- the kernels.  The element bodies are the body's GL_DEVICE functions (conv_elem,
// rope_table_row, norm_rope_head, attn_score, attn_softmax, topk_better, cb_dot, select_score,
// select_prob), so the op order is the CPU's by construction.

// The convolution over blocks of `block` rows (one a conversation), conv_elem's sum in f32 (f64 is 1/32 rate on Turing).
__global__ void conv_kernel(const float* x, const float* dyn, int dyn_stride, const float* base,
                            const float* resid, float* out, int rows, int block, int H, int group, int kernel) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * H) return;
    const int r = gid / H, c = gid % H, groups = H / group, g = c / group, rb = r % block;
    const float* dr = dyn + (size_t) r * (size_t) dyn_stride;
    float acc = 0.0f;
    for (int o = 0; o < kernel && o <= rb; ++o)
        acc += (base[(size_t) o * H + c] + dr[o * groups + g]) * x[(size_t) (r - o) * H + c];
    out[gid] = resid != nullptr ? resid[gid] + acc : acc;
}

// One thread per (row, pair): it walks rope_table_row's f32 theta chain to its pair, then the one f64 trig.
__global__ void rope_table_kernel(const int32_t* pos, int rows, float theta, int rope_dim, float* table) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x, half = rope_dim / 2;
    if (gid >= rows * half) return;
    const int r = gid / half, i = gid % half;
    const float ts = powf(theta, (float) (-2.0 / (double) rope_dim));
    float t = (float) pos[r];
    for (int k = 0; k < i; ++k) t = (float) (t * ts);
    float* row = table + (size_t) r * (size_t) rope_dim;
    row[i] = (float) cos((double) t);
    row[half + i] = (float) sin((double) t);
}

/// One head's RMS norm + rope over a block, a thread per value (QFN's norm_rope_qk_kernel): this thread's
/// rotated value.  The block is head_dim threads rounded up to whole warps; d >= head_dim is idle filler.
__device__ __forceinline__ float norm_rope_block(const float* in, const float* gamma, const float* tab,
                                                 int head_dim, float eps, float* red, float* y) {
    const int d = threadIdx.x, half = head_dim / 2, warps = blockDim.x >> 5;
    const float x = d < head_dim ? in[d] : 0.0f;
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < warps; ++w) tot += red[w];
    const float v = d < head_dim ? x * (1.0f / sqrtf(tot / (float) head_dim + eps)) * gamma[d] : 0.0f;
    y[d] = v;
    __syncthreads();
    if (d >= head_dim) return 0.0f;
    const int i = d < half ? d : d - half;
    const float c = tab[i], s = tab[half + i];
    return d < half ? v * c - y[d + half] * s : y[d - half] * s + v * c;
}

/// norm_rope_block's threads: whole warps over the head.
inline int head_threads(int64_t head_dim) { return (int) ((head_dim + 31) / 32 * 32); }

__global__ void norm_rope_qk_kernel(const float* q, const float* k, const float* gq, const float* gk,
                                    const float* table, float* qo, float* ko, int block, int q_block,
                                    int q_heads, int k_heads, int head_dim, float eps) {
    __shared__ float red[8], y[kHeadDimMax];
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    if (isq && r % block >= q_block) return;
    const int ri = isq ? r / block * q_block + r % block : r;   // q holds the first q_block rows of each block alone
    const size_t at = ((size_t) ri * (size_t) (isq ? q_heads : k_heads) + (size_t) (isq ? hh : hh - q_heads)) *
                      (size_t) head_dim;
    const float v = norm_rope_block((isq ? q : k) + at, isq ? gq : gk,
                                    table + (size_t) r * (size_t) head_dim, head_dim, eps, red, y);
    if (d < head_dim) (isq ? qo : ko)[at + (size_t) d] = v;
}

/// Row r belongs to conversation (first + r) / each.
__global__ void kv_ring_kernel(const float* kin, const float* vin, const float* gk,
                               const int32_t* pos, const float* table, Rings krings, Rings vrings,
                               int64_t first, int64_t each, int64_t slots, int rows, int heads, int head_dim, float eps) {
    __shared__ float red[8], y[kHeadDimMax];
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int64_t slot = ((int64_t) pos[r]) % slots, chat = (first + r) / each;
    float* const kring = krings.at[chat];
    float* const vring = vrings.at[chat];
    // the later row wins a slot two rows of the batch share (the CPU loop's order): an earlier row
    // whose slot a later one rewrites writes nothing, so no two blocks race on one slot
    for (int r2 = r + 1; r2 < rows && (first + r2) / each == chat; ++r2)
        if (((int64_t) pos[r2]) % slots == slot) return;
    const size_t from = ((size_t) r * (size_t) heads + (size_t) h) * (size_t) head_dim;
    const size_t at = ((size_t) h * (size_t) slots + (size_t) slot) * (size_t) head_dim;
    const float v = norm_rope_block(kin + from, gk, table + (size_t) r * (size_t) head_dim, head_dim, eps,
                                    red, y);
    if (d >= head_dim) return;
    kring[at + (size_t) d] = v;
    vring[at + (size_t) d] = vin[from + (size_t) d];
}

// ---- the tiled attention (QFN's attn_part_kernel, engines/qfn's dflash2.cu, for any row count): head_dim
// 128 and whole groups of 4 query heads a KV head.  Grid (4-head group x 8-row group of each conversation, key chunk): a block's
// 32 queries share each 32-key tile, S and P V in register tiles, the softmax online in f32; the merge
// joins the chunks' partial sums.
constexpr int kAttnHd = 128;
constexpr int kAttnQs = 132;     ///< the shared tiles' row stride (float4 aligned)
constexpr int kAttnPs = 36;      ///< the transposed probabilities' stride, P[key][query]
constexpr int kAttnPart = 130;   ///< a query's partial: max, sum, then the 128 sums
constexpr int64_t kAttnBlocks = 160;   ///< the blocks the key chunks aim at (4 a T4 SM)

inline bool attn_tiled_ok(int64_t q_heads, int64_t kv_heads, int64_t head_dim) {
    return head_dim == kAttnHd && kv_heads > 0 && (q_heads / kv_heads) % 4 == 0;
}

__global__ void __launch_bounds__(128) attn_part_kernel(const float* q, AttnChats chats, const float* kall,
                                                        const float* vall, int slots, int window, int rows,
                                                        int q_rows, int q_heads, int kv_heads, int chunk,
                                                        bool causal, float* part) {
    __shared__ __align__(16) float Qs[32 * kAttnQs];
    __shared__ __align__(16) float Ks[32 * kAttnQs];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * kAttnPs];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32];
    __shared__ __align__(16) float corr_s[32];
    const int tid = threadIdx.x, hgroups = q_heads / 4;
    const int hg = blockIdx.x % hgroups, rg = blockIdx.x / hgroups, rgroups = (q_rows + 7) / 8;
    const int chat = rg / rgroups, row0 = (rg % rgroups) * 8;
    const float* const kring = chats.k[chat];
    const float* const vring = chats.v[chat];
    const float* const kblk = kall + (size_t) (chat * rows * kv_heads) * kAttnHd;
    const float* const vblk = vall + (size_t) (chat * rows * kv_heads) * kAttnHd;
    const int64_t s = chats.s[chat];
    const int kvh = hg * 4 / (q_heads / kv_heads);
    const int64_t lo = s - (window - 1) > 0 ? s - (window - 1) : 0;   // row 0's oldest key; later rows mask theirs
    const int nctx = (int) (s - lo), nkeys = nctx + rows;
    const int k_begin = blockIdx.y * chunk;
    const int k_end = k_begin + chunk < nkeys ? k_begin + chunk : nkeys;
    float* const pbase = part + ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * 32 * kAttnPart;
    const float scale = 1.0f / sqrtf((float) kAttnHd);
    for (int i = tid; i < 32 * kAttnHd / 4; i += 128) {
        const int a = i >> 5, d4 = i & 31, row = row0 + (a >> 2);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < q_rows) v = ((const float4*) (q + ((size_t) (chat * q_rows + row) * q_heads + hg * 4 + (a & 3)) * kAttnHd))[d4];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *(float4*) &Qs[a * kAttnQs + d4 * 4] = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // P V: queries qg*4 .. +3, dims dg*8 .. +7
    // a tile is 32 keys x 128 dims = 1024 float4: eight a thread, in registers ahead of their use
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, k = k0 + (i >> 5), d4 = i & 31;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k < nctx) v = ((const float4*) (ring + ((size_t) kvh * slots + (size_t) ((lo + k) % slots)) * kAttnHd))[d4];
            else if (k < nkeys) v = ((const float4*) (blk + ((size_t) (k - nctx) * kv_heads + kvh) * kAttnHd))[d4];
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128;
            *(float4*) &Ks[(i >> 5) * kAttnQs + (i & 31) * 4] = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();   // the last tile's V reads are done
        put(kreg);
        fetch(k0, vreg, vring, vblk);
        __syncthreads();
        if (tid < 64) {   // S: 4 queries x 4 keys a thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < kAttnHd; d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *(const float4*) &Qs[(qg * 4 + i) * kAttnQs + d];
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *(const float4*) &Ks[(kg * 4 + j) * kAttnQs + d];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = row0 + (qi >> 2);
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = lo + k > s + row - window;
                    else if (ok) ok = !causal || k - nctx <= row;
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {   // the online softmax: query tid / 4, 8 keys a lane
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            const float m_old = m_s[qi], mn = fmaxf(m_old, tmax);
            const float corr = m_old == -INFINITY ? 0.0f : expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : expf(v[u] - mn);
                Ps[(sub * 8 + u) * kAttnPs + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            __syncthreads();   // every lane has read m_s
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();   // P is complete, every read of the K tile done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        const float4 c4 = *(const float4*) &corr_s[qg_pv * 4];
        const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
        for (int t = 0; t < 32; ++t) {
            const float4 p4 = *(const float4*) &Ps[t * kAttnPs + qg_pv * 4];
            const float4 va = *(const float4*) &Ks[t * kAttnQs + dg_pv * 8];
            const float4 vb = *(const float4*) &Ks[t * kAttnQs + dg_pv * 8 + 4];
            const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
            const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] += pv[i] * vv[j];
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * kAttnPart] = m_s[tid]; pbase[tid * kAttnPart + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) pbase[(qg_pv * 4 + i) * kAttnPart + 2 + dg_pv * 8 + j] = O[i][j];
}

// One block per (row, query head), a thread per output value: the chunks' partials joined.
__global__ void attn_merge_kernel(const float* part, int chunks, int groups, int q_rows, int q_heads, float* out) {
    const int a = blockIdx.x, d = threadIdx.x, h = a % q_heads, all = a / q_heads, row = all % q_rows;
    const int rg = all / q_rows * ((q_rows + 7) / 8) + (row >> 3);
    const size_t at = ((size_t) (rg * (q_heads / 4) + (h >> 2)) * 32 + (size_t) ((row & 7) * 4 + (h & 3))) * kAttnPart;
    const size_t step = (size_t) groups * 32 * kAttnPart;
    float M = -INFINITY, L = 0.0f, o = 0.0f;
    for (int c = 0; c < chunks; ++c) M = fmaxf(M, part[at + c * step]);
    for (int c = 0; c < chunks; ++c) {
        const float* p = part + at + c * step;
        const float w = p[0] == -INFINITY ? 0.0f : expf(p[0] - M);
        L += p[1] * w;
        o += p[2 + d] * w;
    }
    out[(size_t) a * kAttnHd + d] = o / L;
}

// The plain form, for the shapes the tiles do not take (the tiny fixture's heads).
// One block per (row, query head): the scores staged in the block's dynamic shared memory (the
// context's then the block's, masked keys carrying -INFINITY exactly as the CPU's loop does), the
// body's serial softmax over them, then one thread per output dim accumulating the weighted sum in
// the CPU's key order (context first, then the block's - masked keys contribute their 0.0
// probability term as the CPU's loop does).  The bits are the CPU's by construction: the same
// f64 score dots, the same attn_softmax, the same per-d accumulator sequence, rounded once.
__global__ void attention_kernel(const float* q, const float* kring, const float* vring,
                                 const float* kblk, const float* vblk, int64_t s, int64_t slots,
                                 int64_t window, int64_t rows, int64_t q_heads, int64_t kv_heads,
                                 int64_t head_dim, bool causal, float* out) {
    extern __shared__ double sc[];
    const int64_t bid = blockIdx.x;
    if (bid >= rows * q_heads) return;
    const int64_t r = bid / q_heads, h = bid % q_heads;
    const int64_t kvh = h / (q_heads / kv_heads);
    const int64_t p = s + r;
    const int64_t lo = p - window + 1 > 0 ? p - window + 1 : 0;   // j > p - window, j < s
    const int64_t nctx = s - lo;
    const int64_t nkeys = nctx + rows;
    const float* qrow = q + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim;
    const float scale = df2::attn_scale(head_dim);
    for (int64_t jj = (int64_t) threadIdx.x; jj < nctx; jj += blockDim.x) {
        const int64_t j = lo + jj;
        const float* krow =
            kring + ((size_t) kvh * (size_t) slots + (size_t) (j % slots)) * (size_t) head_dim;
        sc[jj] = df2::attn_score(qrow, krow, head_dim, scale);
    }
    for (int64_t j2 = (int64_t) threadIdx.x; j2 < rows; j2 += blockDim.x) {
        const int64_t at = nctx + j2;
        if (causal && j2 > r) {
            sc[at] = -INFINITY;
            continue;
        }
        const float* krow =
            kblk + ((size_t) j2 * (size_t) kv_heads + (size_t) kvh) * (size_t) head_dim;
        sc[at] = df2::attn_score(qrow, krow, head_dim, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) df2::attn_softmax(sc, nkeys);
    __syncthreads();
    const int64_t d = threadIdx.x;
    if (d >= head_dim) return;
    double acc = 0.0;
    for (int64_t jj = 0; jj < nctx; ++jj) {
        const int64_t j = lo + jj;
        acc += sc[jj] *
               (double) vring[((size_t) kvh * (size_t) slots + (size_t) (j % slots)) *
                                  (size_t) head_dim + (size_t) d];
    }
    for (int64_t j2 = 0; j2 < rows; ++j2) {
        acc += sc[nctx + j2] *
               (double) vblk[((size_t) j2 * (size_t) kv_heads + (size_t) kvh) * (size_t) head_dim +
                             (size_t) d];
    }
    out[((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim + (size_t) d] = (float) acc;
}

// The top-k in two launches (QFN's df2_topk, engines/qfn's dflash2.cu, for any top_k): every block takes
// the best top_k of one kTopkChunk-wide slice of a row out of shared memory, then one block per row merges
// the slices' lists.  Same order as topk_better, -inf columns included; a taken value becomes NaN, which
// no comparison picks again.
constexpr int kTopkChunk = 4096;
constexpr int kTopkMergeMax = 4096;   ///< slices x top_k one merge block can stage (32 KB)

/// The block's best (value, index, slot) by topk_better: the warp's by the shuffle tree, then the warps'.
__device__ __forceinline__ void topk_block_best(float& bv, int& bi, int& bp, float* wv, int* wi, int* wp) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        const int op = __shfl_xor_sync(0xFFFFFFFFu, bp, o);
        if (df2::topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { wv[w] = bv; wi[w] = bi; wp[w] = bp; }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int j = 1; j < 8; ++j)
            if (df2::topk_better(wv[j], wi[j], wv[0], wi[0])) { wv[0] = wv[j]; wi[0] = wi[j]; wp[0] = wp[j]; }
}

__global__ void topk_part_kernel(const float* logits, int64_t lstride, int64_t n, int top_k, int chunks,
                                 float* cval, int32_t* cidx) {
    __shared__ float vals[kTopkChunk];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int64_t c0 = (int64_t) blk * kTopkChunk;
    const int cs = (int) (n - c0 < kTopkChunk ? n - c0 : kTopkChunk);
    const float* src = logits + (size_t) row * (size_t) lstride + (size_t) c0;
    for (int i = tid; i < cs; i += 256) vals[i] = src[i];
    __syncthreads();
    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF, bp = 0;
        for (int i = tid; i < cs; i += 256)
            if (df2::topk_better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        topk_block_best(bv, bi, bp, wv, wi, wp);
        if (tid == 0) {
            const size_t o = ((size_t) row * (size_t) chunks + (size_t) blk) * (size_t) top_k + (size_t) k;
            const int ix = wi[0];
            cval[o] = wv[0];
            cidx[o] = ix == 0x7FFFFFFF ? -1 : (int32_t) (c0 + ix);
            if (ix != 0x7FFFFFFF) vals[ix] = NAN;
        }
        __syncthreads();
    }
}

__global__ void topk_merge_kernel(const float* cval, const int32_t* cidx, int top_k, int nc, float* val,
                                  int32_t* tok) {
    extern __shared__ float sv[];   // nc values, then their nc indices
    int* const si = (int*) (sv + nc);
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < nc; i += 256) {
        si[i] = cidx[(size_t) row * (size_t) nc + (size_t) i];
        sv[i] = si[i] < 0 ? NAN : cval[(size_t) row * (size_t) nc + (size_t) i];
    }
    __syncthreads();
    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF, bp = 0;
        for (int i = tid; i < nc; i += 256)
            if (df2::topk_better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        topk_block_best(bv, bi, bp, wv, wi, wp);
        if (tid == 0 && wi[0] != 0x7FFFFFFF) {
            val[(size_t) row * (size_t) top_k + (size_t) k] = wv[0];
            tok[(size_t) row * (size_t) top_k + (size_t) k] = wi[0];
            sv[wp[0]] = NAN;
        }
        __syncthreads();
    }
}

// The one-launch form, for a top_k the merge's shared memory cannot stage.
// One thread per row: the CPU's iterative selection (the first free column whatever its value,
// then the best by value-descending / ties-to-lower-index) is the order statistic of that total
// key, and this insertion list is the same order kept in the thread's local arrays - a row of
// -inf logits still yields its columns in index order, as the CPU's does.
__global__ void topk_kernel(const float* logits, int64_t lstride, int64_t n, int64_t rows,
                            int64_t top_k, float* val, int32_t* tok) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = logits + (size_t) r * (size_t) lstride;
    float lval[kTopkMax];
    int32_t lidx[kTopkMax];
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = row[i];
        if (cnt == top_k && !df2::topk_better(v, i, lval[cnt - 1], lidx[cnt - 1])) continue;
        int64_t p = cnt < top_k ? cnt : top_k - 1;
        while (p > 0 && df2::topk_better(v, i, lval[p - 1], lidx[p - 1])) {
            lval[p] = lval[p - 1];
            lidx[p] = lidx[p - 1];
            --p;
        }
        lval[p] = v;
        lidx[p] = (int32_t) i;
        if (cnt < top_k) ++cnt;
    }
    for (int64_t k = 0; k < cnt && k < top_k; ++k) {
        val[(size_t) r * (size_t) top_k + (size_t) k] = lval[(size_t) k];
        tok[(size_t) r * (size_t) top_k + (size_t) k] = lidx[(size_t) k];
    }
}

// The walk is serial over its rows (the pick seeds the next row's predecessor), each row's codebook dots
// spread over one block (QFN's select_kernel): a warp per candidate, f32 products summed by the shuffle tree.
__device__ __forceinline__ float cb_value(float v) { return v; }
__device__ __forceinline__ float cb_value(uint16_t v) {   // BF16
    const uint32_t b = (uint32_t) v << 16;
    return *(const float*) &b;
}

/// One block a conversation, `rows` rows each.
template <class C>
__global__ void select_kernel(const float* hp, const float* val, const int32_t* tok,
                              const C* pred_cb, const C* succ_cb, int rank, int top_k, int rows,
                              Anchors anchors, int32_t* out_tok, float* out_prob) {
    __shared__ float vp[kRankMax], sc[kTopkMax];
    __shared__ int prev;
    const int tid = threadIdx.x, lane = tid & 31;
    const int chat = blockIdx.x;
    hp += (size_t) (chat * rows) * (size_t) rank;
    val += (size_t) (chat * rows) * (size_t) top_k;
    tok += (size_t) (chat * rows) * (size_t) top_k;
    out_tok += chat * rows;
    out_prob += chat * rows;
    if (tid == 0) prev = anchors.tok[chat];
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        const C* pr = pred_cb + (size_t) prev * (size_t) rank;
        if (tid < rank) vp[tid] = cb_value(pr[tid]) * hp[(size_t) i * (size_t) rank + (size_t) tid];
        __syncthreads();
        for (int j = tid >> 5; j < top_k; j += 8) {
            const size_t at = (size_t) i * (size_t) top_k + (size_t) j;
            const C* sr = succ_cb + (size_t) tok[at] * (size_t) rank;
            float acc = 0.0f;
            for (int r = lane; r < rank; r += 32) acc += cb_value(sr[r]) * vp[r];
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
            if (lane == 0) sc[j] = val[at] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int pick = 0;
            for (int j = 1; j < top_k; ++j)
                if (sc[j] > sc[pick]) pick = j;
            float z = 0.0f;
            for (int j = 0; j < top_k; ++j) z += expf(sc[j] - sc[pick]);
            prev = tok[(size_t) i * (size_t) top_k + (size_t) pick];
            out_tok[i] = prev;
            out_prob[i] = 1.0f / z;
        }
        __syncthreads();
    }
}

}  // namespace

// ---- the entries.  The API's contracts live in dflash2.hpp; the pointers are this backend's
// (device, the embedding excepted - the file note).

namespace {
/// df2_conv over blocks of `block` rows, one a conversation: the shift stays inside each.
void conv_rows(const float* x, const float* dyn, int64_t dyn_stride, const float* base, const float* resid,
               float* out, int64_t rows, int64_t block, int64_t H, int64_t group, int64_t kernel, void* stream) {
    if (rows <= 0) return;
    const int64_t n = rows * H;
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    conv_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        x, dyn, (int) dyn_stride, base, resid, out, (int) rows, (int) block, (int) H, (int) group, (int) kernel);
    check("glimmer::kernels::df2_conv");
    sync("glimmer::kernels::df2_conv", stream);
}
}  // namespace

void df2_rope_table(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim, float* table,
                    void* stream) {
    if (rows <= 0) return;
    const int blocks = (int) ((rows * (rope_dim / 2) + kThreads - 1) / kThreads);
    rope_table_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        pos, (int) rows, theta, (int) rope_dim, table);
    check("glimmer::kernels::df2_rope_table");
    sync("glimmer::kernels::df2_rope_table", stream);
}

namespace {
/// df2_norm_rope_qk over blocks of `block` rows; q (and qo) hold only the first q_block rows of each.
void norm_rope_rows(const float* q, const float* k, const float* gq, const float* gk, const float* table,
                    float* qo, float* ko, int64_t rows, int64_t block, int64_t q_block, int64_t q_heads,
                    int64_t k_heads, int64_t head_dim, float eps, void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_norm_rope_qk: head_dim above 256 (the "
                                    "gate's ceiling; the kernel's head scratch is stack-sized)");
    if (rows <= 0) return;
    norm_rope_qk_kernel<<<dim3((unsigned) rows, (unsigned) (q_heads + k_heads)), head_threads(head_dim), 0,
                          (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, (int) block, (int) q_block,
                                                   (int) q_heads, (int) k_heads, (int) head_dim, eps);
    check("glimmer::kernels::df2_norm_rope_qk");
    sync("glimmer::kernels::df2_norm_rope_qk", stream);
}
}  // namespace

namespace {
/// df2_kv_ring for several conversations: row r is conversation (first + r) / each's.
void ring_rows(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
               const Rings& krings, const Rings& vrings, int64_t first, int64_t each, int64_t slots,
               int64_t rows, int64_t heads, int64_t head_dim, float eps, void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_kv_ring: head_dim above 256 (the "
                                    "gate's ceiling; the kernel's head scratch is stack-sized)");
    if (rows <= 0) return;
    kv_ring_kernel<<<dim3((unsigned) rows, (unsigned) heads), head_threads(head_dim), 0,
                     (cudaStream_t) stream>>>(kin, vin, gk, pos, table, krings, vrings, first, each, slots,
                                              (int) rows, (int) heads, (int) head_dim, eps);
    check("glimmer::kernels::df2_kv_ring");
    sync("glimmer::kernels::df2_kv_ring", stream);
}
}  // namespace

namespace {
/// df2_attention for `m` conversations: the first q_rows queries of each over all `rows` of its block's keys
/// and its own ring.  q / out are [m][q_rows], kblk / vblk [m][rows].
void attention_rows(const float* q, const AttnChats& chats, int64_t m, const float* kblk, const float* vblk,
                    int64_t slots, int64_t window, int64_t rows, int64_t q_rows, int64_t q_heads,
                    int64_t kv_heads, int64_t head_dim, bool causal, float* out, void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_attention: head_dim above 256 (the "
                                    "gate's ceiling; the kernel stages one thread per output dim)");
    if (rows <= 0 || m <= 0) return;
    if (attn_tiled_ok(q_heads, kv_heads, head_dim)) {
        int64_t s = 0;
        for (int64_t i = 0; i < m; ++i) s = std::max(s, chats.s[i]);
        const int64_t keys = std::min<int64_t>(s, window - 1) + rows, groups = m * (q_heads / 4) * ((q_rows + 7) / 8);
        // the fewest 32-key tiles a chunk that still fill the card with blocks
        const int64_t want = std::max<int64_t>(1, kAttnBlocks / groups);
        const int64_t chunk = std::max<int64_t>(1, (keys + 32 * want - 1) / (32 * want)) * 32;
        const int64_t chunks = (keys + chunk - 1) / chunk;
        if (float* const part = (float*) dev_scratch(kScrAttn, (size_t) (std::max(want, chunks) * groups * 32 * kAttnPart) * 4)) {
            attn_part_kernel<<<dim3((unsigned) groups, (unsigned) chunks), 128, 0, (cudaStream_t) stream>>>(
                q, chats, kblk, vblk, (int) slots, (int) window, (int) rows, (int) q_rows, (int) q_heads,
                (int) kv_heads, (int) chunk, causal, part);
            check("glimmer::kernels::df2_attention (part)");
            attn_merge_kernel<<<(unsigned) (m * q_rows * q_heads), kAttnHd, 0, (cudaStream_t) stream>>>(
                part, (int) chunks, (int) groups, (int) q_rows, (int) q_heads, out);
            check("glimmer::kernels::df2_attention (merge)");
            sync("glimmer::kernels::df2_attention", stream);
            return;
        }
    }
    const int64_t nkeys = window + rows;   // the staged scores' ceiling (nctx <= window)
    const int blocks = (int) (q_rows * q_heads);
    for (int64_t i = 0; i < m; ++i) {
        const int64_t at_q = i * q_rows * q_heads * head_dim, at_k = i * rows * kv_heads * head_dim;
        attention_kernel<<<blocks, (int) kThreads, (size_t) nkeys * sizeof(double),
                           (cudaStream_t) stream>>>(q + at_q, chats.k[i], chats.v[i], kblk + at_k, vblk + at_k,
                                                    chats.s[i], slots, window, rows, q_heads, kv_heads, head_dim,
                                                    causal, out + at_q);
        check("glimmer::kernels::df2_attention");
        sync("glimmer::kernels::df2_attention", stream);
    }
}
}  // namespace

void df2_topk(const float* logits, int64_t lstride, int64_t n, int64_t rows, int64_t top_k,
              float* val, int32_t* tok, void* stream) {
    if (top_k > kTopkMax)
        throw std::invalid_argument("glimmer::kernels::df2_topk: top_k above 256 (the gate's "
                                    "ceiling; the kernel keeps its lists in local arrays)");
    if (rows <= 0) return;
    const int64_t chunks = (n + kTopkChunk - 1) / kTopkChunk, nc = chunks * top_k;
    if (top_k > 0 && chunks <= 65535 && nc <= kTopkMergeMax) {
        const size_t cells = (size_t) rows * (size_t) nc;
        if (uint8_t* const scr = dev_scratch(kScrTopk, cells * 8)) {
            float* const cval = (float*) scr;
            int32_t* const cidx = (int32_t*) (cval + cells);
            topk_part_kernel<<<dim3((unsigned) rows, (unsigned) chunks), 256, 0, (cudaStream_t) stream>>>(
                logits, lstride, n, (int) top_k, (int) chunks, cval, cidx);
            check("glimmer::kernels::df2_topk (part)");
            topk_merge_kernel<<<(unsigned) rows, 256, (size_t) nc * 8, (cudaStream_t) stream>>>(
                cval, cidx, (int) top_k, (int) nc, val, tok);
            check("glimmer::kernels::df2_topk (merge)");
            sync("glimmer::kernels::df2_topk", stream);
            return;
        }
    }
    const int blocks = (int) ((rows + kThreads - 1) / kThreads);
    topk_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        logits, lstride, n, rows, top_k, val, tok);
    check("glimmer::kernels::df2_topk");
    sync("glimmer::kernels::df2_topk", stream);
}

namespace {
/// df2_select for `m` conversations of `rows` rows each, every walk from its own anchor.
void select_rows(const float* hp, const float* val, const int32_t* tok, int cb_type, const float* pred_cb, const float* succ_cb,
                 int64_t rank, int64_t top_k, int64_t rows, const Anchors& anchors, int64_t m, int32_t* out_tok,
                 float* out_prob, void* stream) {
    if (rank > kRankMax || top_k > kTopkMax)
        throw std::invalid_argument("glimmer::kernels::df2_select: rank / top_k above 256 (the "
                                    "gate's ceiling; the walk's vectors are local arrays)");
    if (rows <= 0 || m <= 0) return;
    if (cb_type == maya::kernels::kBF16)
        select_kernel<<<(unsigned) m, 256, 0, (cudaStream_t) stream>>>(
            hp, val, tok, (const uint16_t*) pred_cb, (const uint16_t*) succ_cb, (int) rank, (int) top_k, (int) rows, anchors, out_tok, out_prob);
    else
        select_kernel<<<(unsigned) m, 256, 0, (cudaStream_t) stream>>>(hp, val, tok, pred_cb, succ_cb, (int) rank, (int) top_k,
                                                                       (int) rows, anchors, out_tok, out_prob);
    check("glimmer::kernels::df2_select");
    sync("glimmer::kernels::df2_select", stream);
}

}  // namespace

#include "dflash2_class.inc"

}  // namespace glimmer::kernels