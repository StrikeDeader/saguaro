// src/kernels/cuda/dmtp.cu - the DMTP drafter's own kernels.  See include/saguaro_qfn/kernels/dmtp.hpp.
#include "saguaro_qfn/kernels/dmtp.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDmHd;
constexpr int RH = kDmRot / 2;   // rotation pairs (i, i + 32)
constexpr int PW = HD + 2;       // a partial: m, l, o[256]

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dmtp kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dmtp kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// one 32-block of one row to the planar layout (a warp: lane = element), as dflash2.cu's
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 32 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) kDmRot);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * RH + i] = c;
    table[(r * 2 + 1) * RH + i] = s;
}

// (row, head) blocks of 256 threads: RMS norm, gamma, the partial rotation; returns this thread's value
__device__ __forceinline__ float norm_rope_one(float x, const float* __restrict__ gamma, const float* __restrict__ table, int r, float eps) {
    __shared__ float red[8];
    __shared__ float y[HD];
    const int d = threadIdx.x;
    const float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    if (d >= kDmRot) return v;
    const int i = d % RH;
    const float c = table[(r * 2 + 0) * RH + i], s = table[(r * 2 + 1) * RH + i];
    return d < RH ? v * c - y[d + RH] * s : v * c + y[d - RH] * s;
}

__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, int heads, const float* __restrict__ gamma, const float* __restrict__ table,
                                 float* __restrict__ out, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float v = norm_rope_one(in[(size_t) r * in_stride + h * HD + d], gamma, table, r, eps);
    out[((size_t) r * heads + h) * HD + d] = v;
}

__global__ void kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                               const float* __restrict__ table, float* __restrict__ kring, float* __restrict__ vring, int slots, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float v = norm_rope_one(kin[((size_t) r * kDmKv + h) * HD + d], gk, table, r, eps);
    const size_t at = ((size_t) h * slots + (size_t) (pos[r] % slots)) * HD + d;
    kring[at] = v;
    vring[at] = vin[((size_t) r * kDmKv + h) * HD + d];
}

// ---- attention.  grid (kDmKv, max_chunks), 256 threads: warp w is query head kvh * 8 + w, all 8 rows; lane holds dims lane * 8 .. + 7.
// Keys of the chunk come through shared memory 16 at a time.  Key index k < nctx is context position lo + k, else block key k - nctx.
constexpr int KT = 16;
__global__ void __launch_bounds__(256) attn_part_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk, int vblk_stride,
                                                       const int32_t* __restrict__ meta, int slots, int window, float* __restrict__ part) {
    __shared__ __align__(16) float Ks[KT * HD];
    __shared__ __align__(16) float Vs[KT * HD];
    const int kvh = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int head = kvh * kDmGqa + w;
    const int s = meta[0];
    int lo = meta[1];
    if (window > 0 && s - window > lo) lo = s - window;
    if (lo > s) lo = s;
    const int nctx = s - lo, nkeys = nctx + kDmRows;
    const int k0 = chunk * kDmChunk, k1 = min(k0 + kDmChunk, nkeys);
    float* pb = part + ((size_t) chunk * (kDmKv * kDmGqa) + head) * kDmRows * PW;
    if (k0 >= nkeys) {
        for (int i = lane; i < kDmRows * PW; i += 32) pb[i] = (i % PW == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    float qv[kDmRows][8], o[kDmRows][8], m[kDmRows], l[kDmRows];
#pragma unroll
    for (int r = 0; r < kDmRows; ++r) {
        const float4* qp = reinterpret_cast<const float4*>(q + ((size_t) r * (kDmKv * kDmGqa) + head) * HD + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qv[r][0] = a.x * scale; qv[r][1] = a.y * scale; qv[r][2] = a.z * scale; qv[r][3] = a.w * scale;
        qv[r][4] = b.x * scale; qv[r][5] = b.y * scale; qv[r][6] = b.z * scale; qv[r][7] = b.w * scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[r][j] = 0.0f;
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    for (int t0 = k0; t0 < k1; t0 += KT) {
        __syncthreads();
        for (int i = tid; i < KT * (HD / 4); i += 256) {   // the tile, float4
            const int t = i / (HD / 4), d4 = i % (HD / 4), k = t0 + t;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (k < k1) {
                if (k < nctx) {
                    const size_t at = ((size_t) kvh * slots + (size_t) ((lo + k) % slots)) * HD + d4 * 4;
                    kv = *reinterpret_cast<const float4*>(kring + at);
                    vv = *reinterpret_cast<const float4*>(vring + at);
                } else {
                    const int b = k - nctx;
                    kv = *reinterpret_cast<const float4*>(kblk + ((size_t) b * kDmKv + kvh) * HD + d4 * 4);
                    vv = *reinterpret_cast<const float4*>(vblk + (size_t) b * vblk_stride + kvh * HD + d4 * 4);
                }
            }
            reinterpret_cast<float4*>(Ks)[i] = kv;
            reinterpret_cast<float4*>(Vs)[i] = vv;
        }
        __syncthreads();
        const int tn = min(KT, k1 - t0);
        for (int t = 0; t < tn; ++t) {
            const int k = t0 + t;
            float kd[8], vd[8];
            const float4 ka = reinterpret_cast<const float4*>(Ks + t * HD + lane * 8)[0], kb = reinterpret_cast<const float4*>(Ks + t * HD + lane * 8)[1];
            const float4 va = reinterpret_cast<const float4*>(Vs + t * HD + lane * 8)[0], vb = reinterpret_cast<const float4*>(Vs + t * HD + lane * 8)[1];
            kd[0] = ka.x; kd[1] = ka.y; kd[2] = ka.z; kd[3] = ka.w; kd[4] = kb.x; kd[5] = kb.y; kd[6] = kb.z; kd[7] = kb.w;
            vd[0] = va.x; vd[1] = va.y; vd[2] = va.z; vd[3] = va.w; vd[4] = vb.x; vd[5] = vb.y; vd[6] = vb.z; vd[7] = vb.w;
            const int jpos = lo + k;   // a context key's position (block keys: always visible)
#pragma unroll
            for (int r = 0; r < kDmRows; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qv[r][j], kd[j], dot);
                dot = warp_sum(dot);
                const bool vis = k >= nctx || window <= 0 || jpos >= s + r - window;
                if (!vis) continue;
                const float mn = fmaxf(m[r], dot);
                const float corr = __expf(m[r] - mn), p = __expf(dot - mn);
                l[r] = l[r] * corr + p;
#pragma unroll
                for (int j = 0; j < 8; ++j) o[r][j] = fmaf(o[r][j], corr, p * vd[j]);
                m[r] = mn;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDmRows; ++r) {
        float* pr = pb + (size_t) r * PW;
        if (lane == 0) { pr[0] = m[r]; pr[1] = l[r]; }
#pragma unroll
        for (int j = 0; j < 8; ++j) pr[2 + lane * 8 + j] = o[r][j];
    }
}

// grid (16 heads, 8 rows), 256 threads (a dim each)
__global__ void attn_merge_kernel(const float* __restrict__ part, int nchunks, float* __restrict__ out) {
    const int head = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    constexpr int NHQ = kDmKv * kDmGqa;
    float mx = -INFINITY;
    for (int c = 0; c < nchunks; ++c) mx = fmaxf(mx, part[(((size_t) c * NHQ + head) * kDmRows + r) * PW]);
    float lsum = 0.0f, acc = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* pr = part + (((size_t) c * NHQ + head) * kDmRows + r) * PW;
        if (pr[0] == -INFINITY) continue;
        const float f = __expf(pr[0] - mx);
        lsum += pr[1] * f;
        acc += pr[2 + d] * f;
    }
    out[((size_t) r * NHQ + head) * HD + d] = lsum > 0.0f ? acc / lsum : 0.0f;
}

// grid (ceil(K / 32 / 8), rows), 256 threads
__global__ void gate_quant_kernel(const float* __restrict__ x, const float* __restrict__ gate, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    const size_t i = (size_t) r * K + blk * 32 + lane;
    quant_block(x[i] * sigm(gate[i]), blk, r, K, xq, xd);
}

// grid (hc, rows), 256 threads: one stream of one row
__global__ void hc_norm_quant_kernel(const float* __restrict__ x, const float* __restrict__ gamma, int hc, int N, float eps, float* __restrict__ xn,
                                     int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    const float* xr = x + ((size_t) r * hc + s) * N;
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float sc = rsqrtf(tot / (float) N + eps);
    const int K = hc * N;
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = xr[i] * sc * gamma[s * N + i];
        xn[(size_t) r * K + s * N + i] = v;
        quant_block(v, (s * N) / 32 + blk, r, K, xq, xd);
    }
}

// grid (ceil(K / 32 / 8), rows), 256 threads
__global__ void pad_quant_kernel(const float* __restrict__ in, int ld, int n, int K, int act, float scale, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    const int i = blk * 32 + lane;
    float v = 0.0f;
    if (i < n) {
        v = in[(size_t) r * ld + i];
        if (act) { v *= scale; v = v / (1.0f + __expf(-v)); }
    }
    quant_block(v, blk, r, K, xq, xd);
}

// grid (ceil(N / 32 / 8), rows), 256 threads
__global__ void hc_mix_kernel(const float* __restrict__ up, const float* __restrict__ xn, int r0, int hc, int N, float* __restrict__ out,
                              int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), rr = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= N) return;
    const int d = blk * 32 + lane, r = r0 + rr;
    const size_t base = (size_t) r * hc * N;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += sigm(up[base + (size_t) s * N + d]) * xn[base + (size_t) s * N + d];
    acc /= (float) hc;
    if (out) out[(size_t) rr * N + d] = acc;
    if (xq) quant_block(acc, blk, rr, N, xq, xd);
}

__global__ void conv_combine_kernel(const float* __restrict__ o, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base, int group,
                                    float clip, const float* __restrict__ inj, int inj_ld, float* __restrict__ x, int rows, int hc, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * N) return;
    const int b = i / N, c = i % N, groups = N / group;
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        if (b - t < 0) continue;
        const float k = base[t * N + c] + dyn[(size_t) b * dyn_stride + t * groups + c / group];
        acc = fmaf(k, o[(size_t) (b - t) * N + c], acc);
    }
    if (clip > 0.0f) acc = fminf(fmaxf(acc, -clip), clip);
    for (int s = 0; s < hc; ++s) x[((size_t) b * hc + s) * N + c] += acc * 2.0f * sigm(inj[(size_t) b * inj_ld + s] / (float) hc);
}

__global__ void streams_kernel(const float* __restrict__ e, const float* __restrict__ res, float* __restrict__ x, int rows, int hc, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * N) return;
    const int r = i / N, d = i % N;
    const float v = e[i] + (res != nullptr && r == 1 ? res[d] : 0.0f);
    for (int s = 0; s < hc; ++s) x[((size_t) r * hc + s) * N + d] = v;
}

__global__ void tap_rows_kernel(const float* __restrict__ src, int64_t src_stride, float* __restrict__ out, int64_t out_stride, int64_t n) {
    const int r = blockIdx.y;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[(size_t) r * out_stride + i] = src[(size_t) r * src_stride + i];
}

}  // namespace

void dm_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, RH, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void dm_norm_rope(const float* in, int in_stride, int heads, const float* gamma, const float* table, float* out, int rows, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, heads, gamma, table, out, eps);
    check("norm_rope");
}

void dm_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots,
                int rows, float eps, void* stream) {
    kv_ring_kernel<<<dim3(rows, kDmKv), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, eps);
    check("kv_ring");
}

void dm_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, int vblk_stride, const int32_t* meta,
                  int slots, int window, int max_chunks, float* part, float* out, void* stream) {
    attn_part_kernel<<<dim3(kDmKv, max_chunks), 256, 0, (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, vblk_stride, meta, slots, window, part);
    check("attn_part");
    attn_merge_kernel<<<dim3(kDmKv * kDmGqa, kDmRows), HD, 0, (cudaStream_t) stream>>>(part, max_chunks, out);
    check("attn_merge");
}

void dm_gate_quant(const float* x, const float* gate, int rows, int K, void* xq, float* xd, void* stream) {
    gate_quant_kernel<<<dim3((K / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(x, gate, K, static_cast<int8_t*>(xq), xd);
    check("gate_quant");
}

void dm_hc_norm_quant(const float* x, const float* gamma, int rows, int hc, int N, float eps, float* xn, void* xq, float* xd, void* stream) {
    hc_norm_quant_kernel<<<dim3(hc, rows), 256, 0, (cudaStream_t) stream>>>(x, gamma, hc, N, eps, xn, static_cast<int8_t*>(xq), xd);
    check("hc_norm_quant");
}

void dm_pad_quant(const float* in, int ld, int n, int K, int act, float scale, int rows, void* xq, float* xd, void* stream) {
    pad_quant_kernel<<<dim3((K / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(in, ld, n, K, act, scale, static_cast<int8_t*>(xq), xd);
    check("pad_quant");
}

void dm_hc_mix(const float* up, const float* xn, int r0, int rows, int hc, int N, float* out, void* xq, float* xd, void* stream) {
    hc_mix_kernel<<<dim3((N / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(up, xn, r0, hc, N, out, static_cast<int8_t*>(xq), xd);
    check("hc_mix");
}

void dm_conv_combine(const float* o, const float* dyn, int dyn_stride, const float* base, int group, float clip, const float* inj, int inj_ld,
                     float* x, int rows, int hc, int N, void* stream) {
    const int n = rows * N;
    conv_combine_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(o, dyn, dyn_stride, base, group, clip, inj, inj_ld, x, rows, hc, N);
    check("conv_combine");
}

void dm_streams(const float* e, const float* res, float* x, int rows, int hc, int N, void* stream) {
    const int n = rows * N;
    streams_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(e, res, x, rows, hc, N);
    check("streams");
}

void dm_tap_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int64_t n, int rows, void* stream) {
    if (rows <= 0) return;
    tap_rows_kernel<<<dim3((unsigned) ((n + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(src, src_stride, out, out_stride, n);
    check("tap_rows");
}

}  // namespace strata::kernels
