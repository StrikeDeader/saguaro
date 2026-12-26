// models/nemochonk/kernels/attn_tc.cuh - the tensor-core pieces read_attn.cu and step_tab.cu share (sm_75 and later).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

bool tensor_cores() {
    static int cc[16] = {};
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) return false;
    if (!cc[d]) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
        cc[d] = p.major * 10 + p.minor;
    }
    return cc[d] >= 75;
}
void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// m16n8 tiles: a0 row gid, a1 row gid + 8; b column gid; c = (gid, 2 tig), (gid, 2 tig + 1), (gid + 8, ..), (gid + 8, ..)
__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // sm_75's int8 tile is m8: the two halves apart
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c[2]), "+r"(c[3]) : "r"(a1), "r"(b));
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
#else
    __trap();
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    __trap();
#endif
}
__device__ __forceinline__ uint32_t half2_of(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// ---- the attention.  A block: one token's 16 heads over its picks, 32 cells at a time; a warp has 64 of the 256
// channels.  K and V enter as their codes (exact in FP16), q and p x (V's scale) rounded to FP16.
constexpr int kCell = 32;
struct AttnShared {
    std::int8_t kv[4][kCell][64];   // a warp's slice of K, then of V: 16-byte pieces xor'd by the cell (bank spread)
    float part[4][16][kCell + 1];
    float p[16][kCell + 1];
    float vs[2][kCell];
    float alpha[16], lsum[16], mrow[16];
};
__device__ __forceinline__ int swz(int cell, int off) { return cell * 64 + (off ^ ((cell & 3) << 4)); }

// cells [c_lo, c_hi) of the n picked positions (picks null: position c is cell c); acc: a lane's 8 x 4 output values
// (attn_put's order), S.lsum / S.mrow the heads' weight sums and maxima
__device__ __forceinline__ void attn_body(AttnShared& S, const float* q, const std::int8_t* code, long long cs,
                                          const float* scale, long long sstr, const int* picks, int n, int c_lo, int c_hi,
                                          float scl2, float (&acc)[8][4]) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64, blk = warp >> 1;
    if (t < 16) S.mrow[t] = -INFINITY, S.lsum[t] = 0.0f;
    uint32_t qa[8][2];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const float2 v = *reinterpret_cast<const float2*>(q + (gid + 8 * rh) * 256 + dim0 + ks * 8 + 2 * tig);
            qa[ks][rh] = half2_of(v.x, v.y);
        }
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // the lanes' reads of a chunk: 4 pieces of K, 4 of V, the two scales of cell `lane`
    int4 kr[4], vr[4];
    float ksc = 0.0f, vsc = 0.0f;
    auto fetch = [&](int pos) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, pc = idx & 3, p = __shfl_sync(0xffffffffu, pos, idx >> 2);
            const std::int8_t* src = code + (long long) (p < 0 ? 0 : p) * cs + dim0 + pc * 16;
            kr[j] = p < 0 ? make_int4(0, 0, 0, 0) : *reinterpret_cast<const int4*>(src);
            vr[j] = p < 0 ? make_int4(0, 0, 0, 0) : *reinterpret_cast<const int4*>(src + 256);
        }
        const float* sp = scale + (long long) (pos < 0 ? 0 : pos) * sstr;
        ksc = pos < 0 ? 0.0f : sp[blk];
        vsc = pos < 0 ? 0.0f : sp[2 + blk];
    };
    auto pick = [&](int c) { return c < c_hi && c < n ? (picks ? picks[c] : c) : -1; };
    std::int8_t* kv = &S.kv[warp][0][0];
    auto put = [&](const int4 (&r)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            *reinterpret_cast<int4*>(kv + swz(idx >> 2, (idx & 3) * 16)) = r[j];
        }
    };
    fetch(pick(c_lo + lane));
    int pos_n = pick(c_lo + kCell + lane);
    for (int c0 = c_lo; c0 < c_hi; c0 += kCell) {
        put(kr);
        if ((warp & 1) == 0) S.vs[blk][lane] = vsc;
        __syncwarp();
        // q . k over the warp's 64 channels
#pragma unroll
        for (int nt = 0; nt < kCell / 8; ++nt) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const short w = *reinterpret_cast<const short*>(kv + swz(cell, ks * 8 + 2 * tig));
                mma_f16(c, qa[ks][0], qa[ks][1], half2_of((float) (signed char) w, (float) (w >> 8)));
            }
            const int cc = nt * 8 + 2 * tig;
            const float s0 = __shfl_sync(0xffffffffu, ksc, cc), s1 = __shfl_sync(0xffffffffu, ksc, cc + 1);
            S.part[warp][gid][cc] = c[0] * s0, S.part[warp][gid][cc + 1] = c[1] * s1;
            S.part[warp][gid + 8][cc] = c[2] * s0, S.part[warp][gid + 8][cc + 1] = c[3] * s1;
        }
        __syncwarp();
        put(vr);
        if (c0 + kCell < c_hi) {
            fetch(pos_n);
            pos_n = pick(c0 + 2 * kCell + lane);
        }
        __syncthreads();
        {   // the online softmax: 8 threads a head
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (S.part[0][r][c] + S.part[1][r][c] + S.part[2][r][c] + S.part[3][r][c]) * scl2 : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float al = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = al;
                S.lsum[r] = S.lsum[r] * al + sum;
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p . v: A = p x V's scale (k = cells), B = V; n-tile j's column n is channel 8 n + j, so a thread reads 8
        // channels of a row at once
        const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
        float o[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kCell / 8; ++ks) {
            const int ca = ks * 8 + 2 * tig;
            const float s0 = S.vs[blk][ca], s1 = S.vs[blk][ca + 1];
            const uint32_t p0 = half2_of(S.p[gid][ca] * s0, S.p[gid][ca + 1] * s1);
            const uint32_t p1 = half2_of(S.p[gid + 8][ca] * s0, S.p[gid + 8][ca + 1] * s1);
            const int2 va = *reinterpret_cast<const int2*>(kv + swz(ca, gid * 8));
            const int2 vb = *reinterpret_cast<const int2*>(kv + swz(ca + 1, gid * 8));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int wa = j < 4 ? va.x : va.y, wb = j < 4 ? vb.x : vb.y, sh = 8 * (j & 3);
                mma_f16(o[j], p0, p1, half2_of((float) (signed char) (wa >> sh), (float) (signed char) (wb >> sh)));
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = acc[j][0] * a0 + o[j][0], acc[j][1] = acc[j][1] * a0 + o[j][1];
            acc[j][2] = acc[j][2] * a1 + o[j][2], acc[j][3] = acc[j][3] * a1 + o[j][3];
        }
        __syncthreads();   // the shared p / alpha / scales are read
    }
}
// the lanes' values into rows of 256 a head, times f(head)
template <class F>
__device__ __forceinline__ void attn_put(const float (&acc)[8][4], float* out, F f) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const float i0 = f(gid), i1 = f(gid + 8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = warp * 64 + 16 * tig + j;
        out[gid * 256 + d0] = acc[j][0] * i0, out[gid * 256 + d0 + 8] = acc[j][1] * i0;
        out[(gid + 8) * 256 + d0] = acc[j][2] * i1, out[(gid + 8) * 256 + d0 + 8] = acc[j][3] * i1;
    }
}

}  // namespace
}  // namespace nemochonk::kernels
