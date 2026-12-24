// src/kernels/cuda/hc_q8_load_bench.cu - hc_q8_load_bench: the SAGUARO_HC_Q8 read's two kernels
// (fused_gr.cu's gr_down_q8_kernel / gr_up_q8_kernel at UT = 8) with the old per-lane 2-byte Q8_0
// loads (q8_ld16) against the SAGUARO_HC_Q8_COALESCED loader (q8_warp_load4 / q8_warp_load2: a warp
// reads 4 consecutive 34-byte blocks as 34 aligned u32 words and redistributes by shuffles), timed at
// both model shapes; --check compares the two loaders' outputs bitwise.
//
//     hc_q8_load_bench [iters] [T min] [T max] [--check] [--flash | --qwen4]
//
// The two kernels are copies of fused_gr.cu's (its originals live in an anonymous namespace and are
// not linkable from here); the loader is the shared q8_warp_load.cuh, so the bit work is one source.
// The S26 q8_1 tail (gr_q8_tail) is left out - the bench never sets q8_mixed - and the K-quant up
// rows (UT 12 / 14) are out of scope: the loader reads Q8_0 blocks.  For the manager's P40 / T4 run:
// SAGUARO_HC_Q8_COALESCED's default stays 0 until a card says otherwise, and this bench picks the loader
// with a template parameter (COAL), so it needs no switch.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/kernel_geo.hpp"
#include "saguaro_qfn/kernels/fused_gr.hpp"
#include "q8_warp_load.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
using K::q8_warp_load2;
using K::q8_warp_load4;

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int Q8B = 34;                       // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                     // down rows per warp

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}

// The SAGUARO_HC_Q8_COALESCED loader (q8_warp_load4 / q8_warp_load2) is the shared
// q8_warp_load.cuh, included above - the engine's fused_gr.cu takes the same header, so the bit work
// is one source.

struct BenchMulti {
    K::FusedGrArgs a[K::kFusedGrMaxT];
    float* xn;
    int T;
};

// A copy of fused_gr.cu's gr_down_q8_kernel, COAL selecting the loader (the engine's SAGUARO_HC_Q8_COALESCED
// branch is a runtime uniform one; here it is a template parameter so each variant times on its own).
template <bool Q4, int T, bool COAL>
__global__ void __launch_bounds__(THREADS) bench_down_q8_kernel(BenchMulti m, float* __restrict__ part,
                                                                float* __restrict__ ssg) {
    using KG = ::strata::geo::Shape<Q4>;
    constexpr int N = KG::kN, HC = KG::kHC, D = N * HC, LR = KG::kLR;
    constexpr int Q8_RG = LR / (WARPS * Q8_RPW);
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
    constexpr int PR = LR + HC;
    static_assert(LR % (WARPS * Q8_RPW) == 0 && Q8_KC % 128 == 0 && LR <= 3 * 128, "the Q8 read's row groups, steps, up steps");
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == Q8_RG;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : Q8_RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * Q8_RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;       // lanes 8b..8b+7: one Q8_0 block, 4 values each
    uint32_t q[Q8_RPW][Q8_SPB];
    float dq[Q8_RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            if constexpr (COAL) {
                uint32_t db;
                q8_warp_load4(row + 4 * s * Q8B, lane, q[r][s], db);
                dq[r][s] = q8_half(db);
            } else {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq[r][s] = q8_half(q8_ld16(blk));
                q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
            }
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const K::FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
        }
    }
}

// A copy of fused_gr.cu's gr_up_q8_kernel at UT = 8 (the K-quant rows and the S26 tail are out of scope).
template <bool Q4, int T, bool COAL>
__global__ void __launch_bounds__(THREADS) bench_up_q8_kernel(BenchMulti m, const float* __restrict__ part,
                                                              const float* __restrict__ ssg) {
    using KG = ::strata::geo::Shape<Q4>;
    constexpr int N = KG::kN, HC = KG::kHC, D = N * HC, LR = KG::kLR;
    constexpr int Q8_NKC = D / (N / 4), Q8_CPS = N / (N / 4);
    constexpr int PR = LR + HC;
    constexpr int UPM_COLS = 16;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    constexpr int RPW8 = HC * UPM_COLS / WARPS;     // 8 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
            const int v = 4 * lane + 128 * s;
            if constexpr (COAL) {
                // The window of four blocks at 4*s, or its two-block tail (LR / 32 blocks a row is an
                // even number, so a tail window holds two).  Every lane loads and shuffles - the
                // full-mask shuffles need all 32 - the lanes past LR discard.
                const uint8_t* win = row + 4 * s * Q8B;
                uint32_t q = 0, db = 0;
                if (4 * s + 3 < LR / 32) q8_warp_load4(win, lane, q, db);
                else if (4 * s < LR / 32) q8_warp_load2(win, lane, q, db);
                w[s] = (v < LR) ? q8_four(q, q8_half(db)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const K::FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "hc_q8_load_bench: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct ShapeBufs {
    uint8_t *dqd, *dqu, *dqi;
    uint16_t *dwi;
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix, *dpart, *dssg;
    cudaStream_t s;
    cudaEvent_t e0, e1;
    const float* hR;   // the host's R (TM * D): restored before every timed / checked run (up writes R in place)
};

// One T at a time (the kernels are templated on T, like the engine's launch_q8_t): time old vs new, and
// with --check compare the two loaders' outputs bitwise.
template <bool Q4, int T>
void run_T(const ShapeBufs& b, int iters, bool check, int& failures) {
    using KG = ::strata::geo::Shape<Q4>;
    constexpr int N = KG::kN, HC = KG::kHC, D = N * HC, LR = KG::kLR;
    constexpr int Q8_NKC = D / (N / 4), PR = LR + HC;
    const char* name = Q4 ? "Qwen4" : "Flash-Next";
    auto fill_args = [&](bool apply) {
        BenchMulti m{};
        m.xn = nullptr;
        m.T = T;
        for (int t = 0; t < T; ++t) {
            K::FusedGrArgs& a = m.a[t];
            a.R = b.dR + (size_t) t * D; a.R_out = b.dR + (size_t) t * D; a.apply = apply;
            a.bo_prev = b.dbo + (size_t) t * N; a.inj_prev = b.dinj + (size_t) t * HC;
            a.w_norm = b.dwn; a.w_down = nullptr; a.w_up = nullptr; a.w_inject = b.dwi;
            a.q8_down = b.dqd; a.q8_up = b.dqu; a.up_type = 8; a.q8_inject = b.dqi;
            a.eps = 1e-6f;
            a.lo = b.dlo + (size_t) t * LR; a.rs = b.drs + (size_t) t * HC;
            a.inject_out = b.dio + (size_t) t * HC; a.mixed = b.dmix + (size_t) t * N;
        }
        return m;
    };
    auto run_down = [&](BenchMulti& m, bool coal) {
        if (coal) bench_down_q8_kernel<Q4, T, true><<<dim3(LR / (WARPS * Q8_RPW) + 1, Q8_NKC), THREADS, 0, b.s>>>(m, b.dpart, b.dssg);
        else bench_down_q8_kernel<Q4, T, false><<<dim3(LR / (WARPS * Q8_RPW) + 1, Q8_NKC), THREADS, 0, b.s>>>(m, b.dpart, b.dssg);
    };
    auto run_up = [&](BenchMulti& m, bool coal) {
        if (coal) bench_up_q8_kernel<Q4, T, true><<<N / 16, THREADS, 0, b.s>>>(m, b.dpart, b.dssg);
        else bench_up_q8_kernel<Q4, T, false><<<N / 16, THREADS, 0, b.s>>>(m, b.dpart, b.dssg);
    };
    auto run = [&](BenchMulti& m, bool coal) { run_down(m, coal); run_up(m, coal); };
    double us[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}};   // [coal][down / up / both]
    for (int round = 0; round < 3; ++round)
        for (int coal = 0; coal < 2; ++coal) {
            BenchMulti m = fill_args(true);
            ck(cudaMemcpy(b.dR, b.hR, (size_t) T * D * 4, cudaMemcpyHostToDevice), "copy R");
            // one pass per measurement: down alone, up alone (on the part / ssg the down pass left), both
            for (int which = 0; which < 3; ++which) {
                for (int i = 0; i < 20; ++i) {
                    if (which != 1) run_down(m, coal);
                    if (which != 0) run_up(m, coal);
                }
                ck(cudaStreamSynchronize(b.s), "sync");
                ck(cudaEventRecord(b.e0, b.s), "event");
                for (int i = 0; i < iters; ++i) {
                    if (which != 1) run_down(m, coal);
                    if (which != 0) run_up(m, coal);
                }
                ck(cudaEventRecord(b.e1, b.s), "event");
                ck(cudaEventSynchronize(b.e1), "event sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, b.e0, b.e1), "elapsed");
                us[coal][which] = std::fmin(us[coal][which], 1e3 * ms / iters);
            }
        }
    std::printf("%s T %d apply 1 | down old %7.1f us new %7.1f us (%+.1f%%) | up old %7.1f us new %7.1f us (%+.1f%%) | read old %7.1f new %7.1f us (%+.1f%%)\n",
                name, T, us[0][0], us[1][0], 100.0 * (us[1][0] / us[0][0] - 1.0),
                us[0][1], us[1][1], 100.0 * (us[1][1] / us[0][1] - 1.0),
                us[0][2], us[1][2], 100.0 * (us[1][2] / us[0][2] - 1.0));
    if (check)
        for (int apply = 0; apply < 2; ++apply) {
            std::vector<float> out[2];
            std::vector<float> part[2], ssg[2];
            for (int coal = 0; coal < 2; ++coal) {
                BenchMulti m = fill_args(apply != 0);
                ck(cudaMemcpy(b.dR, b.hR, (size_t) T * D * 4, cudaMemcpyHostToDevice), "copy R");
                ck(cudaMemset(b.dlo, 0xff, (size_t) T * LR * 4), "memset");
                ck(cudaMemset(b.drs, 0xff, (size_t) T * HC * 4), "memset");
                ck(cudaMemset(b.dio, 0xff, (size_t) T * HC * 4), "memset");
                ck(cudaMemset(b.dmix, 0xff, (size_t) T * N * 4), "memset");
                run(m, coal);
                ck(cudaStreamSynchronize(b.s), "sync");
                auto& o = out[coal];
                o.resize((size_t) T * (LR + HC + HC + N + D));
                float* p = o.data();
                ck(cudaMemcpy(p, b.dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost), "copy lo"); p += (size_t) T * LR;
                ck(cudaMemcpy(p, b.drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "copy rs"); p += (size_t) T * HC;
                ck(cudaMemcpy(p, b.dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "copy inject"); p += (size_t) T * HC;
                ck(cudaMemcpy(p, b.dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy mixed"); p += (size_t) T * N;
                ck(cudaMemcpy(p, b.dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "copy R"); p += (size_t) T * D;
                auto& pp = part[coal];
                pp.resize((size_t) T * Q8_NKC * PR);
                ck(cudaMemcpy(pp.data(), b.dpart, pp.size() * 4, cudaMemcpyDeviceToHost), "copy part");
                auto& ss = ssg[coal];
                ss.resize((size_t) T * Q8_NKC);
                ck(cudaMemcpy(ss.data(), b.dssg, ss.size() * 4, cudaMemcpyDeviceToHost), "copy ssg");
            }
            bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0 &&
                        std::memcmp(part[0].data(), part[1].data(), part[0].size() * 4) == 0 &&
                        std::memcmp(ssg[0].data(), ssg[1].data(), ssg[0].size() * 4) == 0;
            std::printf("%s T %d apply %d | old vs new: %s\n", name, T, apply, same ? "bitwise equal" : "DIFFERS");
            if (!same) ++failures;
        }
}

template <bool Q4>
void run_shape(int iters, int t_lo, int t_hi, bool check, int& failures) {
    using KG = ::strata::geo::Shape<Q4>;
    constexpr int N = KG::kN, HC = KG::kHC, D = N * HC, LR = KG::kLR;
    constexpr int Q8_NKC = D / (N / 4), PR = LR + HC;
    constexpr int TM = K::kFusedGrMaxT;
    const char* name = Q4 ? "Qwen4" : "Flash-Next";
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    // the Q8_0 weights: random code bytes and random finite fp16 scales (both loaders read the same
    // bytes, so the parity does not care about the values; the range keeps d away from inf / NaN)
    auto q8_blocks = [&](size_t n) {
        std::vector<uint8_t> v(n * Q8B);
        for (size_t b = 0; b < n; ++b) {
            uint8_t* o = &v[b * Q8B];
            const uint16_t d = (uint16_t) (((rng() & 1u) << 15) | ((1u + rng() % 30u) << 10) | (rng() & 1023u));
            std::memcpy(o, &d, 2);
            for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) rng();
        }
        return v;
    };
    const std::vector<uint8_t> qd = q8_blocks((size_t) LR * (D / 32));       // [LR][D]
    const std::vector<uint8_t> qu = q8_blocks((size_t) D * (LR / 32));       // [D][LR]
    const std::vector<uint8_t> qi = q8_blocks((size_t) HC * (D / 32));       // [HC][D]
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    for (auto& x : wi) x = (uint16_t) (rng() & 0x3f80);                      // dummy bf16 values (the bench never reads them: q8_inject is set)
    uint8_t *dqd, *dqu, *dqi;
    uint16_t *dwi;
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix, *dpart, *dssg;
    ck(strata::mem_route::routed_cudaMalloc((void**) &dqd, qd.size()), "malloc q8_down");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dqu, qu.size()), "malloc q8_up");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dqi, qi.size()), "malloc q8_inject");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dwi, wi.size() * 2), "malloc w_inject");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dR, R.size() * 4), "malloc R");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dbo, bo.size() * 4), "malloc bo");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dinj, inj.size() * 4), "malloc inj");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dwn, wn.size() * 4), "malloc w_norm");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dlo, (size_t) TM * LR * 4), "malloc lo");
    ck(strata::mem_route::routed_cudaMalloc((void**) &drs, (size_t) TM * HC * 4), "malloc rs");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dio, (size_t) TM * HC * 4), "malloc inject_out");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dmix, (size_t) TM * N * 4), "malloc mixed");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dpart, (size_t) TM * Q8_NKC * PR * 4), "malloc part");
    ck(strata::mem_route::routed_cudaMalloc((void**) &dssg, (size_t) TM * Q8_NKC * 4), "malloc ssg");
    ck(cudaMemcpy(dqd, qd.data(), qd.size(), cudaMemcpyHostToDevice), "copy q8_down");
    ck(cudaMemcpy(dqu, qu.data(), qu.size(), cudaMemcpyHostToDevice), "copy q8_up");
    ck(cudaMemcpy(dqi, qi.data(), qi.size(), cudaMemcpyHostToDevice), "copy q8_inject");
    ck(cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice), "copy w_inject");
    ck(cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "copy bo");
    ck(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "copy inj");
    ck(cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "copy w_norm");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    ShapeBufs b{dqd, dqu, dqi, dwi, dR, dbo, dinj, dwn, dlo, drs, dio, dmix, dpart, dssg, s, e0, e1, R.data()};
    std::printf("== %s: N %d, hc_lr %d, D %d ==\n", name, N, LR, D);
    t_lo = std::max(1, std::min(t_lo, K::kFusedGrMaxT));
    t_hi = std::max(t_lo, std::min(t_hi, K::kFusedGrMaxT));
    for (int T = t_lo; T <= t_hi; ++T)
        switch (T) {
            case 1: run_T<Q4, 1>(b, iters, check, failures); break;
            case 2: run_T<Q4, 2>(b, iters, check, failures); break;
            case 3: run_T<Q4, 3>(b, iters, check, failures); break;
            case 4: run_T<Q4, 4>(b, iters, check, failures); break;
            case 5: run_T<Q4, 5>(b, iters, check, failures); break;
            case 6: run_T<Q4, 6>(b, iters, check, failures); break;
            case 7: run_T<Q4, 7>(b, iters, check, failures); break;
            default: run_T<Q4, 8>(b, iters, check, failures); break;
        }
    strata::mem_route::routed_cudaFree(dqd); strata::mem_route::routed_cudaFree(dqu); strata::mem_route::routed_cudaFree(dqi); strata::mem_route::routed_cudaFree(dwi);
    strata::mem_route::routed_cudaFree(dR); strata::mem_route::routed_cudaFree(dbo); strata::mem_route::routed_cudaFree(dinj); strata::mem_route::routed_cudaFree(dwn);
    strata::mem_route::routed_cudaFree(dlo); strata::mem_route::routed_cudaFree(drs); strata::mem_route::routed_cudaFree(dio); strata::mem_route::routed_cudaFree(dmix); strata::mem_route::routed_cudaFree(dpart); strata::mem_route::routed_cudaFree(dssg);
    cudaStreamDestroy(s);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = 200, t_lo = 1, t_hi = 8;
    bool check = false;
    int shape = -1;   // -1: both, 0: Flash-Next, 1: Qwen4
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--check") check = true;
        else if (a == "--flash") shape = 0;
        else if (a == "--qwen4") shape = 1;
        else pos.push_back(a);
    }
    if (!pos.empty()) iters = std::atoi(pos[0].c_str());
    if (pos.size() > 1) t_lo = std::atoi(pos[1].c_str());
    if (pos.size() > 2) t_hi = std::atoi(pos[2].c_str());
    int failures = 0;
    if (shape != 0) run_shape<false>(iters, t_lo, t_hi, check, failures);
    if (shape != 1) run_shape<true>(iters, t_lo, t_hi, check, failures);
    if (check) std::printf("hc_q8_load_bench --check: %d differing\n", failures);
    return failures ? 1 : 0;
}