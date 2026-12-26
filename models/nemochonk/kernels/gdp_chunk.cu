// models/nemochonk/kernels/gdp_chunk.cu - the chunked WY prefill's device kernels, ONE source for CUDA
// (nvcc) and HIP (hipcc).  Four tiers over gdp_chunk.hpp's one math:
//
//   Fma     - every arch (the sm_61 / P40 tier) and HIP without WMMA: the portable body
//             (gdp_chunk_body.inc) as three kernels - a cumsum, a kkt that builds the chunk's A / P
//             tiles, and a chunk-serial scan that keeps one state column per thread.  The CPU backend
//             runs the very same body, so a column's chunks agree to the ulp between them.
//   Wmma    - CUDA sm_70+: the chunk's matmuls on FP16 WMMA (m16n16k16, FP32 accumulate), the solve
//             still FMA (QFN's gdn_chunk.cu wmma variant: f16 operands, f32 accumulation / solve /
//             state - FP32-level, not the same bits).
//   Sm75    - CUDA sm_75+: FP16 hi/lo mma (m16n8k8, x = hi + lo, hi.hi + hi.lo + lo.hi - the lo.lo
//             term dropped), the explicit-T DeltaProduct form, a warp per (head, 16 value columns)
//             (QFN's gdn_chunk_sm75.cuh).
//   HipWmma - HIP gfx11 / gfx12 wave32 WMMA (the amdgcn builtins, DS4's ds4_gguf.cu pattern), the
//             same matmuls as the Wmma tier with the fragments scattered by hand.
//
// The TC tiers stage the chunk's operands through FP16: FP32-level parity with the step kernel, not
// bitwise (the plan's bars).  Geometry: the TC tiers are made of the family's pinned shape
// (d = 128, v = 64, r = 3) and refuse anything else at the launch site; the Fma tier takes any
// d <= 128, r <= 3 at runtime (the tests run a small one).
//
// POINTERS: the launch site hands every kernel the SEGMENT's base pointers (q / k / v / decay / beta /
// o offset by t0), so a kernel's tb = ch * CH is segment-local and n = T - t0 - tb.  The helpers that
// index a token / update within a chunk take that chunk's token-0 base (the segment base + tb * stride).
//
// The launch shapes are the correctness-first ones (N0): one (row, head) per CTA, the state slice in
// registers across the chunk-serial scan, the tiles staged in shared - tuning the block shapes and
// the occupancy is N0.11's gfx1201 pass.
#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/kernels/scratch_moves.hpp"

#include "gdp_body.inc"
#include "gdp_chunk_body.inc"

#include <cuda_runtime.h>
#include <cuda_fp16.h>   // (HIP: hip_compat's, hip_fp16.h - the workspace's __half tiles are host code on both)
#if !defined(__HIPCC__)
#include <mma.h>
#endif

#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// the null stream orders every launch already; a host sync after each call is a debugging aid (NEMOCHONK_SYNC=1)
void sync(const char* what, void* stream) {
    static const bool dbg = std::getenv("NEMOCHONK_SYNC") != nullptr;
    if (stream == nullptr && dbg) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

// ---- the half conversions, one definition per backend (the shared helpers are templated on the half
// type: __half under CUDA, _Float16 under HIP - DS4's split)
#if defined(__HIPCC__)
NC_DEVICE _Float16 gdp_h(float x) { return (_Float16) x; }
NC_DEVICE float gdp_u(_Float16 x) { return (float) x; }
using gdp_half = _Float16;   // (the workspace's tile pointer: the same split, for the host-side struct)
#else
NC_DEVICE __half gdp_h(float x) { return __float2half_rn(x); }
NC_DEVICE float gdp_u(__half x) { return __half2float(x); }
using gdp_half = __half;
#endif

// ---------------------------------------------------------------- the cumsum (every tier)
// gcum[(ch * rh_total + rh) * CH + t] = the chunk's inclusive cumsum of the pre-exp decay.  One block
// per (chunk, row*head), thread 0 serial - the body's gdp_chunk_cumsum, the CPU backend's order.
__global__ void __launch_bounds__(32) gdp_chunk_cumsum_kernel(float* __restrict__ gcum,
                                                              const float* __restrict__ decay, int64_t rows,
                                                              int64_t h, int64_t rh_total, int nch,
                                                              int64_t T, int64_t t0) {
    if (threadIdx.x != 0) return;
    const int64_t ch = blockIdx.x, rh = blockIdx.y, tb = ch * kGdpChunkCH;
    const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
    if (n <= 0) return;
    const float* gg = decay + tb * rows * h + (rh / h) * h + (rh % h);
    gdp_chunk_cumsum(gg, rows * h, gcum + (ch * rh_total + rh) * kGdpChunkCH, n);
}

// ---------------------------------------------------------------- the Fma tier (every arch)
// The chunk's A / P tiles, built once per (chunk, row, head) into the global workspace: the kkt kernel
// stages the chunk's k and q rows in shared (padded rows), the Gram per entry (thread = a row of A, a
// column of P), and copies the tiles out.  The live region only (A strict lower m' < m, P the
// staircase m < (t+1) r) - the scan reads exactly that.
__global__ void __launch_bounds__(128) gdp_chunk_kkt_kernel(float* __restrict__ ap,
                                                            const float* __restrict__ gcum,
                                                            const float* __restrict__ k,
                                                            const float* __restrict__ q,
                                                            const float* __restrict__ beta, int64_t rows,
                                                            int64_t h, int64_t d, int64_t r,
                                                            int64_t rh_total, int nch, int64_t T,
                                                            int64_t t0) {
    extern __shared__ float sh[];
    const int64_t SP = d + 1;                    // padded rows: the Gram's strided reads land on banks
    float* sk = sh;                              // [r*CH][SP] the k rows (M = r * n live)
    float* sq = sk + kGdpChunkM * SP;            // [CH][SP]   the q rows
    float* skk = sq + kGdpChunkCH * SP;          // [at][at]   A (at = r * CH, the uniform tile stride)
    float* sqk = skk + kGdpChunkM * kGdpChunkM;  // [CH][at]   P
    float* cg = sqk + kGdpChunkCH * kGdpChunkM;  // [CH]       the cumsum
    const int64_t at = r * kGdpChunkCH;
    const int64_t ch = blockIdx.x, rh = blockIdx.y, tid = threadIdx.x, tb = ch * kGdpChunkCH;
    const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
    const int64_t M = r * n;
    const float* kbase = k + tb * rows * r * h * d + (rh / h) * r * h * d + (rh % h) * d;
    const float* qbase = q + tb * rows * h * d + (rh / h) * h * d + (rh % h) * d;
    const float* bbase = beta + tb * rows * r * h + (rh / h) * r * h + (rh % h);
    const int64_t ktok = rows * r * h * d, kup = h * d, qt = rows * h * d, bt = rows * r * h, bpu = h;
    if (tid < kGdpChunkM) {   // stage the k rows (zero past M)
        const int64_t m = tid, t = m / r, u = m % r;
        for (int64_t i = 0; i < d; ++i) sk[m * SP + i] = m < M ? kbase[t * ktok + u * kup + i] : 0.0f;
    }
    if (tid < kGdpChunkCH) {   // stage the q rows (zero past n) and the cumsum
        const int64_t t = tid;
        for (int64_t i = 0; i < d; ++i) sq[t * SP + i] = t < n ? qbase[t * qt + i] : 0.0f;
        cg[t] = gcum[(ch * rh_total + rh) * kGdpChunkCH + t];
    }
    __syncthreads();
    if (tid < M) {   // the Gram: A's row m and P's column m (the live entries only)
        const int64_t m = tid, t = m / r;
        const float bm = bbase[t * bt + (m % r) * bpu];
        for (int64_t mp = 0; mp < m; ++mp)
            skk[m * at + mp] =
                gdp_chunk_a_entry(gdp_chunk_dot(sk + m * SP, sk + mp * SP, d), expf(cg[t] - cg[mp / r]), bm);
        for (int64_t tt = t; tt < n; ++tt)
            sqk[tt * at + m] =
                gdp_chunk_p_entry(gdp_chunk_dot(sq + tt * SP, sk + m * SP, d), expf(cg[tt] - cg[t]));
    }
    __syncthreads();
    float* apb = ap + (ch * rh_total + rh) * gdp_chunk_ap_elems(r);   // copy the tiles out
    const int64_t na = at * at;
    for (int64_t p = tid; p < na + kGdpChunkCH * at; p += blockDim.x) apb[p] = p < na ? skk[p] : sqk[p - na];
}

// The chunk-serial scan: one thread per (row, head, v column), the state column packed into registers
// across the chunks, the body's gdp_chunk_col_scan per chunk (the solve, the readout, the state - the
// CPU backend's op order).  A / P from the workspace, c from the cumsum, k / q / v / beta from global.
__global__ void __launch_bounds__(64) gdp_chunk_fma_scan_kernel(float* __restrict__ state,
                                                                const float* __restrict__ ap,
                                                                const float* __restrict__ gcum,
                                                                const float* __restrict__ k,
                                                                const float* __restrict__ q,
                                                                const float* __restrict__ vbuf,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ o, int64_t rows,
                                                                int64_t h, int64_t v, int64_t d, int64_t r,
                                                                int64_t rh_total, int nch, int64_t T,
                                                                int64_t t0, float qdiv) {
    const int64_t rh = blockIdx.x, j = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= v) return;
    const int64_t row = rh / h, hh = rh % h;
    const int64_t S = d * h * v;
    float* strow = state + row * S + hh * v + j;   // the column: strow[i * h * v] = state[i]
    const float* kbase = k + row * r * h * d + hh * d;
    const float* qbase = q + row * h * d + hh * d;
    const float* vbase = vbuf + row * r * h * v + hh * v + j;
    const float* bbase = beta + row * r * h + hh;
    float* obase = o + row * h * v + hh * v + j;
    const int64_t ktok = rows * r * h * d, kup = h * d, qt = rows * h * d;
    const int64_t vt = rows * r * h * v, vu = h * v, bt = rows * r * h, bpu = h, ost = rows * h * v;
    const int64_t at = r * kGdpChunkCH;
    float col[kGdpChunkD], dlt[kGdpChunkM];
    for (int64_t i = 0; i < d; ++i) col[i] = strow[i * h * v];
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t tb = ch * kGdpChunkCH;
        const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
        if (n <= 0) break;
        const float* A = ap + ((int64_t) ch * rh_total + rh) * gdp_chunk_ap_elems(r);
        const float* P = A + at * at;
        const float* c = gcum + ((int64_t) ch * rh_total + rh) * kGdpChunkCH;
        gdp_chunk_col_scan(A, P, c, col, dlt, kbase + tb * ktok, ktok, kup, vbase + tb * vt, vt, vu,
                           qbase + tb * qt, qt, bbase + tb * bt, bt, bpu, obase + tb * ost, ost, at, d, r, n,
                           qdiv);
    }
    for (int64_t i = 0; i < d; ++i) strow[i * h * v] = col[i];
}

// ---------------------------------------------------------------- the shared TC helpers
// The fold / solve / readout / dlt16 / staging steps the Wmma and HipWmma tiers share (the explicit-T
// form's matmul stages); templated on the half type so CUDA's __half and HIP's _Float16 both
// instantiate.  at = the uniform tile stride (M = 48), 32 the value columns a CTA owns.  The helpers
// that index a token / update within a chunk take that chunk's token-0 base.

// As[m][mp] = beta_m exp(c_t - c_t') (K K^T)[m][mp] (m' < m, m < M), the rest zero - the whole tile
// written every chunk (no stale read).
template <typename HF>
NC_DEVICE void gdp_chunk_fold_kk(HF* As, const float* Ug, const float* cg, const float* betabase,
                                 int64_t bt, int64_t bpu, int64_t at, int64_t M, int64_t r, int tid,
                                 int nthreads) {
    for (int64_t p = tid; p < at * at; p += nthreads) {
        const int64_t m = p / at, mp = p % at;
        float a = 0.0f;
        if (mp < m && m < M) {
            const int64_t t = m / r, t2 = mp / r;
            a = gdp_chunk_a_entry(Ug[p], expf(cg[t] - cg[t2]), betabase[t * bt + (m % r) * bpu]);
        }
        As[p] = gdp_h(a);
    }
}

// Ps[t][m] = exp(c_t - c_t(m)) (Q K^T)[t][m] (t < n, m < (t+1) r), the rest zero.
template <typename HF>
NC_DEVICE void gdp_chunk_fold_qk(HF* Ps, const float* Ug, const float* cg, int64_t at, int64_t n,
                                 int64_t r, int tid, int nthreads) {
    for (int64_t p = tid; p < kGdpChunkCH * at; p += nthreads) {
        const int64_t t = p / at, m = p % at;
        float a = 0.0f;
        if (t < n && m < (t + 1) * r) a = gdp_chunk_p_entry(Ug[p], expf(cg[t] - cg[m / r]));
        Ps[p] = gdp_h(a);
    }
}

// The solve, warp 0's 32 lanes one value column each: dlt_m = beta_m (v_m - e^{c_t} u_m) - sum A dlt,
// eight independent accumulator chains (QFN's gdn_chunk.cu).  u from the U GEMM's output (Ug), e^{c_t}
// from the staged decay factors (exs, stride 2: exs[2t] = e^{c_t}, exs[2t+1] = e^{sigma - c_t}).
// betabase / vbase are the chunk's token-0 bases.
template <typename HF>
NC_DEVICE void gdp_chunk_w_solve(float* dlt, const HF* As, const float* Ug, const float* exs,
                                 const float* betabase, const float* vbase, int64_t bt, int64_t bpu,
                                 int64_t vt, int64_t vu, int64_t at, int64_t M, int64_t r, int lane) {
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u = m % r;
        float d[8];
        d[0] = betabase[t * bt + u * bpu] * (vbase[t * vt + u * vu + lane] - exs[t * 2] * Ug[m * 32 + lane]);
#pragma unroll
        for (int q = 1; q < 8; ++q) d[q] = 0.0f;
        int64_t s0 = 0;
#pragma unroll 1
        for (; s0 + 8 <= m; s0 += 8) {
#pragma unroll
            for (int q = 0; q < 8; ++q) d[q] = fmaf(-gdp_u(As[m * at + s0 + q]), dlt[(s0 + q) * 32 + lane], d[q]);
        }
#pragma unroll 1
        for (; s0 < m; ++s0) d[0] = fmaf(-gdp_u(As[m * at + s0]), dlt[s0 * 32 + lane], d[0]);
        dlt[m * 32 + lane] = (d[0] + d[1] + d[2] + d[3]) + (d[4] + d[5] + d[6] + d[7]);
    }
}

// dlt16 = f16(dlt), the dead updates (m >= M) zeroed - the o / state GEMMs read the whole tile.
template <typename HF>
NC_DEVICE void gdp_chunk_w_dlt16_build(HF* dlt16, const float* dlt, int64_t M, int tid, int nthreads) {
    for (int64_t i = tid; i < kGdpChunkM * 32; i += nthreads) dlt16[i] = gdp_h(i / 32 < M ? dlt[i] : 0.0f);
}

// dlt16 = f16(dlt * e^{sigma - c_t}) - the decay folded in for the state update (the dead rows stay 0).
template <typename HF>
NC_DEVICE void gdp_chunk_w_dlt16_decay(HF* dlt16, const float* dlt, const float* exs, int64_t M,
                                       int64_t r, int tid, int nthreads) {
    for (int64_t i = tid; i < kGdpChunkM * 32; i += nthreads) {
        const int64_t m = i / 32;
        if (m < M) dlt16[i] = gdp_h(dlt[i] * exs[(m / r) * 2 + 1]);
    }
}

// o_t = (o_intra_t + e^{c_t} qW_t) / sqrt(d): the readout's intra-chunk part (the o GEMM, staged in
// As's bytes) plus the state part (the U GEMM's qW rows), guarded t < n.  obase is the segment base.
NC_DEVICE void gdp_chunk_w_owrite(float* obase, const float* o_intra, const float* Ug, const float* exs,
                                  int64_t ost, int64_t tb, int64_t n, float qdiv, int tid, int nthreads) {
    for (int64_t i = tid; i < kGdpChunkCH * 32; i += nthreads) {
        const int64_t t = i / 32, c = i % 32;
        if (t < n) obase[(tb + t) * ost + c] = (o_intra[i] + exs[t * 2] * Ug[(kGdpChunkM + t) * 32 + c]) / qdiv;
    }
}

// The state slice in / out through the f32 staging (S1): in, S1 and the f16 image W16 (the U GEMM's
// operand); out, S1 from the accumulator fragments.  strow = state + row * S + hh * v + j0, the (i, c)
// element at strow[i * hv + c] (hv = h * v).
template <typename HF>
NC_DEVICE void gdp_chunk_state_in(float* S1, HF* W16, const float* strow, int64_t hv, int tid,
                                  int nthreads) {
    for (int64_t i = tid; i < 128 * 32; i += nthreads) {
        const float sv = strow[(i / 32) * hv + (i % 32)];
        S1[i] = sv;
        W16[i] = gdp_h(sv);
    }
}

NC_DEVICE void gdp_chunk_state_out(const float* S1, float* strow, int64_t hv, int tid, int nthreads) {
    for (int64_t i = tid; i < 128 * 32; i += nthreads) strow[(i / 32) * hv + (i % 32)] = S1[i];
}

// The chunk's k / q rows staged to f16 (zero past the live rows), the U GEMM's A operand [Ks; Qs].
// kbase / qbase are the segment bases; tb the segment-local chunk token base.
template <typename HF>
NC_DEVICE void gdp_chunk_stage_kq(HF* Ks, HF* Qs, const float* kbase, const float* qbase, int64_t tb,
                                  int64_t ktok, int64_t kup, int64_t qt, int64_t M, int64_t n, int64_t r,
                                  int tid, int nthreads) {
    for (int64_t i4 = tid; i4 < kGdpChunkM * kGdpChunkD / 4; i4 += nthreads) {
        const int64_t flat = i4 * 4, m = flat / kGdpChunkD, j4 = flat % kGdpChunkD;
        const int64_t t = m / r, u = m % r;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m < M) x = *reinterpret_cast<const float4*>(kbase + (tb + t) * ktok + u * kup + j4);
        HF* dst = Ks + m * kGdpChunkD + j4;
        dst[0] = gdp_h(x.x);
        dst[1] = gdp_h(x.y);
        dst[2] = gdp_h(x.z);
        dst[3] = gdp_h(x.w);
    }
    for (int64_t i4 = tid; i4 < kGdpChunkCH * kGdpChunkD / 4; i4 += nthreads) {
        const int64_t flat = i4 * 4, t = flat / kGdpChunkD, j4 = flat % kGdpChunkD;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < n) x = *reinterpret_cast<const float4*>(qbase + (tb + t) * qt + j4);
        HF* dst = Qs + t * kGdpChunkD + j4;
        dst[0] = gdp_h(x.x);
        dst[1] = gdp_h(x.y);
        dst[2] = gdp_h(x.z);
        dst[3] = gdp_h(x.w);
    }
}

// The staged decay factors: exs[2t] = e^{c_t}, exs[2t+1] = e^{sigma - c_t} (sigma = c_{n-1}).
NC_DEVICE void gdp_chunk_stage_ex(float* exs, const float* cg, int64_t n, int tid) {
    if (tid < n) {
        const float sg = cg[n - 1];
        exs[tid * 2] = expf(cg[tid]);
        exs[tid * 2 + 1] = expf(sg - cg[tid]);
    }
}

#if !defined(__HIPCC__)
// ---------------------------------------------------------------- the Wmma tier (CUDA sm_70+)
// One (row, head, 32-column slice) per CTA, the state slice in f32 accumulator fragments across the
// chunk-serial scan.  Per chunk: stage k / q to f16, the state slice's f16 image, the Grams (K K^T and
// Q K^T) folded into the f16 A / P tiles, U = [K; Q] W (u and qW for every update / token at once),
// the FMA solve, the o and state GEMMs on the tensor cores.  f16 operands, f32 accumulation / solve /
// state (QFN's gdn_chunk.cu wmma variant).
__global__ void __launch_bounds__(128) gdp_chunk_wmma_kernel(float* __restrict__ state,
                                                             const float* __restrict__ q,
                                                             const float* __restrict__ k,
                                                             const float* __restrict__ v,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ gcum,
                                                             float* __restrict__ o, int64_t rows, int64_t h,
                                                             int64_t rh_total, int nch, int64_t T,
                                                             int64_t t0, float qdiv) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wmma = ::nvcuda::wmma;
    // the dynamic tile (kGdpChunkWmmaSmem = 49280 B, past the 48 KB default - the opt-in gate):
    extern __shared__ __align__(16) unsigned char smem[];
    __half* Ks = reinterpret_cast<__half*>(smem);                       // [48][128]
    __half* Qs = Ks + kGdpChunkM * kGdpChunkD;                          // [16][128]
    __half* W16 = Qs + kGdpChunkCH * kGdpChunkD;                        // [128][32]
    float* Ug = reinterpret_cast<float*>(W16 + 128 * 32);               // f32: Gram 48x48 / U 64x32
    __half* As = reinterpret_cast<__half*>(Ug + 9216 / 4);              // [48][48]
    __half* Ps = As + kGdpChunkM * kGdpChunkM;                          // [16][48]
    float* dlt = reinterpret_cast<float*>(Ps + kGdpChunkCH * kGdpChunkM);   // [48][32] f32
    __half* dlt16 = reinterpret_cast<__half*>(dlt + kGdpChunkM * 32);   // [48][32]
    float* ex = reinterpret_cast<float*>(dlt16 + kGdpChunkM * 32);      // [16][2]
    float* S1 = Ug;   // the fragment staging: 128x32 f32 (Ug, As, Ps and dlt's first rows - dead at a refresh)

    const int64_t rh = blockIdx.x, row = rh / h, hh = rh % h;
    const int64_t j0 = (int64_t) blockIdx.y * 32;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int64_t hv = h * kGdpChunkV, S = kGdpChunkD * hv;
    float* strow = state + row * S + hh * kGdpChunkV + j0;
    const float* kbase = k + row * kGdpChunkR * h * kGdpChunkD + hh * kGdpChunkD;
    const float* qbase = q + row * h * kGdpChunkD + hh * kGdpChunkD;
    const float* vbase = v + row * kGdpChunkR * h * kGdpChunkV + hh * kGdpChunkV + j0;
    const float* bbase = beta + row * kGdpChunkR * h + hh;
    float* obase = o + row * h * kGdpChunkV + hh * kGdpChunkV + j0;
    const int64_t ktok = rows * kGdpChunkR * h * kGdpChunkD, kup = h * kGdpChunkD, qt = rows * h * kGdpChunkD;
    const int64_t vt = rows * kGdpChunkR * h * kGdpChunkV, vu = h * kGdpChunkV;
    const int64_t bt = rows * kGdpChunkR * h, bpu = h, ost = rows * h * kGdpChunkV;
    constexpr int64_t at = kGdpChunkM;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> wF[2][2];
    gdp_chunk_state_in<__half>(S1, W16, strow, hv, tid, 128);
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::load_matrix_sync(wF[mi][nj], S1 + (w * 32 + 16 * mi) * 32 + 16 * nj, 32, wmma::mem_row_major);

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t tb = ch * kGdpChunkCH;
        const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
        if (n <= 0) break;
        const int64_t M = kGdpChunkR * n;
        const float* cg = gcum + ((int64_t) ch * rh_total + rh) * kGdpChunkCH;
        const float* bbase_c = bbase + tb * bt;
        const float* vbase_c = vbase + tb * vt;
        gdp_chunk_stage_kq<__half>(Ks, Qs, kbase, qbase, tb, ktok, kup, qt, M, n, kGdpChunkR, tid, 128);
        gdp_chunk_stage_ex(ex, cg, n, tid);
        // the state slice's f16 image: the fragments to S1, then W16 (S1 done before Ug becomes the Gram scratch)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(S1 + (w * 32 + 16 * mi) * 32 + 16 * nj, wF[mi][nj], 32, wmma::mem_row_major);
        __syncthreads();
        for (int64_t i = tid; i < 128 * 32; i += 128) W16[i] = gdp_h(S1[i]);
        __syncthreads();
        // Gram K K^T -> Ug, fold into As (warps 0-2 the three 16-row tiles)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> gF[3];
            if (w < 3) {
#pragma unroll
                for (int nj = 0; nj < 3; ++nj) wmma::fill_fragment(gF[nj], 0.0f);
                for (int kk = 0; kk < kGdpChunkD / 16; ++kk) {
                    wmma::load_matrix_sync(aF, Ks + (w * 16) * kGdpChunkD + kk * 16, kGdpChunkD);
#pragma unroll
                    for (int nj = 0; nj < 3; ++nj) {
                        wmma::load_matrix_sync(bF, Ks + kk * 16 + (16 * nj) * kGdpChunkD, kGdpChunkD);
                        wmma::mma_sync(gF[nj], aF, bF, gF[nj]);
                    }
                }
#pragma unroll
                for (int nj = 0; nj < 3; ++nj)
                    wmma::store_matrix_sync(Ug + (w * 16) * at + 16 * nj, gF[nj], at, wmma::mem_row_major);
            }
            __syncthreads();
            gdp_chunk_fold_kk<__half>(As, Ug, cg, bbase_c, bt, bpu, at, M, kGdpChunkR, tid, 128);
            __syncthreads();
        }
        // Gram Q K^T -> Ug, fold into Ps (warp 0 the one 16-row tile)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> gF[3];
            if (w == 0) {
#pragma unroll
                for (int nj = 0; nj < 3; ++nj) wmma::fill_fragment(gF[nj], 0.0f);
                for (int kk = 0; kk < kGdpChunkD / 16; ++kk) {
                    wmma::load_matrix_sync(aF, Qs + kk * 16, kGdpChunkD);
#pragma unroll
                    for (int nj = 0; nj < 3; ++nj) {
                        wmma::load_matrix_sync(bF, Ks + kk * 16 + (16 * nj) * kGdpChunkD, kGdpChunkD);
                        wmma::mma_sync(gF[nj], aF, bF, gF[nj]);
                    }
                }
#pragma unroll
                for (int nj = 0; nj < 3; ++nj) wmma::store_matrix_sync(Ug + 16 * nj, gF[nj], at, wmma::mem_row_major);
            }
            __syncthreads();
            gdp_chunk_fold_qk<__half>(Ps, Ug, cg, at, n, kGdpChunkR, tid, 128);
            __syncthreads();
        }
        // U = [Ks; Qs] W16 -> Ug (rows 0..47 u, 48..63 qW); warp w the 16 rows w*16..
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> uF[2];
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(uF[nj], 0.0f);
            for (int kk = 0; kk < kGdpChunkD / 16; ++kk) {
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::load_matrix_sync(bF[nj], W16 + kk * 16 * 32 + 16 * nj, 32);
                wmma::load_matrix_sync(aF, Ks + (w * 16) * kGdpChunkD + kk * 16, kGdpChunkD);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(uF[nj], aF, bF[nj], uF[nj]);
            }
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + (w * 16) * 32 + 16 * nj, uF[nj], 32, wmma::mem_row_major);
            __syncthreads();
        }
        // the solve (warp 0), then dlt16
        if (w == 0)
            gdp_chunk_w_solve<__half>(dlt, As, Ug, ex, bbase_c, vbase_c, bt, bpu, vt, vu, at, M, kGdpChunkR, lane);
        __syncthreads();
        gdp_chunk_w_dlt16_build<__half>(dlt16, dlt, M, tid, 128);
        __syncthreads();
        // o_intra = Ps dlt16 on the tensor cores, staged into As's bytes (warp 0 the two column tiles)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oF[2];
            if (w == 0) {
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(oF[nj], 0.0f);
                for (int kk = 0; kk < kGdpChunkM / 16; ++kk) {
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) wmma::load_matrix_sync(bF[nj], dlt16 + kk * 16 * 32 + 16 * nj, 32);
                    wmma::load_matrix_sync(aF, Ps + kk * 16, at);
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(oF[nj], aF, bF[nj], oF[nj]);
                }
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    wmma::store_matrix_sync(reinterpret_cast<float*>(As) + 16 * nj, oF[nj], 32, wmma::mem_row_major);
            }
            __syncthreads();
        }
        gdp_chunk_w_owrite(obase, reinterpret_cast<float*>(As), Ug, ex, ost, tb, n, qdiv, tid, 128);
        __syncthreads();
        // dlt16 = f16(dlt * e^{sigma - c_t}), then the state GEMM: wF += Ks^T dlt16 (warp w the rows w*32..)
        gdp_chunk_w_dlt16_decay<__half>(dlt16, dlt, ex, M, kGdpChunkR, tid, 128);
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            const float sg_exp = ex[(n - 1) * 2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                    for (int e = 0; e < 8; ++e) wF[mi][nj].x[e] *= sg_exp;
            for (int kk = 0; kk < kGdpChunkM / 16; ++kk) {
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::load_matrix_sync(bF[nj], dlt16 + kk * 16 * 32 + 16 * nj, 32);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, Ks + (w * 32 + 16 * mi) + kk * 16 * kGdpChunkD, kGdpChunkD);
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(wF[mi][nj], aF, bF[nj], wF[mi][nj]);
                }
            }
        }
        __syncthreads();   // every read of this chunk's Ks / dlt16 done before the next chunk stages
    }
    // the state slice out through S1
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::store_matrix_sync(S1 + (w * 32 + 16 * mi) * 32 + 16 * nj, wF[mi][nj], 32, wmma::mem_row_major);
    __syncthreads();
    gdp_chunk_state_out(S1, strow, hv, tid, 128);
#endif
}

// ---------------------------------------------------------------- the Sm75 tier (CUDA sm_75+)
// The FP16 hi/lo mma tier (QFN's gdn_chunk_sm75.cuh): a warp per (head, 16 value columns), the state
// slice transposed (S^T) in mma accumulator registers, the explicit-T DeltaProduct form.  Before a
// split an operand is scaled by a power of two (exact) into [2^12, 2^13); q / k by 2^8.
constexpr float kGdpQkScale = 256.0f;
constexpr int kSm75SP = kGdpChunkD + 1;   // the prep's padded row stride
// the prep's dynamic tile: sk + sq (padded), skk + sqk (the Grams), cg + the scale reduction
constexpr int kSm75PrepSmem = (int) ((kGdpChunkM * kSm75SP + kGdpChunkCH * kSm75SP + kGdpChunkM * kGdpChunkM
                                      + kGdpChunkCH * kGdpChunkM + kGdpChunkCH + 4) *
                                     4);
static_assert(kSm75PrepSmem <= 48 * 1024, "the sm_75 prep tile stays under the 48 KB default");
constexpr int kSm75ScanSmem = (int) gdp_chunk_sm75_smem();
static_assert(kSm75ScanSmem <= 48 * 1024, "the sm_75 scan tile stays under the 48 KB default");

__device__ __forceinline__ float gdp_warp_max(float m) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    return m;
}
// a power of two putting m (>= 0) in [2^12, 2^13), and its inverse (both exact); 1 for 0
__device__ __forceinline__ float gdp_p2_scale(float m, float& inv) {
    const int e = (int) ((__float_as_uint(m) >> 23) & 0xff) - 127;
    const int s = e == -127 ? 0 : max(-64, min(64, 12 - e));
    inv = __uint_as_float((uint32_t) (127 - s) << 23);
    return __uint_as_float((uint32_t) (127 + s) << 23);
}
__device__ __forceinline__ void gdp_split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 b = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - b.x, x1 - b.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
__device__ __forceinline__ void gdp_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
#endif
}
// d += (ahi + alo)(bhi + blo) without alo.blo
__device__ __forceinline__ void gdp_mma3(float (&d)[4], const uint32_t (&ah)[2], const uint32_t (&al)[2],
                                         uint32_t bh, uint32_t bl) {
    gdp_mma(d, ah[0], ah[1], bh);
    gdp_mma(d, ah[0], ah[1], bl);
    gdp_mma(d, al[0], al[1], bh);
}
__device__ __forceinline__ void gdp_ldsm4(uint32_t (&r)[4], const __half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
#endif
}
__device__ __forceinline__ void gdp_ldsm4t(uint32_t (&r)[4], const __half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
#endif
}
__device__ __forceinline__ void gdp_ldsm2(uint32_t& r0, uint32_t& r1, const __half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
#endif
}
__device__ __forceinline__ void gdp_ldsm2t(uint32_t& r0, uint32_t& r1, const __half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
#endif
}
// element (row t, col r) of a staged [rows][128] half array: 16-byte unit r / 8 XOR (t % 8)
__device__ __forceinline__ int gdp_swz(int t, int r) {
    return t * kGdpChunkD + ((((r >> 3) ^ (t & 7))) << 3) + (r & 7);
}

// The prep: per (chunk, row, head) the Grams, T = (I + A)^-1 by forward substitution (column i in
// thread i's registers), P's column, and T / P written as scaled hi/lo 8x8 tiles (+ the two inverse
// scales and gamma) for the scan.  T's 21 lower-triangular tiles (nt (nt+1) / 2 + ki), P's 12
// (mt * 6 + nt), each 64 hi then 64 lo halves.
__global__ void __launch_bounds__(128) gdp_chunk_sm75_prep_kernel(__half* __restrict__ tm,
                                                                  float* __restrict__ gms,
                                                                  const float* __restrict__ k,
                                                                  const float* __restrict__ q,
                                                                  const float* __restrict__ beta,
                                                                  const float* __restrict__ gcum,
                                                                  int64_t rows, int64_t h, int64_t rh_total,
                                                                  int nch, int64_t T, int64_t t0) {
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;                                   // [M][SP]   the k rows
    float* sq = sk + kGdpChunkM * kSm75SP;             // [CH][SP]  the q rows
    float* skk = sq + kGdpChunkCH * kSm75SP;           // [M][M]    k . k, then A
    float* sqk = skk + kGdpChunkM * kGdpChunkM;        // [CH][M]   q . k
    float* cg = sqk + kGdpChunkCH * kGdpChunkM;        // [CH]      the cumsum
    float* red = cg + kGdpChunkCH;                     // [8]       the scale reduction
    constexpr int64_t at = kGdpChunkM;
    const int64_t ch = blockIdx.x, rh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int64_t tb = ch * kGdpChunkCH;
    const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
    const int64_t M = kGdpChunkR * n;
    const float* kbase = k + tb * rows * kGdpChunkR * h * kGdpChunkD + (rh / h) * kGdpChunkR * h * kGdpChunkD
                         + (rh % h) * kGdpChunkD;
    const float* qbase = q + tb * rows * h * kGdpChunkD + (rh / h) * h * kGdpChunkD + (rh % h) * kGdpChunkD;
    const float* bbase = beta + tb * rows * kGdpChunkR * h + (rh / h) * kGdpChunkR * h + (rh % h);
    const int64_t ktok = rows * kGdpChunkR * h * kGdpChunkD, kup = h * kGdpChunkD, qt = rows * h * kGdpChunkD;
    const int64_t bt = rows * kGdpChunkR * h, bpu = h;
    if (tid < kGdpChunkM) {   // stage the k rows (zero past M)
        const int64_t m = tid, t = m / kGdpChunkR, u = m % kGdpChunkR;
        for (int64_t i = 0; i < kGdpChunkD; ++i)
            sk[m * kSm75SP + i] = m < M ? kbase[t * ktok + u * kup + i] : 0.0f;
    }
    if (tid < kGdpChunkCH) {   // stage the q rows (zero past n) and the cumsum (gamma[t >= n] = gamma[n-1])
        const int64_t t = tid;
        for (int64_t i = 0; i < kGdpChunkD; ++i) sq[t * kSm75SP + i] = t < n ? qbase[t * qt + i] : 0.0f;
        cg[t] = gcum[(ch * rh_total + rh) * kGdpChunkCH + (t < n ? t : n - 1)];
    }
    __syncthreads();
    if (tid < M) {   // the Grams: A's row m (k . k), P's column m (q . k)
        const int64_t m = tid, t = m / kGdpChunkR;
        for (int64_t mp = 0; mp < m; ++mp)
            skk[m * at + mp] = gdp_chunk_dot(sk + m * kSm75SP, sk + mp * kSm75SP, kGdpChunkD);
        for (int64_t tt = t; tt < n; ++tt)
            sqk[tt * at + m] = gdp_chunk_dot(sq + tt * kSm75SP, sk + m * kSm75SP, kGdpChunkD);
    }
    __syncthreads();
    if (tid < M) {   // A in place over the Gram: A[m][mp] = beta_m exp(c_t - c_t') (k . k)
        const int64_t m = tid, t = m / kGdpChunkR;
        const float bm = bbase[t * bt + (m % kGdpChunkR) * bpu];
        for (int64_t mp = 0; mp < m; ++mp)
            skk[m * at + mp] = gdp_chunk_a_entry(skk[m * at + mp], expf(cg[t] - cg[mp / kGdpChunkR]), bm);
    }
    __syncthreads();
    if (M < kGdpChunkM) {   // zero skk's dead rows before the T solve - a tail chunk never writes them
        const int64_t dead = (kGdpChunkM - M) * kGdpChunkM;   // and the solve reads all 48 rows
        for (int64_t e = tid; e < dead; e += 128) skk[M * at + e] = 0.0f;
    }
    __syncthreads();
    float tc[kGdpChunkM];
    float mt = 0.0f;
    if (tid < kGdpChunkM) {   // T = (I + A)^-1 by forward substitution, column i in registers
        const int64_t i = tid;
        for (int64_t t = 0; t < kGdpChunkM; ++t) tc[t] = 0.0f;
        for (int64_t t = i; t < kGdpChunkM; ++t) {
            float s = 0.0f;
            for (int64_t kk = i; kk < t; ++kk) s += skk[t * at + kk] * tc[kk];
            tc[t] = (t == i ? 1.0f : 0.0f) - s;
            mt = fmaxf(mt, fabsf(tc[t]));
        }
    }
    float pc[kGdpChunkCH];
    float mp_ = 0.0f;
    if (tid < kGdpChunkM) {   // P's column m and its max
        const int64_t m = tid, t2 = m / kGdpChunkR;
        for (int64_t t = 0; t < kGdpChunkCH; ++t) {
            const float p = (m < M && t >= t2 && t < n) ? expf(cg[t] - cg[t2]) * sqk[t * at + m] : 0.0f;
            pc[t] = p;
            mp_ = fmaxf(mp_, fabsf(p));
        }
    }
    mt = gdp_warp_max(mt);
    mp_ = gdp_warp_max(mp_);
    if ((tid & 31) == 0) {
        red[warp] = mt;
        red[warp + 4] = mp_;
    }
    __syncthreads();
    float it, ip;
    const float st = gdp_p2_scale(fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3])), it);
    const float sp = gdp_p2_scale(fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7])), ip);
    __half* T_ = tm + (ch * rh_total + rh) * gdp_chunk_sm75_tiles();
    __half* P_ = T_ + 21 * 128;
    if (tid < kGdpChunkM) {   // T's and P's tiles as scaled hi/lo halves
        const int64_t i = tid;
        for (int64_t t = i; t < kGdpChunkM; ++t) {
            const int nt = (int) (t >> 3), o = (nt * (nt + 1) / 2 + (int) (i >> 3)) * 128 + (int) (t & 7) * 8
                               + (int) (i & 7);
            const float tv = st * tc[t];
            const __half th = __float2half_rn(tv);
            T_[o] = th;
            T_[o + 64] = __float2half_rn(tv - __half2float(th));
        }
        for (int64_t t = 0; t < kGdpChunkCH; ++t) {
            const int o = ((int) (t >> 3) * 6 + (int) (i >> 3)) * 128 + (int) (t & 7) * 8 + (int) (i & 7);
            const float pv = sp * pc[t];
            const __half ph = __float2half_rn(pv);
            P_[o] = ph;
            P_[o + 64] = __float2half_rn(pv - __half2float(ph));
        }
    }
    float* gm = gms + (ch * rh_total + rh) * (kGdpChunkCH + 2);
    if (tid < kGdpChunkCH) gm[tid] = cg[tid];
    if (tid == 0) {
        gm[kGdpChunkCH] = it;
        gm[kGdpChunkCH + 1] = ip;
    }
}

// The scan: a warp per (head, 16 value columns), the state slice transposed (S^T, 16 columns x 128
// rows) in mma accumulator registers across the chunk-serial scan.  Per chunk: X^T = S^T K^T and
// QS^T = S^T Q^T, Y^T, D^T = Y^T T^T and o^T = e^g QS^T + D^T P^T, S^T = e^gL S^T + (decayed D)^T K.
__global__ void __launch_bounds__(128) gdp_chunk_sm75_scan_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ q,
                                                                  const float* __restrict__ k,
                                                                  const float* __restrict__ v,
                                                                  const float* __restrict__ beta,
                                                                  const __half* __restrict__ tm,
                                                                  const float* __restrict__ gms,
                                                                  float* __restrict__ o, int64_t rows,
                                                                  int64_t h, int64_t rh_total, int nch,
                                                                  int64_t T, int64_t t0, float qdiv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    extern __shared__ __align__(16) __half gsh[];
    __half* skh = gsh;                                   // [M][128] swizzled k hi
    __half* skl = skh + kGdpChunkM * kGdpChunkD;         // k lo
    __half* sqh = skl + kGdpChunkM * kGdpChunkD;         // [CH][128] q hi
    __half* sql = sqh + kGdpChunkCH * kGdpChunkD;        // q lo
    __half* stp = sqh + 2 * kGdpChunkCH * kGdpChunkD;    // T (21 tiles) then P (12), hi/lo
    float* sgam = reinterpret_cast<float*>(stp + gdp_chunk_sm75_tiles());   // [CH] gamma
    float* sgb = sgam + kGdpChunkCH;                                          // [M] beta
    const int64_t rh = blockIdx.x, row = rh / h, hh = rh % h;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c0 = warp * 16;
    const int g = lane >> 2, q4 = lane & 3;
    const int64_t hv = h * kGdpChunkV, S = kGdpChunkD * hv;
    float* strow = state + row * S + hh * kGdpChunkV + c0;
    const float* kbase = k + row * kGdpChunkR * h * kGdpChunkD + hh * kGdpChunkD;
    const float* qbase = q + row * h * kGdpChunkD + hh * kGdpChunkD;
    const float* vbase = v + row * kGdpChunkR * h * kGdpChunkV + hh * kGdpChunkV + c0;
    const float* bbase = beta + row * kGdpChunkR * h + hh;
    float* obase = o + row * h * kGdpChunkV + hh * kGdpChunkV + c0;
    const int64_t ktok = rows * kGdpChunkR * h * kGdpChunkD, kup = h * kGdpChunkD, qt = rows * h * kGdpChunkD;
    const int64_t vt = rows * kGdpChunkR * h * kGdpChunkV, vu = h * kGdpChunkV;
    const int64_t bt = rows * kGdpChunkR * h, bpu = h, ost = rows * h * kGdpChunkV;

    float st[kGdpChunkD / 8][4];   // S^T: state rows 8jt.., columns c0 + g / c0 + g + 8
#pragma unroll
    for (int jt = 0; jt < kGdpChunkD / 8; ++jt)
#pragma unroll
        for (int e = 0; e < 4; ++e) st[jt][e] = strow[(8 * jt + 2 * q4 + (e & 1)) * hv + g + 8 * (e >> 1)];

    auto stage = [&](int64_t tb_, int64_t n_) {
        const int64_t M_ = kGdpChunkR * n_;
        for (int64_t p = tid; p < kGdpChunkM * kGdpChunkD / 4; p += 128) {
            const int64_t flat = p * 4, m = flat / kGdpChunkD, r4 = flat % kGdpChunkD;
            const int64_t t = m / kGdpChunkR, u = m % kGdpChunkR;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M_) x = __ldg(reinterpret_cast<const float4*>(kbase + (tb_ + t) * ktok + u * kup + r4));
            uint2 hi, lo;
            gdp_split2(kGdpQkScale * x.x, kGdpQkScale * x.y, hi.x, lo.x);
            gdp_split2(kGdpQkScale * x.z, kGdpQkScale * x.w, hi.y, lo.y);
            const int o = gdp_swz((int) m, (int) r4);
            *reinterpret_cast<uint2*>(skh + o) = hi;
            *reinterpret_cast<uint2*>(skl + o) = lo;
        }
        for (int64_t p = tid; p < kGdpChunkCH * kGdpChunkD / 4; p += 128) {
            const int64_t flat = p * 4, t = flat / kGdpChunkD, r4 = flat % kGdpChunkD;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n_) x = __ldg(reinterpret_cast<const float4*>(qbase + (tb_ + t) * qt + r4));
            uint2 hi, lo;
            gdp_split2(kGdpQkScale * x.x, kGdpQkScale * x.y, hi.x, lo.x);
            gdp_split2(kGdpQkScale * x.z, kGdpQkScale * x.w, hi.y, lo.y);
            const int o = gdp_swz((int) t, (int) r4);
            *reinterpret_cast<uint2*>(sqh + o) = hi;
            *reinterpret_cast<uint2*>(sql + o) = lo;
        }
    };
    stage(0, T - t0 < kGdpChunkCH ? T - t0 : kGdpChunkCH);
    __syncthreads();

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t tb = ch * kGdpChunkCH;
        const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
        if (n <= 0) break;
        const int64_t M = kGdpChunkR * n;
        const int64_t slot = (int64_t) ch * rh_total + rh;
        // X^T = S^T K^T and QS^T = S^T Q^T (S^T scaled to [2^12, 2^13), q / k by 2^8)
        float ss, iss;
        {
            float m = 0.0f;
#pragma unroll
            for (int jt = 0; jt < kGdpChunkD / 8; ++jt)
#pragma unroll
                for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(st[jt][e]));
            ss = gdp_p2_scale(gdp_warp_max(m), iss);
        }
        float ax[kGdpChunkM / 8][4] = {}, aq[kGdpChunkCH / 8][4] = {};
        for (int kk = 0; kk < kGdpChunkD / 8; ++kk) {
            uint32_t ah[2], al[2];
            gdp_split2(ss * st[kk][0], ss * st[kk][1], ah[0], al[0]);
            gdp_split2(ss * st[kk][2], ss * st[kk][3], ah[1], al[1]);
            const int o = gdp_swz(lane, 8 * kk);
            uint32_t bkh[4], bkl[4], bkh45[2], bkl45[2], bqh[2], bql[2];
            gdp_ldsm4(bkh, skh + o);
            gdp_ldsm4(bkl, skl + o);
            const int o2 = gdp_swz(32 + (lane & 15), 8 * kk);
            gdp_ldsm2(bkh45[0], bkh45[1], skh + o2);
            gdp_ldsm2(bkl45[0], bkl45[1], skl + o2);
            const int oq = gdp_swz(lane & 15, 8 * kk);
            gdp_ldsm2(bqh[0], bqh[1], sqh + oq);
            gdp_ldsm2(bql[0], bql[1], sql + oq);
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt) {
                const uint32_t bh = nt < 4 ? bkh[nt] : bkh45[nt - 4];
                const uint32_t bl = nt < 4 ? bkl[nt] : bkl45[nt - 4];
                gdp_mma3(ax[nt], ah, al, bh, bl);
            }
#pragma unroll
            for (int nt = 0; nt < kGdpChunkCH / 8; ++nt) gdp_mma3(aq[nt], ah, al, bqh[nt], bql[nt]);
        }
        // this thread's v (updates 8nt + 2q4 + (e & 1), columns c0 + g + 8 (e >> 1))
        float vv[kGdpChunkM / 8][4];
#pragma unroll
        for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int64_t m = 8 * nt + 2 * q4 + e, t = m / kGdpChunkR, u = m % kGdpChunkR;
                const float* vr = vbase + (tb + t) * vt + u * vu + g;
                vv[nt][e] = m < M ? __ldg(vr) : 0.0f;
                vv[nt][e + 2] = m < M ? __ldg(vr + 8) : 0.0f;
            }
        // the chunk's T / P tiles, gamma and beta into shared
        __syncthreads();
        {
            constexpr int NU = (int) (gdp_chunk_sm75_tiles() * 2 / 16);   // uint4s of the tiles
            for (int p = tid; p < NU + kGdpChunkM + kGdpChunkCH; p += 128) {
                if (p < NU) {
                    reinterpret_cast<uint4*>(stp)[p] =
                        __ldg(reinterpret_cast<const uint4*>(tm + slot * gdp_chunk_sm75_tiles()) + p);
                } else {
                    const int u = p - NU;
                    if (u < kGdpChunkM) {
                        const int64_t m = u, t = m / kGdpChunkR, up = m % kGdpChunkR;
                        sgb[u] = m < M ? __ldg(bbase + (tb + t) * bt + up * bpu) : 0.0f;
                    } else {
                        sgam[u - kGdpChunkM] = __ldg(gms + slot * (kGdpChunkCH + 2) + (u - kGdpChunkM));
                    }
                }
            }
        }
        __syncthreads();
        const float* sc = gms + slot * (kGdpChunkCH + 2);
        float (&y)[kGdpChunkM / 8][4] = ax;   // Y^T over X^T, in place
        const float glast = sgam[kGdpChunkCH - 1];
        {
            const float ix = iss * (1.0f / kGdpQkScale);
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int64_t m = 8 * nt + 2 * q4 + e, t = m / kGdpChunkR;
                    const float ex = expf(sgam[t]), bta = sgb[m];
                    y[nt][e] = bta * (vv[nt][e] - ex * (ax[nt][e] * ix));
                    y[nt][e + 2] = bta * (vv[nt][e + 2] - ex * (ax[nt][e + 2] * ix));
                }
#pragma unroll
            for (int nt = 0; nt < kGdpChunkCH / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int tok = 8 * nt + 2 * q4 + e;
                    const float ex = expf(sgam[tok]);
                    aq[nt][e] *= ex * ix;
                    aq[nt][e + 2] *= ex * ix;
                }
        }
        // D^T = Y^T T^T (B[i][t] = T[t][i], the zero tiles above the diagonal skipped)
        float d[kGdpChunkM / 8][4] = {};
        {
            float m = 0.0f;
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(y[nt][e]));
            float iy;
            const float sy = gdp_p2_scale(gdp_warp_max(m), iy);
            const __half* tp = stp + (lane & 7) * 8 + ((lane >> 3) & 1) * 64;
#pragma unroll
            for (int ki = 0; ki < kGdpChunkM / 8; ++ki) {
                uint32_t ah[2], al[2];
                gdp_split2(sy * y[ki][0], sy * y[ki][1], ah[0], al[0]);
                gdp_split2(sy * y[ki][2], sy * y[ki][3], ah[1], al[1]);
#pragma unroll
                for (int nt = ki; nt < kGdpChunkM / 8; ++nt) {
                    uint32_t bh, bl;
                    gdp_ldsm2(bh, bl, tp + (nt * (nt + 1) / 2 + ki) * 128);
                    gdp_mma3(d[nt], ah, al, bh, bl);
                }
            }
            const float f = iy * __ldg(sc + kGdpChunkCH);
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) d[nt][e] *= f;
        }
        // the decayed Dd^T and the splits (D itself is not needed after)
        uint32_t dh[kGdpChunkM / 8][2], dl[kGdpChunkM / 8][2], eh[kGdpChunkM / 8][2], el[kGdpChunkM / 8][2];
        float id, idd;
        {
            float dec[kGdpChunkM / 8][2];   // update mu = 8nt + 2q4 + e decays from its token mu / r
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) dec[nt][e] = expf(glast - sgam[(8 * nt + 2 * q4 + e) / kGdpChunkR]);
            float m = 0.0f, mm = 0.0f;
#pragma unroll
            for (int nt = 0; nt < kGdpChunkM / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    m = fmaxf(m, fabsf(d[nt][e]));
                    mm = fmaxf(mm, fabsf(d[nt][e] * dec[nt][e & 1]));
                }
            const float sd = gdp_p2_scale(gdp_warp_max(m), id), sdd = gdp_p2_scale(gdp_warp_max(mm), idd);
#pragma unroll
            for (int kt = 0; kt < kGdpChunkM / 8; ++kt) {
                gdp_split2(sd * d[kt][0], sd * d[kt][1], dh[kt][0], dl[kt][0]);
                gdp_split2(sd * d[kt][2], sd * d[kt][3], dh[kt][1], dl[kt][1]);
                const float f0 = sdd * dec[kt][0], f1 = sdd * dec[kt][1];
                gdp_split2(f0 * d[kt][0], f1 * d[kt][1], eh[kt][0], el[kt][0]);
                gdp_split2(f0 * d[kt][2], f1 * d[kt][3], eh[kt][1], el[kt][1]);
            }
        }
        // o^T = e^g QS^T + D^T P^T (the accumulator starts at e^g QS^T over the products' scale)
        {
            const float ip = __ldg(sc + kGdpChunkCH + 1), f = id * ip, f_inv = 1.0f / f;
#pragma unroll
            for (int nt = 0; nt < kGdpChunkCH / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) aq[nt][e] *= f_inv;
            const __half* pp = stp + 21 * 128 + (lane & 7) * 8 + ((lane >> 3) & 1) * 64;
#pragma unroll
            for (int ki = 0; ki < kGdpChunkM / 8; ++ki)
#pragma unroll
                for (int nt = 0; nt < kGdpChunkCH / 8; ++nt) {
                    if (ki >= kGdpChunkR * (nt + 1)) continue;   // the staircase: P[t][m] live m < (t+1) r
                    uint32_t bh, bl;
                    gdp_ldsm2(bh, bl, pp + (nt * 6 + ki) * 128);
                    gdp_mma3(aq[nt], dh[ki], dl[ki], bh, bl);
                }
#pragma unroll
            for (int nt = 0; nt < kGdpChunkCH / 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int tok = 8 * nt + 2 * q4 + (e & 1), col = g + 8 * (e >> 1);
                    if (tok < n) obase[(tb + tok) * ost + col] = aq[nt][e] * f / qdiv;
                }
        }
        const bool more = ch + 1 < nch;
        // S^T = e^gL S^T + Dd^T K, accumulated at the products' scale sdd * 2^8
        {
            const float up = expf(glast) * (kGdpQkScale / idd), down = idd * (1.0f / kGdpQkScale);
#pragma unroll
            for (int nj = 0; nj < kGdpChunkD / 8; ++nj) {
                const int o = gdp_swz(lane, 8 * nj);
                uint32_t bh[4], bl[4], bh45[2], bl45[2];
                gdp_ldsm4t(bh, skh + o);
                gdp_ldsm4t(bl, skl + o);
                const int o2 = gdp_swz(32 + (lane & 15), 8 * nj);
                gdp_ldsm2t(bh45[0], bh45[1], skh + o2);
                gdp_ldsm2t(bl45[0], bl45[1], skl + o2);
#pragma unroll
                for (int e = 0; e < 4; ++e) st[nj][e] *= up;
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) gdp_mma3(st[nj], eh[kt], el[kt], bh[kt], bl[kt]);
                gdp_mma3(st[nj], eh[4], el[4], bh45[0], bl45[0]);
                gdp_mma3(st[nj], eh[5], el[5], bh45[1], bl45[1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) st[nj][e] *= down;
            }
        }
        __syncthreads();   // every read of this chunk's k / q done
        if (more) {
            const int64_t tb2 = tb + kGdpChunkCH;
            stage(tb2, T - t0 - tb2 < kGdpChunkCH ? T - t0 - tb2 : kGdpChunkCH);
            __syncthreads();
        }
    }
#pragma unroll
    for (int jt = 0; jt < kGdpChunkD / 8; ++jt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            strow[(8 * jt + 2 * q4 + (e & 1)) * hv + g + 8 * (e >> 1)] = st[jt][e];
#endif
}
#endif  // !HIPCC

#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
// ---------------------------------------------------------------- the HipWmma tier (HIP gfx11 / gfx12)
// The same matmuls as the Wmma tier on an AMD wave32 GPU's WMMA (RDNA3 / RDNA3.5 gfx11, RDNA4 gfx12):
// each lane gives its row / column's 16 values of a k-step (gfx12: its half of them) and holds 8 of
// the 16 x 16 results (DS4's ds4_gguf.cu pattern, the fragments scattered by hand).
using h16v = _Float16 __attribute__((ext_vector_type(16)));
using f8v = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f8v gdp_set_wmma(h16v a, h16v b, f8v c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int gdp_set_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
// C[arow0 + row][brow0 + col] += sum_kk A[..][kk] B[..][kk].  A_ROW / B_ROW pick a row load
// (X[(row0 + l16) * ld + kk + i] - the built-in's C = A B^T) or a column load
// (X[(kk + i) * ld + row0 + l16] - the transposed operand).  The result's rows are
// set_wmma_row(i, hi), its column l16.
template <bool A_ROW, bool B_ROW>
__device__ __forceinline__ f8v gdp_mma16(f8v c, const _Float16* A, int arow0, int lda, const _Float16* B,
                                         int brow0, int ldb, int kk, int l16) {
    h16v a, b;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = A_ROW ? A[(arow0 + l16) * lda + kk + i] : A[(kk + i) * lda + arow0 + l16];
        b[i] = B_ROW ? B[(brow0 + l16) * ldb + kk + i] : B[(kk + i) * ldb + brow0 + l16];
    }
    return gdp_set_wmma(a, b, c);
}
// scatter an accumulator's 8 results to C[arow0 + set_wmma_row(i, hi)][brow0 + l16]
__device__ __forceinline__ void gdp_scatter16(float* C, int ldc, int arow0, int brow0, int l16, int hi,
                                              const f8v& c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) C[(arow0 + gdp_set_wmma_row(i, hi)) * ldc + brow0 + l16] = c[i];
}

__global__ void __launch_bounds__(128) gdp_chunk_hip_kernel(float* __restrict__ state,
                                                            const float* __restrict__ q,
                                                            const float* __restrict__ k,
                                                            const float* __restrict__ v,
                                                            const float* __restrict__ beta,
                                                            const float* __restrict__ gcum,
                                                            float* __restrict__ o, int64_t rows, int64_t h,
                                                            int64_t rh_total, int nch, int64_t T,
                                                            int64_t t0, float qdiv) {
    extern __shared__ __align__(16) unsigned char smem[];
    _Float16* Ks = reinterpret_cast<_Float16*>(smem);                       // [48][128]
    _Float16* Qs = Ks + kGdpChunkM * kGdpChunkD;                            // [16][128]
    _Float16* W16 = Qs + kGdpChunkCH * kGdpChunkD;                          // [128][32]
    float* Ug = reinterpret_cast<float*>(W16 + 128 * 32);                   // f32: Gram 48x48 / U 64x32
    _Float16* As = reinterpret_cast<_Float16*>(Ug + 9216 / 4);              // [48][48]
    _Float16* Ps = As + kGdpChunkM * kGdpChunkM;                            // [16][48]
    float* dlt = reinterpret_cast<float*>(Ps + kGdpChunkCH * kGdpChunkM);   // [48][32] f32
    _Float16* dlt16 = reinterpret_cast<_Float16*>(dlt + kGdpChunkM * 32);   // [48][32]
    float* ex = reinterpret_cast<float*>(dlt16 + kGdpChunkM * 32);          // [16][2]
    float* S1 = Ug;

    const int64_t rh = blockIdx.x, row = rh / h, hh = rh % h;
    const int64_t j0 = (int64_t) blockIdx.y * 32;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int64_t hv = h * kGdpChunkV, S = kGdpChunkD * hv;
    float* strow = state + row * S + hh * kGdpChunkV + j0;
    const float* kbase = k + row * kGdpChunkR * h * kGdpChunkD + hh * kGdpChunkD;
    const float* qbase = q + row * h * kGdpChunkD + hh * kGdpChunkD;
    const float* vbase = v + row * kGdpChunkR * h * kGdpChunkV + hh * kGdpChunkV + j0;
    const float* bbase = beta + row * kGdpChunkR * h + hh;
    float* obase = o + row * h * kGdpChunkV + hh * kGdpChunkV + j0;
    const int64_t ktok = rows * kGdpChunkR * h * kGdpChunkD, kup = h * kGdpChunkD, qt = rows * h * kGdpChunkD;
    const int64_t vt = rows * kGdpChunkR * h * kGdpChunkV, vu = h * kGdpChunkV;
    const int64_t bt = rows * kGdpChunkR * h, bpu = h, ost = rows * h * kGdpChunkV;
    constexpr int64_t at = kGdpChunkM;

    f8v wF[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
#pragma unroll
            for (int e = 0; e < 8; ++e) wF[mi][nj][e] = 0.0f;
    gdp_chunk_state_in<_Float16>(S1, W16, strow, hv, tid, 128);
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                wF[mi][nj][e] = S1[(w * 32 + 16 * mi + gdp_set_wmma_row(e, hi)) * 32 + 16 * nj + l16];

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t tb = ch * kGdpChunkCH;
        const int64_t n = T - t0 - tb < kGdpChunkCH ? T - t0 - tb : kGdpChunkCH;
        if (n <= 0) break;
        const int64_t M = kGdpChunkR * n;
        const float* cg = gcum + ((int64_t) ch * rh_total + rh) * kGdpChunkCH;
        const float* bbase_c = bbase + tb * bt;
        const float* vbase_c = vbase + tb * vt;
        gdp_chunk_stage_kq<_Float16>(Ks, Qs, kbase, qbase, tb, ktok, kup, qt, M, n, kGdpChunkR, tid, 128);
        gdp_chunk_stage_ex(ex, cg, n, tid);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) gdp_scatter16(S1, 32, w * 32 + 16 * mi, 16 * nj, l16, hi, wF[mi][nj]);
        __syncthreads();
        for (int64_t i = tid; i < 128 * 32; i += 128) W16[i] = gdp_h(S1[i]);
        __syncthreads();
        // Gram K K^T -> Ug, fold into As (warps 0-2)
        {
            f8v gF[3];
#pragma unroll
            for (int nj = 0; nj < 3; ++nj)
#pragma unroll
                for (int e = 0; e < 8; ++e) gF[nj][e] = 0.0f;
            if (w < 3) {
                for (int kk = 0; kk < kGdpChunkD / 16; ++kk)
#pragma unroll
                    for (int nj = 0; nj < 3; ++nj)
                        gF[nj] = gdp_mma16<true, true>(gF[nj], Ks, w * 16, kGdpChunkD, Ks, 16 * nj,
                                                       kGdpChunkD, kk, l16);
#pragma unroll
                for (int nj = 0; nj < 3; ++nj) gdp_scatter16(Ug, at, w * 16, 16 * nj, l16, hi, gF[nj]);
            }
            __syncthreads();
            gdp_chunk_fold_kk<_Float16>(As, Ug, cg, bbase_c, bt, bpu, at, M, kGdpChunkR, tid, 128);
            __syncthreads();
        }
        // Gram Q K^T -> Ug, fold into Ps (warp 0)
        {
            f8v gF[3];
#pragma unroll
            for (int nj = 0; nj < 3; ++nj)
#pragma unroll
                for (int e = 0; e < 8; ++e) gF[nj][e] = 0.0f;
            if (w == 0) {
                for (int kk = 0; kk < kGdpChunkD / 16; ++kk)
#pragma unroll
                    for (int nj = 0; nj < 3; ++nj)
                        gF[nj] = gdp_mma16<true, true>(gF[nj], Qs, 0, kGdpChunkD, Ks, 16 * nj, kGdpChunkD, kk,
                                                       l16);
#pragma unroll
                for (int nj = 0; nj < 3; ++nj) gdp_scatter16(Ug, at, 0, 16 * nj, l16, hi, gF[nj]);
            }
            __syncthreads();
            gdp_chunk_fold_qk<_Float16>(Ps, Ug, cg, at, n, kGdpChunkR, tid, 128);
            __syncthreads();
        }
        // U = [Ks; Qs] W16 -> Ug (warp w the 16 rows w*16..)
        {
            f8v uF[2];
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                for (int e = 0; e < 8; ++e) uF[nj][e] = 0.0f;
            for (int kk = 0; kk < kGdpChunkD / 16; ++kk)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    uF[nj] = gdp_mma16<true, false>(uF[nj], Ks, w * 16, kGdpChunkD, W16, 16 * nj, 32, kk, l16);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) gdp_scatter16(Ug, 32, w * 16, 16 * nj, l16, hi, uF[nj]);
            __syncthreads();
        }
        // the solve (warp 0), then dlt16
        if (w == 0)
            gdp_chunk_w_solve<_Float16>(dlt, As, Ug, ex, bbase_c, vbase_c, bt, bpu, vt, vu, at, M,
                                        kGdpChunkR, lane);
        __syncthreads();
        gdp_chunk_w_dlt16_build<_Float16>(dlt16, dlt, M, tid, 128);
        __syncthreads();
        // o_intra = Ps dlt16, staged into As's bytes (warp 0)
        {
            f8v oF[2];
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                for (int e = 0; e < 8; ++e) oF[nj][e] = 0.0f;
            if (w == 0) {
                for (int kk = 0; kk < kGdpChunkM / 16; ++kk)
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj)
                        oF[nj] = gdp_mma16<true, false>(oF[nj], Ps, 0, at, dlt16, 16 * nj, 32, kk, l16);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    gdp_scatter16(reinterpret_cast<float*>(As), 32, 0, 16 * nj, l16, hi, oF[nj]);
            }
            __syncthreads();
        }
        gdp_chunk_w_owrite(obase, reinterpret_cast<float*>(As), Ug, ex, ost, tb, n, qdiv, tid, 128);
        __syncthreads();
        // dlt16 = f16(dlt * e^{sigma - c_t}), then the state GEMM: wF += Ks^T dlt16
        gdp_chunk_w_dlt16_decay<_Float16>(dlt16, dlt, ex, M, kGdpChunkR, tid, 128);
        __syncthreads();
        {
            const float sg_exp = ex[(n - 1) * 2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                    for (int e = 0; e < 8; ++e) wF[mi][nj][e] *= sg_exp;
            for (int kk = 0; kk < kGdpChunkM / 16; ++kk)
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj)
                        wF[mi][nj] = gdp_mma16<false, false>(wF[mi][nj], Ks, w * 32 + 16 * mi, kGdpChunkD,
                                                             dlt16, 16 * nj, 32, kk, l16);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) gdp_scatter16(S1, 32, w * 32 + 16 * mi, 16 * nj, l16, hi, wF[mi][nj]);
    __syncthreads();
    gdp_chunk_state_out(S1, strow, hv, tid, 128);
}
#endif  // MAYA_USE_HIP && MAYA_HAS_WMMA

// ---------------------------------------------------------------- the host side
// The grow-only workspace, one per (thread, device): a layer split runs the chunked prefill on more
// than one card, and each card's pointers are only valid on that card.  The cumsum is every tier's;
// the A / P tiles the Fma tier's; the hi/lo T / P tiles, gamma and scales the sm_75 tier's.
struct Ws {
    float* gcum = nullptr;   // [slots][CH]
    float* ap = nullptr;     // [slots][ap_elems(r=3)]   (Fma)
    gdp_half* tm = nullptr;  // [slots][sm75_tiles]      (Sm75; the tier is CUDA's, the type the split's)
    float* gms = nullptr;    // [slots][CH + 2]          (Sm75)
    size_t cap = 0;          // slots

    void free_all() {
        if (gcum) cudaFree(gcum);
        if (ap) cudaFree(ap);
        if (tm) cudaFree(reinterpret_cast<float*>(tm));
        if (gms) cudaFree(gms);
        gcum = ap = gms = nullptr;
        tm = nullptr;
        cudaGetLastError();   // a free of another device's pointer must not surface in the mallocs below
    }

    bool ensure(size_t slots, GdpChunkTier tier) {
        const bool need_ap = tier == GdpChunkTier::Fma;
        const bool need_sm75 = tier == GdpChunkTier::Sm75;
        if (slots <= cap && (!need_ap || ap) && (!need_sm75 || (tm && gms))) return true;
        ++nemochonk::kernels::scratch_moves();
        free_all();
        cap = 0;
        bool ok = cudaMalloc(reinterpret_cast<void**>(&gcum), slots * kGdpChunkCH * sizeof(float)) ==
                  cudaSuccess;
        if (ok && need_ap)
            ok = cudaMalloc(reinterpret_cast<void**>(&ap),
                            slots * (size_t) gdp_chunk_ap_elems(kGdpChunkR) * sizeof(float)) == cudaSuccess;
        if (ok && need_sm75)
            ok = cudaMalloc(reinterpret_cast<void**>(&tm),
                            slots * (size_t) gdp_chunk_sm75_tiles() * sizeof(gdp_half)) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void**>(&gms), slots * (kGdpChunkCH + 2) * sizeof(float)) ==
                     cudaSuccess;
        if (!ok) {
            int dev = 0;
            cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdp_chunk: workspace alloc failed (%zu slots, device %d, %.1f of %.1f MiB "
                                 "free): %s\n",
                         slots, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(cudaGetLastError()));
            free_all();
            return false;
        }
        cap = slots;
        return true;
    }

    ~Ws() {
        if (gcum) cudaFree(gcum);
        if (ap) cudaFree(ap);
        if (tm) cudaFree(reinterpret_cast<float*>(tm));
        if (gms) cudaFree(gms);
    }
};

Ws& ws() {
    static thread_local Ws w[8];   // [device]: the cards a layer split can run on in one process
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

#if !defined(__HIPCC__)
// The WMMA tier's tile is past the 48 KB default: the opt-in is a property of the DEVICE's context, so
// per device, once (a process-global std::call_once left a second card at the default - QFN's lesson).
// A refused opt-in leaves the Wmma tier a no-op (the dispatch gate already refuses it; this is the
// second lock).
bool wmma_optin(int dev) {
    static std::mutex mu;
    static bool done[64] = {}, ok[64] = {};
    {
        std::lock_guard<std::mutex> lk(mu);
        if (dev >= 0 && dev < 64 && !done[dev]) {
            const cudaError_t e = cudaFuncSetAttribute(gdp_chunk_wmma_kernel,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       (int) kGdpChunkWmmaSmem);
            cudaGetLastError();
            ok[dev] = e == cudaSuccess;
            done[dev] = true;
        }
    }
    return dev >= 0 && dev < 64 && ok[dev];
}
#endif

}  // namespace

GdpChunkTier gdp_chunk_path() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    static std::mutex mu;
    static GdpChunkTier cached[64] = {};
    static bool known[64] = {};
    {   // the cache's flags are written once per device; the mutex makes two threads' first calls safe
        std::lock_guard<std::mutex> lk(mu);
        if (!known[dev]) {
            GdpChunkTier t = GdpChunkTier::Fma;
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
#if defined(NEMOCHONK_BACKEND_HIP)
                t = gdp_chunk_path_of_hip(p.gcnArchName, MAYA_HAS_WMMA);
#else
                int optin = 0;
                if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)
                    != cudaSuccess) {
                    cudaGetLastError();
                    optin = 0;
                }
                t = gdp_chunk_path_of_cuda(p.major * 10 + p.minor, optin);
#endif
            } else {
                cudaGetLastError();
            }
            cached[dev] = t;
            known[dev] = true;
        }
    }
    return cached[dev];
}

bool gdp_chunk_prefill(float* state, const float* q, const float* k, const float* vbuf,
                       const float* decay, const float* beta, float* o, const GdpShapes& s, int64_t rows,
                       int64_t T, GdpChunkTier tier, void* stream) {
    if (rows <= 0 || T <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    if (gdp_chunk_tile_max(tier) == 0) return false;   // the build lacks the tier: a no-op, the state untouched
    const int64_t d = s.d, h = s.h, v = s.v, r = s.r;
    if (tier == GdpChunkTier::Fma) {
        if (d > kGdpChunkD || r > kGdpChunkR) return false;   // the Fma tier's tiles are made of the bound
    } else if (d != kGdpChunkD || v != kGdpChunkV || r != kGdpChunkR) {
        return false;   // the TC tiers are made of the family's pinned shape
    }
    const int64_t rh_total = rows * h;
    const float qdiv = (float) std::sqrt((double) d);
    const GdpChunkShape shape = gdp_chunk_shape();   // N0.11: the load-time launch choice
    cudaStream_t cs = (cudaStream_t) stream;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
#if !defined(__HIPCC__)
    if (tier == GdpChunkTier::Wmma && !wmma_optin(dev)) return false;   // the card refuses the opt-in: no-op
#endif
    Ws& w = ws();
    const size_t chunks_total = (size_t) ((T + kGdpChunkCH - 1) / kGdpChunkCH);
    const size_t seg_chunks = chunks_total < (size_t) shape.seg ? chunks_total : (size_t) shape.seg;
    if (!w.ensure(seg_chunks * (size_t) rh_total, tier)) return false;
    for (int64_t t0 = 0; t0 < T; t0 += (int64_t) shape.seg * kGdpChunkCH) {
        const int64_t left = (T - t0 + kGdpChunkCH - 1) / kGdpChunkCH;
        const int nch = (int) (left < (int64_t) shape.seg ? left : (int64_t) shape.seg);
        const float* qseg = q + t0 * rows * h * d;
        const float* kseg = k + t0 * rows * r * h * d;
        const float* vseg = vbuf + t0 * rows * r * h * v;
        const float* dseg = decay + t0 * rows * h;
        const float* bseg = beta + t0 * rows * r * h;
        float* oseg = o + t0 * rows * h * v;
        gdp_chunk_cumsum_kernel<<<dim3((unsigned) nch, (unsigned) rh_total), 32, 0, cs>>>(
            w.gcum, dseg, rows, h, rh_total, nch, T, t0);
        check("gdp_chunk cumsum");
        sync("gdp_chunk cumsum", stream);
        switch (tier) {
        case GdpChunkTier::Fma: {
            const int kkt_smem = (int) (gdp_chunk_kkt_smem(d) + gdp_chunk_ap_elems(r) * 4 + kGdpChunkCH * 4);
            gdp_chunk_kkt_kernel<<<dim3((unsigned) nch, (unsigned) rh_total), (unsigned) shape.kkt_block,
                                   kkt_smem, cs>>>(
                w.ap, w.gcum, kseg, qseg, bseg, rows, h, d, r, rh_total, nch, T, t0);
            check("gdp_chunk kkt");
            sync("gdp_chunk kkt", stream);
            gdp_chunk_fma_scan_kernel<<<dim3((unsigned) rh_total,
                                             (unsigned) ((v + shape.scan_block - 1) / shape.scan_block)),
                                        (unsigned) shape.scan_block, 0, cs>>>(
                state, w.ap, w.gcum, kseg, qseg, vseg, bseg, oseg, rows, h, v, d, r, rh_total, nch, T, t0,
                qdiv);
            check("gdp_chunk fma scan");
            sync("gdp_chunk fma scan", stream);
            break;
        }
#if !defined(__HIPCC__)
        case GdpChunkTier::Wmma:
            gdp_chunk_wmma_kernel<<<dim3((unsigned) rh_total, (unsigned) (v / 32)), 128,
                                    (int) kGdpChunkWmmaSmem, cs>>>(state, qseg, kseg, vseg, bseg, w.gcum,
                                                                   oseg, rows, h, rh_total, nch, T, t0,
                                                                   qdiv);
            check("gdp_chunk wmma");
            sync("gdp_chunk wmma", stream);
            break;
        case GdpChunkTier::Sm75:
            gdp_chunk_sm75_prep_kernel<<<dim3((unsigned) nch, (unsigned) rh_total), 128, kSm75PrepSmem,
                                         cs>>>(w.tm, w.gms, kseg, qseg, bseg, w.gcum, rows, h, rh_total,
                                               nch, T, t0);
            check("gdp_chunk sm75 prep");
            sync("gdp_chunk sm75 prep", stream);
            gdp_chunk_sm75_scan_kernel<<<dim3((unsigned) rh_total, 1u), 128, kSm75ScanSmem, cs>>>(
                state, qseg, kseg, vseg, bseg, w.tm, w.gms, oseg, rows, h, rh_total, nch, T, t0, qdiv);
            check("gdp_chunk sm75 scan");
            sync("gdp_chunk sm75 scan", stream);
            break;
#endif
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
        case GdpChunkTier::HipWmma:
            gdp_chunk_hip_kernel<<<dim3((unsigned) rh_total, (unsigned) (v / 32)), 128,
                                   (int) kGdpChunkWmmaSmem, cs>>>(state, qseg, kseg, vseg, bseg, w.gcum,
                                                                  oseg, rows, h, rh_total, nch, T, t0,
                                                                  qdiv);
            check("gdp_chunk hip");
            sync("gdp_chunk hip", stream);
            break;
#endif
        default:
            break;
        }
    }
    return true;
}

namespace {
size_t ws_slots(int64_t T, int64_t rows_h) {
    if (T <= 0 || rows_h <= 0) return 0;
    const size_t chunks = (size_t) ((T + kGdpChunkCH - 1) / kGdpChunkCH), seg = (size_t) gdp_chunk_shape().seg;
    return (chunks < seg ? chunks : seg) * (size_t) rows_h;
}
}  // namespace

size_t gdp_chunk_ws_bytes(int64_t T, int64_t rows_h, GdpChunkTier tier) {
    const size_t n = ws_slots(T, rows_h);
    size_t b = n * kGdpChunkCH * sizeof(float);
    if (tier == GdpChunkTier::Fma) b += n * (size_t) gdp_chunk_ap_elems(kGdpChunkR) * sizeof(float);
    if (tier == GdpChunkTier::Sm75)
        b += n * (size_t) gdp_chunk_sm75_tiles() * sizeof(gdp_half) + n * (kGdpChunkCH + 2) * sizeof(float);
    return b;
}
bool gdp_chunk_ws_reserve(int64_t T, int64_t rows_h, GdpChunkTier tier) {
    const size_t n = ws_slots(T, rows_h);
    return n == 0 || gdp_chunk_tile_max(tier) == 0 || ws().ensure(n, tier);
}

}  // namespace nemochonk::kernels