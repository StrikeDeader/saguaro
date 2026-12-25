// include/saguaro/kernels/glimmer_prefill_body.cuh - the attention-PREFILL kernel bodies in ONE structure,
// templated on the record loader, included by the shared kernels (src/kernels/cuda/glimmer_prefill.cu:
// the F32 / FP16 / INT8-g32 loaders) and by the family's (models/glimmer/kernels: Meta's INT4-g32
// loader).  GL0.3b; the mask (causal + sliding-window) and the numerics are glimmer_prefill.hpp's, and
// the two paths below produce the same output as the CPU twin (src/kernels/cpu/glimmer_prefill.cpp).
//
// ONE WARP PER (unit, query row) on the warp path, ONE WARP PER (unit, query position) on the TC path -
// the correctness-first launch shapes (the nemochonk gdp.cu / gl0-3a decode note): the GQA group is the
// TC path's M = 16 tile, the key range streams 16 keys at a time, and the block-shape / shared-staging /
// multi-warp tuning is GL0.9's gfx1201 + Pascal pass, not this job's.
//
// Two paths:
//   * the warp path (every arch): the score is the f32 warp-summed dot of the q row and the record, the
//     online softmax runs in the warp's registers (m, l, and o over the lane's head_dim/32 columns - the
//     gl0-3a decode warp path's shape), the valid range [k_lo, p] streamed one record at a time;
//   * the TC path (CUDA sm_70+ via nvcuda::wmma, HIP gfx11/gfx12 via rdna_wmma.hpp's builtins): Q and the
//     records stage to FP16 shared tiles, the score tile and the P x V product run as 16x16x16 wmma with
//     F32 sums, and the range runs in TWO passes - the first for each row's score maximum, the second for
//     P = exp(s - m) and the O accumulator with no rescale (the re-read of K is this job's price for the
//     same two-pass the decode's TC path uses).  The host routes to it only where the FP16 matrix cores
//     exist, the format stages and the GQA group fits the 16-row tile (glm_prefill_tc_ok); F32 always runs
//     the warp path.
//
// The window mask is the key range, not a per-element mask: a query at position p sees keys
// [k_lo, p] with k_lo = window > 0 ? max(0, p - window + 1) : 0, so every key in the streamed range is
// valid and only the last 16-key tile's tail (past p) is masked at the read (stage_tile's n_val).  That
// is ref.py's is_masked_swa (p - k < window) and the causal k <= p in one range.
#pragma once

#include "saguaro/kernels/msvc_builtins.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_splitk.hpp"
#include "saguaro/kernels/glimmer_decode_body.cuh"   // GLM_TC_BODY, kTileStride, stage_tile, the loader concept

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace maya::kernels {

// ---- the warp path: one (unit, query row) per warp, the valid range streamed in registers ----
// grid.x = units * chunk * gqa; each block one warp: unit = bx / (chunk * gqa), then t, r.
template <class Loader>
__global__ void glm_prefill_warp_kernel(const GlmKvView* views, const float* q, float* out,
                                        int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa, int64_t chunk,
                                        int64_t base, int64_t window, float scale, GlmKvFmt fmt) {
    const int64_t bx = blockIdx.x;
    const int64_t unit = bx / (chunk * gqa);
    const int64_t rem = bx % (chunk * gqa);
    const int64_t t = rem / gqa, r = rem % gqa;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const GlmKvView& view = views[unit];
    const int64_t p = base + t;
    const int64_t k_lo = glm_prefill_klo(p, window);
    const int64_t lane = threadIdx.x;
    const int64_t h = kv * gqa + r;
    const float* qrow = q + ((row * chunk + t) * n_heads + h) * hd;
    float* orow = out + ((row * chunk + t) * n_heads + h) * hd;
    constexpr int kMaxCols = 8;   // hd <= 256 -> <= 8 columns a lane
    float qreg[kMaxCols], oreg[kMaxCols];
    for (int64_t j = 0; j < kMaxCols; ++j) {
        const int64_t d = lane + 32 * j;
        qreg[j] = d < hd ? qrow[d] : 0.0f;
        oreg[j] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int64_t k = k_lo; k <= p; ++k) {
        const void* krec = glm_view_kptr(view, k);
        float dot = 0.0f;
        for (int64_t j = 0; j < kMaxCols; ++j) {
            const int64_t d = lane + 32 * j;
            if (d < hd) dot += qreg[j] * Loader::load(krec, fmt, hd, d);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float rescale = expf(m - m_new);
        const float pw = expf(s - m_new);
        m = m_new;
        l = l * rescale + pw;
        const void* vrec = glm_view_vptr(view, k);
        for (int64_t j = 0; j < kMaxCols; ++j) {
            const int64_t d = lane + 32 * j;
            if (d < hd) oreg[j] = oreg[j] * rescale + pw * Loader::load(vrec, fmt, hd, d);
        }
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int64_t j = 0; j < kMaxCols; ++j) {
        const int64_t d = lane + 32 * j;
        if (d < hd) orow[d] = oreg[j] * inv;
    }
}

// ---- the TC path: one (unit, query position) per warp, the GQA group as the M = 16 tile, two passes ----
// grid = dim3(units, chunk), block = 32.  Writes out directly (no partials: one range per query).
template <class Loader>
__global__ void glm_prefill_tc_kernel(const GlmKvView* views, const float* q, float* out,
                                      int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa, int64_t chunk,
                                      int64_t base, int64_t window, float scale, GlmKvFmt fmt) {
#if GLM_TC_BODY
#if defined(MAYA_USE_HIP)
    const int64_t lane = threadIdx.x & 31, m16 = lane & 15, hi = lane >> 4;
#else
    using namespace nvcuda;
    const int64_t lane = threadIdx.x;
#endif
    const int64_t unit = blockIdx.x, t = blockIdx.y;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const GlmKvView& view = views[unit];
    const int64_t p = base + t;
    const int64_t k_lo = glm_prefill_klo(p, window);
    __shared__ uint16_t sQ[16 * glm_decode_detail::kTileStride];
    __shared__ uint16_t sKV[16 * glm_decode_detail::kTileStride];   // the K tile, then the V tile
    __shared__ float sS[16 * 16];                                   // the score tile (raw dots)
    __shared__ uint16_t sP[16 * 16];                                // P = exp(s - m), FP16
    __shared__ float sO[16 * glm_decode_detail::kTileStride];       // the O accumulator's staging

    // Q: the unit's gqa rows at query position t to FP16 (the TC path's Q rounding - hy4's contract), the
    // padding rows zero.  q is [rows][chunk][n_heads][head_dim].
    for (int64_t r = 0; r < 16; ++r) {
        const float* qr = (r < gqa) ? q + ((row * chunk + t) * n_heads + kv * gqa + r) * hd : nullptr;
        for (int64_t d = lane; d < hd; d += 32)
            sQ[r * glm_decode_detail::kTileStride + d] = f16_from_f32(qr ? qr[d] : 0.0f);
    }
    __syncwarp();

    float m_r = -INFINITY, l_r = 0.0f;
#if defined(MAYA_USE_HIP)
    wmma_f8 acc[16];
#pragma unroll
    for (int tt = 0; tt < 16; ++tt) acc[tt] = wmma_f8{};
#else
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[16];
#pragma unroll
    for (int tt = 0; tt < 16; ++tt) wmma::fill_fragment(acc[tt], 0.0f);
#endif
    const int64_t ntile = hd / 16;   // head_dim is a multiple of 32 (the entry points' check)

    // pass 1: each row's score maximum over the valid range [k_lo, p]
    for (int64_t p0 = k_lo; p0 <= p; p0 += 16) {
        const int64_t n_val = p - p0 + 1 < 16 ? p - p0 + 1 : 16;
        glm_decode_detail::stage_tile<Loader, (int) glm_decode_detail::kTileStride>(view, p0, n_val, hd, lane, fmt, sKV, true);
        __syncwarp();
#if defined(MAYA_USE_HIP)
        wmma_f8 s = wmma_f8{};
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sQ[m16 * glm_decode_detail::kTileStride + kk * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[m16 * glm_decode_detail::kTileStride + kk * 16 + e]);
            }
            s = wmma_f16(a, b, s);
        }
        for (int i = 0; i < 8; ++i) sS[wmma_row(i, hi) * 16 + m16] = s[i];
#else
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, (const __half*) sQ + kk * 16, (unsigned) glm_decode_detail::kTileStride);
            wmma::load_matrix_sync(b, (const __half*) sKV + kk * 16, (unsigned) glm_decode_detail::kTileStride);
            wmma::mma_sync(s, a, b, s);
        }
        wmma::store_matrix_sync(sS, s, 16, wmma::mem_row_major);
#endif
        __syncwarp();
        if (lane < 16) {
            for (int64_t j = 0; j < 16; ++j)
                if (j < n_val) m_r = fmaxf(m_r, sS[lane * 16 + j] * scale);
        }
        __syncwarp();
    }
    __syncwarp();

    // pass 2: P against the final maximum, the O accumulator with no rescale, l as P's row sums
    for (int64_t p0 = k_lo; p0 <= p; p0 += 16) {
        const int64_t n_val = p - p0 + 1 < 16 ? p - p0 + 1 : 16;
        glm_decode_detail::stage_tile<Loader, (int) glm_decode_detail::kTileStride>(view, p0, n_val, hd, lane, fmt, sKV, true);
        __syncwarp();
#if defined(MAYA_USE_HIP)
        wmma_f8 s = wmma_f8{};
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sQ[m16 * glm_decode_detail::kTileStride + kk * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[m16 * glm_decode_detail::kTileStride + kk * 16 + e]);
            }
            s = wmma_f16(a, b, s);
        }
        for (int i = 0; i < 8; ++i) sS[wmma_row(i, hi) * 16 + m16] = s[i];
#else
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, (const __half*) sQ + kk * 16, (unsigned) glm_decode_detail::kTileStride);
            wmma::load_matrix_sync(b, (const __half*) sKV + kk * 16, (unsigned) glm_decode_detail::kTileStride);
            wmma::mma_sync(s, a, b, s);
        }
        wmma::store_matrix_sync(sS, s, 16, wmma::mem_row_major);
#endif
        __syncwarp();
        if (lane < 16) {   // the row's P and its sum
            for (int64_t j = 0; j < 16; ++j) {
                const float pw = (j < n_val) ? expf(sS[lane * 16 + j] * scale - m_r) : 0.0f;
                sP[lane * 16 + j] = f16_from_f32(pw);
                l_r += pw;
            }
        }
        __syncwarp();
        glm_decode_detail::stage_tile<Loader, (int) glm_decode_detail::kTileStride>(view, p0, n_val, hd, lane, fmt, sKV, false);   // the V tile
        __syncwarp();
#if defined(MAYA_USE_HIP)
        for (int64_t tt = 0; tt < ntile; ++tt) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sP[m16 * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[e * glm_decode_detail::kTileStride + tt * 16 + m16]);
            }
            acc[tt] = wmma_f16(a, b, acc[tt]);
        }
#else
        for (int64_t tt = 0; tt < ntile; ++tt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, (const __half*) sP, 16);
            wmma::load_matrix_sync(b, (const __half*) sKV + tt * 16, (unsigned) glm_decode_detail::kTileStride);
            wmma::mma_sync(acc[tt], a, b, acc[tt]);
        }
#endif
        __syncwarp();
    }

    // the output: O / l per row, written directly (one range per query - no partials, no merge)
#if defined(MAYA_USE_HIP)
    for (int64_t tt = 0; tt < ntile; ++tt)
        for (int i = 0; i < 8; ++i)
            sO[wmma_row(i, hi) * glm_decode_detail::kTileStride + tt * 16 + m16] = acc[tt][i];
#else
    for (int64_t tt = 0; tt < ntile; ++tt)
        wmma::store_matrix_sync(sO + tt * 16, acc[tt], (unsigned) glm_decode_detail::kTileStride, wmma::mem_row_major);
#endif
    __syncwarp();
    if (lane < 16 && lane < gqa) {
        float* orow = out + ((row * chunk + t) * n_heads + kv * gqa + lane) * hd;
        const float inv = l_r > 0.0f ? 1.0f / l_r : 0.0f;
        for (int64_t d = 0; d < hd; ++d) orow[d] = sO[lane * glm_decode_detail::kTileStride + d] * inv;
    }
#else
    (void) views; (void) q; (void) out; (void) n_heads; (void) n_kv; (void) hd; (void) gqa;
    (void) chunk; (void) base; (void) window; (void) scale; (void) fmt;
    __trap();   // (no FP16 matrix cores on this pass: never launched - glm_prefill_tc_ok() refuses)
#endif
}

}  // namespace maya::kernels