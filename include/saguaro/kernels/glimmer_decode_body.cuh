// include/saguaro/kernels/glimmer_decode_body.cuh - the split-K decode's kernel bodies in ONE structure,
// templated on the record loader, included by the shared kernels (src/kernels/cuda/glimmer_attn.cu: the
// F32 / FP16 / INT8-g32 loaders) and by the family's (models/glimmer/kernels/glm_attn.cu: Meta's
// INT4-g32 loader).  GL0.3a; the policy (the tiling, the partials' layout, the merge's order) is
// glimmer_splitk.hpp's, and this file's two passes are its online-softmax statistics computed per split.
//
// ONE WARP PER (unit, split) - the correctness-first launch shape (the nemochonk gdp.cu note): the GQA
// group is the M = 16 tile (the real model's 16 Q heads per K/V head; a smaller group zero-pads and its
// extra rows are never written out), the key range streams 16 keys at a time, and the block-shape /
// shared-staging / multi-warp tuning is GL0.9's gfx1201 + Pascal pass, not this job's.
//
// Two paths, both producing the same partials:
//   * the warp path (every arch): the score is the f32 warp-summed dot of the q row and the record, the
//     online softmax runs in the warp's registers (m, l, and o over the lane's head_dim/32 columns - the
//     native_flash_attn.cu / attn_p40.cuh shape), one record load per position;
//   * the TC path (CUDA sm_70+ via nvcuda::wmma, HIP gfx11/gfx12 via rdna_wmma.hpp's builtins - the
//     hy4_kernels.cu operand conventions): Q and the records stage to FP16 shared tiles, the score tile
//     and the P x V product run as 16x16x16 wmma with F32 sums, and the range runs in TWO passes - the
//     first for each row's score maximum, the second for P = exp(s - m) and the O accumulator with no
//     rescale (the re-read of K is this job's price for a provably-mergeable partial; GL0.9 may fold it
//     into an online rescale).  The host routes to it only where the FP16 matrix cores exist and the
//     format stages (glm_decode_tc_ok); F32 always runs the warp path.
//
// The merge kernel is not templated: it is glimmer_splitk.hpp's glm_splitk_merge_row, one q row per
// thread, splits in order - the one definition the policy header carries.
#pragma once

#include "saguaro/kernels/msvc_builtins.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_splitk.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#if defined(MAYA_USE_HIP)
#include "saguaro/kernels/rdna_wmma.hpp"   // MAYA_RDNA_WMMA + wmma_f16 / wmma_h16 / wmma_f8 / wmma_row (gfx11/12 passes)
#else
#include <cuda_fp16.h>
#include <mma.h>                        // nvcuda::wmma (the sm_70+ passes; the sm_60 pass has no nvcuda)
#endif

#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#define GLM_TC_BODY 1
#elif defined(MAYA_RDNA_WMMA)
#define GLM_TC_BODY 1
#else
#define GLM_TC_BODY 0
#endif

namespace maya::kernels {
namespace glm_decode_detail {

/// The shared tiles' row stride: every tile is padded to 256 columns whatever head_dim is (the static
/// shared's fixed size keeps the kernel's launch shape one definition; 16 x 256 x 2 B x 2 + 16 x 256 x 4 B
/// + the score / P tiles is ~34 KB - inside sm_75's 48 KB static limit and RDNA's 64 KB workgroup).
inline constexpr int64_t kTileStride = 256;

/// The record loader concept: `Loader::load(rec, fmt, head_dim, d)` is the record's f32 value at
/// dimension d.  The shared kernels' loader switches over glimmer_attn.hpp's formats; the family's
/// decodes Meta's INT4-g32 (glm_kv_fmt.hpp).
struct StdLoader {
    MAYA_HD static float load(const void* rec, GlmKvFmt fmt, int64_t head_dim, int64_t d) {
        return glm_kv_load(rec, fmt, head_dim, d);
    }
};

__device__ __forceinline__ uint16_t tile_f16(float f) {
#if defined(MAYA_USE_HIP)
    return f16_from_f32(f);
#else
    return __half_as_ushort(__float2half(f));
#endif
}

template <class Loader, int Stride>
__device__ __forceinline__ void stage_tile(const GlmKvView& view, int64_t p0, int64_t n_val, int64_t hd,
                                           int64_t lane, GlmKvFmt fmt, uint16_t* tile, bool is_k) {
    // one 16-key tile: key j's record through the loader to FP16 bits, keys past the range's end zero
    // (their scores are masked at the read, so the zeros never reach a statistic)
    for (int64_t j = 0; j < 16; ++j) {
        const int64_t p = p0 + j;
        const void* rec = (j < n_val) ? (is_k ? glm_view_kptr(view, p) : glm_view_vptr(view, p)) : nullptr;
        for (int64_t d = lane; d < hd; d += 32)
            tile[j * Stride + d] = tile_f16(rec ? Loader::load(rec, fmt, hd, d) : 0.0f);
    }
}

}  // namespace glm_decode_detail

// ---- the warp path: one (unit, q row, split) per warp, the range streamed in registers ----
template <class Loader>
__global__ void glm_decode_warp_kernel(const GlmKvView* views, const float* q, float* partials,
                                       int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa,
                                       int64_t splits, float scale, GlmKvFmt fmt) {
    const int64_t bx = blockIdx.x;
    const int64_t unit = bx / gqa, r = bx % gqa;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const int64_t split = blockIdx.y;
    const GlmKvView& view = views[unit];
    int64_t c0 = 0, c1 = 0;
    glm_splitk_chunk_range(view.len, splits, split, &c0, &c1);
    const int64_t lane = threadIdx.x;
    const int64_t stride = glm_splitk_partial_stride(gqa, hd);
    float* part = partials + (unit * splits + split) * stride + r * (2 + hd);
    if (c1 <= c0) {   // an empty range's partial: inert in the merge
        if (lane == 0) { part[0] = -INFINITY; part[1] = 0.0f; }
        for (int64_t d = lane; d < hd; d += 32) part[2 + d] = 0.0f;
        return;
    }
    const float* qrow = q + (row * n_heads + kv * gqa + r) * hd;
    constexpr int kMaxCols = 8;   // hd <= 256 -> <= 8 columns a lane
    float qreg[kMaxCols], oreg[kMaxCols];
    for (int64_t j = 0; j < kMaxCols; ++j) {
        const int64_t d = lane + 32 * j;
        qreg[j] = d < hd ? qrow[d] : 0.0f;
        oreg[j] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int64_t p = c0; p < c1; ++p) {
        const void* krec = glm_view_kptr(view, p);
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
        const void* vrec = glm_view_vptr(view, p);
        for (int64_t j = 0; j < kMaxCols; ++j) {
            const int64_t d = lane + 32 * j;
            if (d < hd) oreg[j] = oreg[j] * rescale + pw * Loader::load(vrec, fmt, hd, d);
        }
    }
    if (lane == 0) { part[0] = m; part[1] = l; }
    for (int64_t j = 0; j < kMaxCols; ++j) {
        const int64_t d = lane + 32 * j;
        if (d < hd) part[2 + d] = oreg[j];
    }
}

// ---- the TC path: one (unit, split) per warp, the GQA group as the M = 16 tile, two passes ----
template <class Loader, int Stride>
__global__ void glm_decode_tc_kernel(const GlmKvView* views, const float* q, float* partials,
                                     int64_t n_heads, int64_t n_kv, int64_t hd, int64_t gqa, int64_t splits,
                                     float scale, GlmKvFmt fmt) {
#if GLM_TC_BODY
#if defined(MAYA_USE_HIP)
    // (rdna_wmma.hpp's names are already in this namespace; the builtins take the wave32 lane mapping)
    const int64_t lane = threadIdx.x & 31, m16 = lane & 15, hi = lane >> 4;
#else
    using namespace nvcuda;
    const int64_t lane = threadIdx.x;
#endif
    const int64_t unit = blockIdx.x, split = blockIdx.y;
    const int64_t row = unit / n_kv, kv = unit % n_kv;
    const GlmKvView view = views[unit];   // by value: the array may be staged in host memory
    int64_t c0 = 0, c1 = 0;
    glm_splitk_chunk_range(view.len, splits, split, &c0, &c1);
    const int64_t stride = glm_splitk_partial_stride(gqa, hd);
    float* part = partials + (unit * splits + split) * stride;
    __shared__ uint32_t sTiles[16 * Stride];   // Q and the K / V tile; O's staging once both are done
    uint16_t* const sQ = (uint16_t*) sTiles;
    uint16_t* const sKV = sQ + 16 * Stride;
    float* const sO = (float*) sTiles;
    // the raw dots, a tile after another: a range of up to kKeep keys keeps them all, so pass 2 reads no K
    constexpr int64_t kKeep = 64;
    __shared__ float sS[16 * kKeep];
    __shared__ uint16_t sP[16 * 16];                                // P = exp(s - m), FP16

    // Q: the unit's gqa rows to FP16 (the TC path's Q rounding - hy4's contract), the padding rows zero
    for (int64_t r = 0; r < 16; ++r) {
        const float* qr = (r < gqa) ? q + (row * n_heads + kv * gqa + r) * hd : nullptr;
        for (int64_t d = lane; d < hd; d += 32)
            sQ[r * Stride + d] = glm_decode_detail::tile_f16(qr ? qr[d] : 0.0f);
    }
    __syncwarp();

    if (c1 <= c0) {   // an empty range's partial: inert in the merge (the slot holds gqa rows, not 16)
        if (lane < 16 && lane < gqa) {
            float* pr = part + lane * (2 + hd);
            pr[0] = -INFINITY;
            pr[1] = 0.0f;
            for (int64_t d = 0; d < hd; ++d) pr[2 + d] = 0.0f;
        }
        return;
    }

    float m_r = -INFINITY, l_r = 0.0f;
#if defined(MAYA_USE_HIP)
    wmma_f8 acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = wmma_f8{};
#else
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) wmma::fill_fragment(acc[t], 0.0f);
#endif
    const int64_t ntile = hd / 16;   // head_dim is a multiple of 32 (the entry points' check)

    const bool keep = c1 - c0 <= kKeep;
    // pass 1: each row's score maximum over the range
    for (int64_t p0 = c0; p0 < c1; p0 += 16) {
        const int64_t n_val = c1 - p0 < 16 ? c1 - p0 : 16;
        float* const st = sS + (keep ? (p0 - c0) * 16 : 0);
        glm_decode_detail::stage_tile<Loader, Stride>(view, p0, n_val, hd, lane, fmt, sKV, true);
        __syncwarp();
#if defined(MAYA_USE_HIP)
        wmma_f8 s = wmma_f8{};
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sQ[m16 * Stride + kk * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[m16 * Stride + kk * 16 + e]);
            }
            s = wmma_f16(a, b, s);
        }
        for (int i = 0; i < 8; ++i) st[wmma_row(i, hi) * 16 + m16] = s[i];
#else
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, (const __half*) sQ + kk * 16, (unsigned) Stride);
            wmma::load_matrix_sync(b, (const __half*) sKV + kk * 16, (unsigned) Stride);
            wmma::mma_sync(s, a, b, s);
        }
        wmma::store_matrix_sync(st, s, 16, wmma::mem_row_major);
#endif
        __syncwarp();
        if (lane < 16) {
            for (int64_t j = 0; j < 16; ++j)
                if (j < n_val) m_r = fmaxf(m_r, st[lane * 16 + j] * scale);
        }
    }
    __syncwarp();

    // pass 2: P against the final maximum, the O accumulator with no rescale, l as P's row sums
    for (int64_t p0 = c0; p0 < c1; p0 += 16) {
        const int64_t n_val = c1 - p0 < 16 ? c1 - p0 : 16;
        float* const st = sS + (keep ? (p0 - c0) * 16 : 0);
        if (!keep) {
        glm_decode_detail::stage_tile<Loader, Stride>(view, p0, n_val, hd, lane, fmt, sKV, true);
        __syncwarp();
#if defined(MAYA_USE_HIP)
        wmma_f8 s = wmma_f8{};
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sQ[m16 * Stride + kk * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[m16 * Stride + kk * 16 + e]);
            }
            s = wmma_f16(a, b, s);
        }
        for (int i = 0; i < 8; ++i) st[wmma_row(i, hi) * 16 + m16] = s[i];
#else
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
        for (int64_t kk = 0; kk < ntile; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, (const __half*) sQ + kk * 16, (unsigned) Stride);
            wmma::load_matrix_sync(b, (const __half*) sKV + kk * 16, (unsigned) Stride);
            wmma::mma_sync(s, a, b, s);
        }
        wmma::store_matrix_sync(st, s, 16, wmma::mem_row_major);
#endif
        __syncwarp();
        }
        if (lane < 16) {   // the row's P and its sum
            for (int64_t j = 0; j < 16; ++j) {
                const float pw = (j < n_val) ? expf(st[lane * 16 + j] * scale - m_r) : 0.0f;
                sP[lane * 16 + j] = glm_decode_detail::tile_f16(pw);
                l_r += pw;
            }
        }
        __syncwarp();
        glm_decode_detail::stage_tile<Loader, Stride>(view, p0, n_val, hd, lane, fmt, sKV, false);   // the V tile
        __syncwarp();
#if defined(MAYA_USE_HIP)
        for (int64_t t = 0; t < ntile; ++t) {
            wmma_h16 a, b;
            for (int e = 0; e < 16; ++e) {
                a[e] = __builtin_bit_cast(_Float16, (unsigned short) sP[m16 * 16 + e]);
                b[e] = __builtin_bit_cast(_Float16, (unsigned short) sKV[e * Stride + t * 16 + m16]);
            }
            acc[t] = wmma_f16(a, b, acc[t]);
        }
#else
        for (int64_t t = 0; t < ntile; ++t) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, (const __half*) sP, 16);
            wmma::load_matrix_sync(b, (const __half*) sKV + t * 16, (unsigned) Stride);
            wmma::mma_sync(acc[t], a, b, acc[t]);
        }
#endif
        __syncwarp();
    }

    // the partials: the unnormalised O per row, m and l beside it (the merge's (m, l, o) triple - the warp
    // path's form; the merge divides by the combined l)
#if defined(MAYA_USE_HIP)
    for (int64_t t = 0; t < ntile; ++t)
        for (int i = 0; i < 8; ++i)
            sO[wmma_row(i, hi) * Stride + t * 16 + m16] = acc[t][i];
#else
    for (int64_t t = 0; t < ntile; ++t)
        wmma::store_matrix_sync(sO + t * 16, acc[t], (unsigned) Stride, wmma::mem_row_major);
#endif
    __syncwarp();
    if (lane < 16 && lane < gqa) {
        float* pr = part + lane * (2 + hd);
        pr[0] = m_r;
        pr[1] = l_r;
        for (int64_t d = 0; d < hd; ++d) pr[2 + d] = sO[lane * Stride + d];
    }
#else
    (void) views; (void) q; (void) partials; (void) n_heads; (void) n_kv; (void) hd; (void) gqa;
    (void) splits; (void) scale; (void) fmt;
    __trap();   // (no FP16 matrix cores on this pass: never launched - glm_decode_tc_ok() refuses)
#endif
}

}  // namespace maya::kernels

// The merge kernel is NOT here: it is six lines over glm_splitk_merge_row (the policy header's), and a
// non-template __global__ in a header included by both the shared and the family TU would be a duplicate
// symbol at their link - each TU defines its own, in its anonymous namespace.