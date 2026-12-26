// models/nemochonk/moe/moe_gpu.cu - N0.7 / N0.7b's device path: the router, the grouped MXFP4 / IQ3_S / Q8_0 /
// Q2_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS experts (+ N1.1's Q4_K / Q5_K / Q6_K and nc-gl-quant-types'
// Q3_K / IQ4_XS) with the relu^2 tanh-clamp epilogue, the latent and shared-expert matmuls, for NemoChonk
// (Mistral 5 Nano).  One source for CUDA and HIP (no arch-gated
// instructions: shfl + scalar int dots; the HIP build goes through include/saguaro/hip_compat).  The arithmetic
// mirrors moe.hpp's CPU core operation for operation: the exact-int dots of the quantised types with the
// activations quantised to their ggml-cpu vec_dot_type - Q8_0 per 32 for Q8_0 / MXFP4 (id = 127/amax, ties to
// even, f16 scale), Q8_K per 256 for Q2_K / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS
// (quantize_row_q8_K_ref: iscale = -127/max) - NOT DS4's MMVQ q8_1 rounding; f64 accumulation for F32 / F16 /
// BF16.  The E2M1 code table, the IQ3_S sub-block decode and the iq2 / IQ3_XXS / IQ1_S grids are llama.cpp's
// (ggml-common.h's kvalues_fp4 / iq3s_grid / iq2xxs_grid / iq2xs_grid / iq2s_grid / iq3xxs_grid / iq1s_grid_d,
// DS4's ds4_iq.cu decode); the MXFP4 staging is DS4's (byte loads for the unaligned 17-byte blocks); the Q2_K /
// IQ3_S / iq block dots are ggml-cpu's generic vec_dot rows.
#include "nemochonk/moe/moe_gpu.cuh"
#include "nemochonk/moe/moe_pick.hpp"
#include "nemochonk/moe/moe_tune.hpp"
#include "nemochonk/kernels/mm_il_table.hpp"
#include "nemochonk/kernels/nc_fuse.hpp"
#include "nemochonk/kernels/scratch_moves.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

// IQ1_S's grid: ggml-common.h compiles iq1s_grid for the C / C++ impls only, so the device reads the verbatim
// copy tools/nemochonk/gen_iq1s_grid.py generates from it
#include "nemochonk/moe/moe_iq1s_grid_d.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nemochonk::moe {
namespace {

// the largest block the launches use (the launch bounds and the router's reduction arrays are sized by
// it; N0.11's shape table's blocks are <= it, and the kernels stride over blockDim.x)
constexpr int kThreads = 256, kWarps = kThreads / 32;

// ---- the encodings, device mirrors of moe.hpp's (bit-identical; the f16 round is the hardware's rn)
__device__ __forceinline__ float e8m0_half_d(uint8_t x) {
    return __uint_as_float(x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23));
}
__device__ __forceinline__ float f16_d(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf16_d(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float f16_round_d(float f) { return __half2float(__float2half_rn(f)); }
__device__ __forceinline__ float bf16_round_d(float f) {   // ggml_compute_fp32_to_bf16: nearest even
    const uint32_t u = __float_as_uint(f);
    const uint32_t hi = ((u & 0x7fffffff) > 0x7f800000) ? ((u >> 16) | 64) : (u + (0x7fff + ((u >> 16) & 1))) >> 16;
    return __uint_as_float(hi << 16);
}
__device__ __forceinline__ float relu2_d(float x, float limit) {
    float t = tanhf(x * (1.0f / limit)) * limit;
    t = fmaxf(t, 0.0f);
    return t * t;
}

// one 32-value block, a warp's lane per value: the golden's ggml-cpu q8_0_act rule (id = 127/amax, ties to
// even, the f16 scale); a block whose amax underflows f16 gets dh 0 and zeroed codes
__device__ __forceinline__ void q8_block_d(const float* __restrict__ x, int8_t* __restrict__ codes, float* dh,
                                           int lane) {
    const float v = x[lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = f16_round_d(am / 127.0f), id = am != 0.0f ? 127.0f / am : 0.0f;
    codes[lane] = (int8_t)(d != 0.0f ? __float2int_rn(v * id) : 0.0f);
    if (lane == 0) *dh = d;
}

__host__ __device__ constexpr bool act_q8_K_d(uint32_t t) {
    return t == kTypeQ2_K || t == kTypeIQ3_S || t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ3_XXS ||
           t == kTypeIQ1_S || t == kTypeIQ2_S || t == kTypeQ3_K || t == kTypeIQ4_XS || t == kTypeQ4_K ||
           t == kTypeQ5_K || t == kTypeQ6_K;
}
__host__ __device__ constexpr bool kquant_lanes_d(uint32_t t) {
    return t == kTypeQ3_K || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K;
}

// one 256-value block, a warp's lane per 8 values: ggml's quantize_row_q8_K_ref (the first largest |x| gives
// max, iscale = -127/max, code = min(127, round-to-even(iscale * x)), d = 1/iscale); an all-zero block gets d 0
__device__ __forceinline__ void q8k_block_d(const float* __restrict__ x, int8_t* __restrict__ codes, float* d,
                                            int lane) {
    float am = 0.0f;
    int ai = 0x7fffffff;
    for (int i = 0; i < 8; ++i) {
        const int j = lane + 32 * i;
        const float ax = fabsf(x[j]);
        if (ax > am) {
            am = ax;
            ai = j;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ai, o);
        if (oa > am || (oa == am && oi < ai)) {
            am = oa;
            ai = oi;
        }
    }
    if (am == 0.0f) {
        for (int i = 0; i < 8; ++i) codes[lane + 32 * i] = 0;
        if (lane == 0) *d = 0.0f;
        return;
    }
    const float iscale = -127.f / x[ai];
    for (int i = 0; i < 8; ++i) {
        const int v = __float2int_rn(iscale * x[lane + 32 * i]);
        codes[lane + 32 * i] = (int8_t)(v < 127 ? v : 127);
    }
    if (lane == 0) *d = 1.0f / iscale;
}

// IQ3_S: one 32-value sub-block of a 256-value block as 32 signed grid codes (DS4's ds4_iq.cu decode)
__device__ __forceinline__ void iq3s_sub_codes_d(const uint8_t* blk, int ib, int8_t* codes) {
    const uint8_t* qs = blk + 2;
    auto ld2 = [](const uint8_t* p) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    };
    const uint32_t w0 = ld2(qs + 8 * ib), w1 = ld2(qs + 8 * ib + 4), h = blk[66 + ib], s4 = ld2(blk + 74 + 4 * ib);
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = l < 2 ? w0 : w1, sh = (uint32_t)(16 * (l & 1));
        const uint32_t i1 = ((w >> sh) & 255u) | ((h << (8 - 2 * l)) & 256u);
        const uint32_t i2 = ((w >> (sh + 8)) & 255u) | ((h << (7 - 2 * l)) & 256u);
        const uint32_t sg = s4 >> (8 * l);
        const uint32_t g[2] = {iq3s_grid[i1], iq3s_grid[i2]};
        for (int t = 0; t < 2; ++t)
            for (int j = 0; j < 4; ++j) {
                const int v = (int)((g[t] >> (8 * j)) & 0xffu);
                codes[8 * l + 4 * t + j] = (int8_t)(((sg >> (4 * t + j)) & 1u) ? -v : v);
            }
    }
}

template <uint32_t T>
__host__ __device__ constexpr size_t row_bytes_d(size_t n) {
    return T == kTypeMXFP4    ? n / 32 * 17
         : T == kTypeQ8_0     ? n / 32 * 34
         : T == kTypeIQ3_S    ? n / 256 * 110
         : T == kTypeQ2_K     ? n / 256 * 84
         : T == kTypeIQ2_XXS  ? n / 256 * 66
         : T == kTypeIQ2_XS   ? n / 256 * 74
         : T == kTypeIQ3_XXS  ? n / 256 * 98
         : T == kTypeIQ1_S    ? n / 256 * 50
         : T == kTypeQ3_K     ? n / 256 * 110
         : T == kTypeIQ4_XS   ? n / 256 * 136
         : T == kTypeQ4_K     ? n / 256 * 144
         : T == kTypeQ5_K     ? n / 256 * 176
         : T == kTypeQ6_K     ? n / 256 * 210
                              : n / 256 * 82;   // IQ2_S
}

// ggml-cpu's generic rows' final once-a-row step (moe.hpp's qrow_tail): 0.125f the iq2 formats, 0.25f
// IQ3_XXS, 1 the rest - x * 1.0f is the identity, the existing types' bits do not move
__host__ __device__ constexpr float qrow_tail_d(uint32_t t) {
    return t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ2_S ? 0.125f
         : t == kTypeIQ3_XXS                                        ? 0.25f
                                                                    : 1.0f;
}

// Q8_0 / MXFP4: the 32-value block b against 32 Q8_0 activation codes, the exact int dot times the two
// scales (the CPU core's wblock32, the same order)
template <uint32_t T>
__device__ __forceinline__ float wblock32_d(const uint8_t* __restrict__ row, int b, const int8_t* __restrict__ ac,
                                            float ad) {
    int dot = 0;
    float ws;
    if (T == kTypeMXFP4) {
        const uint8_t* blk = row + (size_t)b * 17;
        ws = e8m0_half_d(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t cb = blk[1 + j];
            dot += (int)ac[j] * (int)kvalues_fp4[cb & 15];
            dot += (int)ac[j + 16] * (int)kvalues_fp4[cb >> 4];
        }
    } else {
        const uint8_t* blk = row + (size_t)b * 34;
        ws = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        for (int j = 0; j < 32; ++j) dot += (int)ac[j] * (int)(int8_t)blk[2 + j];
    }
    return (float)dot * (ad * ws);
}

// the quantised types' 256-value block dots against 256 Q8_K activation codes under scale ad (the CPU core's
// wblock256 - ggml-cpu's generic vec_dot rows - the same order)
template <uint32_t T>
__device__ __forceinline__ float wblock256_d(const uint8_t* __restrict__ row, int b, const int8_t* __restrict__ ac,
                                             float ad) {
    if (T == kTypeQ2_K) {
        const uint8_t* blk = row + (size_t)b * 84;
        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += ac[16 * j + l];
            summs += bs * (blk[j] >> 4);
        }
        const float dall = ad * f16_d((uint16_t)(blk[80] | ((uint16_t)blk[81] << 8)));
        const float dmin = ad * f16_d((uint16_t)(blk[82] | ((uint16_t)blk[83] << 8)));
        int isum = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* q2 = blk + 16 + 32 * n;
            for (int j = 0; j < 4; ++j)
                for (int h = 0; h < 2; ++h) {
                    const int8_t* q8 = ac + 128 * n + 32 * j + 16 * h;
                    int isuml = 0;
                    for (int l = 0; l < 16; ++l) isuml += q8[l] * ((q2[16 * h + l] >> (2 * j)) & 3);
                    isum += (blk[8 * n + 2 * j + h] & 0xF) * isuml;
                }
        }
        return dall * (float)isum - dmin * (float)summs;
    }
    if (T == kTypeIQ2_XXS) {
        const uint8_t* blk = row + (size_t)b * 66;
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* g = blk + 2 + 8 * ib32;
            const uint32_t hi = (uint32_t)g[4] | ((uint32_t)g[5] << 8) | ((uint32_t)g[6] << 16) |
                                ((uint32_t)g[7] << 24);
            const int ls = 2 * (int)(hi >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + g[l]);
                const uint8_t signs = ksigns_iq2xs[(hi >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls;
        }
        return d * (float)bsum;
    }
    if (T == kTypeIQ2_XS) {
        const uint8_t* blk = row + (size_t)b * 74;
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const int ls1 = 2 * (blk[66 + ib32] & 0xf) + 1, ls2 = 2 * (blk[66 + ib32] >> 4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint16_t q = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | ((uint16_t)blk[3 + 8 * ib32 + 2 * l] << 8));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint16_t q = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | ((uint16_t)blk[3 + 8 * ib32 + 2 * l] << 8));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls2;
        }
        return d * (float)bsum;
    }
    if (T == kTypeIQ2_S) {
        const uint8_t* blk = row + (size_t)b * 82;
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const int ls1 = 1 + 2 * (blk[74 + ib32] & 0xf), ls2 = 1 + 2 * (blk[74 + ib32] >> 4);
            int32_t sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const int idx = (int)blk[2 + 4 * ib32 + l] | (((int)blk[66 + ib32] << (8 - 2 * l)) & 0x300);
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + idx);
                const uint8_t sg = blk[34 + 4 * ib32 + l];
                for (int j = 0; j < 8; ++j)
                    sumi1 += (int)ac[32 * ib32 + 8 * l + j] * (int)grid[j] * (sg & kmask_iq2xs[j] ? -1 : 1);
            }
            for (int l = 2; l < 4; ++l) {
                const int idx = (int)blk[2 + 4 * ib32 + l] | (((int)blk[66 + ib32] << (8 - 2 * l)) & 0x300);
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + idx);
                const uint8_t sg = blk[34 + 4 * ib32 + l];
                for (int j = 0; j < 8; ++j)
                    sumi2 += (int)ac[32 * ib32 + 8 * l + j] * (int)grid[j] * (sg & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
        }
        return d * (float)bsum;
    }
    if (T == kTypeIQ3_XXS) {
        const uint8_t* blk = row + (size_t)b * 98;
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* gas = blk + 66 + 4 * ib32;
            const uint32_t aux32 = (uint32_t)gas[0] | ((uint32_t)gas[1] << 8) | ((uint32_t)gas[2] << 16) |
                                   ((uint32_t)gas[3] << 24);
            const int ls = 2 * (int)(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l]);
                const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    sumi += (int)grid1[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                    sumi += (int)grid2[j] * (int)ac[32 * ib32 + 8 * l + 4 + j] *
                            (signs & kmask_iq2xs[j + 4] ? -1 : 1);
                }
            }
            bsum += sumi * ls;
        }
        return d * (float)bsum;
    }
    if (T == kTypeIQ1_S) {
        const uint8_t* blk = row + (size_t)b * 50;
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
        int32_t bsums[16];
        for (int g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (int l = 0; l < 16; ++l) s += ac[16 * g + l];
            bsums[g] = s;
        }
        int32_t sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qh = (uint16_t)(blk[34 + 2 * ib] | ((uint16_t)blk[35 + 2 * ib] << 8));
            const int ls = 2 * ((qh >> 12) & 7) + 1;
            const int delta = (qh & 0x8000) ? -1 : 1;
            int32_t lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int idx = (int)blk[2 + 4 * ib + l] | (((qh >> 3 * l) & 7) << 8);
                const int8_t* grid = (const int8_t*)(iq1s_grid_d + idx);
                for (int j = 0; j < 8; ++j) lsum += (int)ac[32 * ib + 8 * l + j] * (int)grid[j];
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (bsums[2 * ib] + bsums[2 * ib + 1]);
        }
        return d * ((float)sumi + IQ1S_DELTA * (float)sumi1);
    }
    const uint8_t* blk = row + (size_t)b * 110;
    const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad;
    int bsum = 0;
    for (int ib = 0; ib < 8; ++ib) {
        int8_t wc[32];
        iq3s_sub_codes_d(blk, ib, wc);
        int sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += (int)wc[j] * (int)ac[32 * ib + j];
        bsum += sumi * (2 * ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15) + 1);
    }
    return d * (float)bsum;
}

// Q4_K / Q5_K / Q6_K rows (N1.1): the CPU core's kquant_row_dot - ggml-cpu's generic eight-lane rows - the
// same int lanes, the same f32 order (the codes formed on the fly instead of staged in aux8: the same values)
__device__ __forceinline__ void kq_scale_min_d(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
template <uint32_t T>
__device__ __forceinline__ float kquant_row_dot_d(const uint8_t* __restrict__ row, int in,
                                                  const int8_t* __restrict__ ac, const float* __restrict__ ad) {
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sumf = 0;
    for (int i = 0; i < in / 256; ++i) {
        const int8_t* q8 = ac + (size_t)i * 256;
        int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (T == kTypeQ6_K) {
            const uint8_t* blk = row + (size_t)i * 210;
            const int8_t* sc = (const int8_t*)(blk + 192);
            for (int v = 0; v < 256; ++v) {   // value v: half n, quarter g (the shift), lane l of 32
                const int n = v >> 7, g = (v >> 5) & 3, l = v & 31;
                const uint8_t* ql = blk + 64 * n;
                const uint8_t* qh = blk + 128 + 32 * n;
                const int lo = g == 0 ? (ql[l] & 0xF) : g == 1 ? (ql[l + 32] & 0xF) : g == 2 ? (ql[l] >> 4)
                                                                                           : (ql[l + 32] >> 4);
                const int a = (int)(int8_t)(lo | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
                aux32[v & 7] += (int)sc[v >> 4] * (int)(int16_t)((int)q8[v] * a);
            }
            const float d = f16_d((uint16_t)(blk[208] | ((uint16_t)blk[209] << 8))) * ad[i];
            for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
            continue;
        }
        if (T == kTypeQ3_K) {
            const uint8_t* blk = row + (size_t)i * 110;
            uint32_t aux[4];
            aux[0] = (uint32_t)blk[96] | ((uint32_t)blk[97] << 8) | ((uint32_t)blk[98] << 16) |
                     ((uint32_t)blk[99] << 24);
            aux[1] = (uint32_t)blk[100] | ((uint32_t)blk[101] << 8) | ((uint32_t)blk[102] << 16) |
                     ((uint32_t)blk[103] << 24);
            aux[2] = (uint32_t)blk[104] | ((uint32_t)blk[105] << 8) | ((uint32_t)blk[106] << 16) |
                     ((uint32_t)blk[107] << 24);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
            const int8_t* sc = (const int8_t*)aux;
            const uint8_t* q3 = blk + 32;   // qs; the hmask is blk[0..31]
            for (int v = 0; v < 256; ++v) {   // value v: 128-half nn, 32-chunk c, lane l of 32
                const int nn = v >> 7, c = (v >> 5) & 3, l = v & 31;
                const int a = (int)((q3[32 * nn + l] >> (2 * c)) & 3) - ((blk[l] & (1 << (4 * nn + c))) ? 0 : 4);
                aux32[v & 7] += (sc[v >> 4] - 32) * (int)(int16_t)((int)q8[v] * a);
            }
            const float d = f16_d((uint16_t)(blk[108] | ((uint16_t)blk[109] << 8))) * ad[i];
            for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
            continue;
        }
        const bool five = T == kTypeQ5_K;
        const uint8_t* blk = row + (size_t)i * (five ? 176 : 144);
        const uint8_t* q4 = blk + (five ? 48 : 16);
        const uint8_t* hm = blk + 16;
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += q8[16 * j + l];
            int sc, mn;
            kq_scale_min_d(j / 2, blk + 4, &sc, &mn);
            sumi += bs * mn;
        }
        for (int v = 0; v < 256; ++v) {   // value v: 64-chunk c, nibble half h, lane l of 32
            const int c = v >> 6, h = (v >> 5) & 1, l = v & 31;
            int a = h ? (q4[32 * c + l] >> 4) : (q4[32 * c + l] & 0xF);
            if (five && (hm[l] & (1 << (2 * c + h)))) a += 16;
            int sc, mn;
            kq_scale_min_d(v >> 5, blk + 4, &sc, &mn);
            aux32[v & 7] += sc * (int)(int16_t)((int)q8[v] * a);
        }
        const float d = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad[i];
        for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
        const float dmin = f16_d((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8))) * ad[i];
        sumf -= dmin * (float)sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    return sumf;
}

// IQ4_XS rows (nc-gl-quant-types): the CPU core's iq4xs_row_dot - ggml-cpu's generic vec_dot_iq4_xs_q8_K -
// the same int half-dots against kvalues_iq4nl, the same two f32 steps a 32-value sub-block, in order
template <uint32_t T>
__device__ __forceinline__ float iq4xs_row_dot_d(const uint8_t* __restrict__ row, int in,
                                                 const int8_t* __restrict__ ac, const float* __restrict__ ad) {
    float sumf = 0;
    for (int ibl = 0; ibl < in / 256; ++ibl) {
        const uint8_t* blk = row + (size_t)ibl * 136;
        const float d4d8 = f16_d((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8))) * ad[ibl];
        uint16_t h = (uint16_t)(blk[2] | ((uint16_t)blk[3] << 8));
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        const int8_t* q8 = ac + (size_t)ibl * 256;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t ls1 = (sl[ib / 2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (sl[ib / 2] >> 4) | ((h << 2) & 0x30);
            h = (uint16_t)(h >> 4);
            const float d1 = d4d8 * (float)(ls1 - 32), d2 = d4d8 * (float)(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d1 * (float)(sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d2 * (float)(sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    return sumf;
}

// a quantised row of `in` values against its activation codes / scales, the blocks summed in f32 in order
// (qrow_tail_d's final step once a row)
template <uint32_t T>
__device__ __forceinline__ float qrow_dot_d(const uint8_t* __restrict__ row, int in, const int8_t* __restrict__ ac,
                                            const float* __restrict__ ad) {
    if (kquant_lanes_d(T)) return kquant_row_dot_d<T>(row, in, ac, ad);
    if (T == kTypeIQ4_XS) return iq4xs_row_dot_d<T>(row, in, ac, ad);
    float acc = 0;
    if (act_q8_K_d(T))
        for (int b = 0; b < in / 256; ++b) acc += wblock256_d<T>(row, b, ac + (size_t)b * 256, ad[b]);
    else
        for (int b = 0; b < in / 32; ++b) acc += wblock32_d<T>(row, b, ac + (size_t)b * 32, ad[b]);
    return acc * qrow_tail_d(T);
}

// a row of n activations quantised to T's vec_dot_type by the block's warps
template <uint32_t T>
__device__ __forceinline__ void act_quant_d(const float* __restrict__ x, int n, int8_t* __restrict__ codes,
                                            float* __restrict__ d) {
    const int w = threadIdx.x >> 5, nw = (int) blockDim.x >> 5, lane = threadIdx.x & 31;
    if (act_q8_K_d(T))
        for (int b = w; b < n / 256; b += nw) q8k_block_d(x + (size_t) b * 256, codes + (size_t) b * 256, d + b, lane);
    else
        for (int b = w; b < n / 32; b += nw) q8_block_d(x + (size_t) b * 32, codes + (size_t) b * 32, d + b, lane);
}

// ---- the dense matmul: y (T, out) = W (out, in) @ x (T, in); EPI 0 none, 1 relu^2 clamp, 2 add
struct DenseArgs {
    const uint8_t* w;
    size_t w_row;
    int in, out;
    const float* x;
    float* y;
    const float* add;
    float clamp;
};

template <uint32_t WT, int EPI>
__global__ void __launch_bounds__(kThreads) dense_kernel(const DenseArgs a) {
    extern __shared__ int8_t sh8[];
    float* shf = (float*)(sh8 + a.in);   // Q8_0: the row's activation scales (Q8_K types: per 256)
    const int t = blockIdx.x;
    const float* x = a.x + (size_t)t * a.in;
    float* y = a.y + (size_t)t * a.out;
    if (WT == kTypeQ8_0 || act_q8_K_d(WT)) {
        act_quant_d<WT>(x, a.in, sh8, shf);
        __syncthreads();
    }
    for (int o = threadIdx.x; o < a.out; o += (int) blockDim.x) {
        const uint8_t* row = a.w + (size_t) o * a.w_row;
        float acc;
        if (WT == kTypeQ8_0 || act_q8_K_d(WT)) {
            acc = qrow_dot_d<WT>(row, a.in, sh8, shf);
        } else {
            double s = 0;
            for (int k = 0; k < a.in; ++k) {
                float wv, xv = x[k];
                if (WT == kTypeF32) wv = *(const float*)(row + (size_t)k * 4);
                else if (WT == kTypeF16) wv = f16_d((uint16_t)(row[2 * k] | ((uint16_t)row[2 * k + 1] << 8)));
                else wv = bf16_d((uint16_t)(row[2 * k] | ((uint16_t)row[2 * k + 1] << 8)));
                if (WT == kTypeBF16) xv = bf16_round_d(xv);
                s += (double)wv * (double)xv;
            }
            acc = (float)s;
        }
        if (EPI == 1) acc = relu2_d(acc, a.clamp);
        if (EPI == 2) acc = a.add[(size_t)t * a.out + o] + acc;
        y[o] = acc;
    }
}

// ---- the router: sigmoid, the bias in score (or logit) space, top-k with ties to the lower index, the
// normalised-sigmoid weights
struct RouterArgs {
    const float* logits;
    const float* bias;
    float* probs;
    float* sel;
    int32_t* ids;
    float* weights;
    int ne, k;
    float scale;
    int score_space;
    int renorm;
};

__global__ void __launch_bounds__(kThreads) router_kernel(const RouterArgs a) {
    extern __shared__ uint8_t taken[];   // ne bytes
    __shared__ float red_v[kWarps];
    __shared__ int red_i[kWarps];
    __shared__ int32_t picks[16];
    const int t = blockIdx.x;
    const float* lg = a.logits + (size_t)t * a.ne;
    float* pr = a.probs + (size_t)t * a.ne;
    float* sl = a.sel + (size_t)t * a.ne;
    for (int e = threadIdx.x; e < a.ne; e += (int) blockDim.x) {
        const float p = (float)(1.0 / (1.0 + exp(-(double)lg[e])));
        pr[e] = p;
        sl[e] = (a.score_space ? p : lg[e]) + a.bias[e];
    }
    for (int i = threadIdx.x; i < a.ne; i += (int) blockDim.x) taken[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    for (int j = 0; j < a.k; ++j) {
        float bv = __int_as_float(0xff800000);
        int bi = -1;
        for (int e = threadIdx.x; e < a.ne; e += (int) blockDim.x)
            if (!taken[e] && (sl[e] > bv || (sl[e] == bv && (bi < 0 || e < bi)))) {
                bv = sl[e];
                bi = e;
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[w] = bv;
            red_i[w] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float wv = __int_as_float(0xff800000);
            int wi = -1;
            for (int i = 0; i < nw; ++i)
                if (red_i[i] >= 0 && (red_v[i] > wv || (red_v[i] == wv && (wi < 0 || red_i[i] < wi)))) {
                    wv = red_v[i];
                    wi = red_i[i];
                }
            if (wi < 0)
                for (int e = 0; e < a.ne; ++e)
                    if (!taken[e]) {
                        wi = e;
                        break;
                    }
            taken[wi] = 1;
            picks[j] = wi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int i = 1; i < a.k; ++i) {   // the ids ascending (ref.py's topk_set sorts them)
            const int32_t v = picks[i];
            int j = i - 1;
            while (j >= 0 && picks[j] > v) {
                picks[j + 1] = picks[j];
                --j;
            }
            picks[j + 1] = v;
        }
        for (int j = 0; j < a.k; ++j) a.ids[(size_t)t * a.k + j] = picks[j];
        double s = 0;
        float wv[16];
        for (int j = 0; j < a.k; ++j) {
            wv[j] = pr[(size_t)picks[j]];
            s += (double)wv[j];
        }
        if (a.renorm) {
            const float sf = (float)s, den = sf > 6.103515625e-5f ? sf : 6.103515625e-5f;
            for (int j = 0; j < a.k; ++j) wv[j] = wv[j] / den;
        }
        for (int j = 0; j < a.k; ++j) a.weights[(size_t)t * a.k + j] = wv[j] * a.scale;
    }
}

// ---- the experts' work list: one block, the items (t, j) grouped by expert
struct GroupArgs {
    const int32_t* ids;
    int32_t* counts;
    int32_t* offsets;
    int32_t* items_t;
    int32_t* items_j;
    int T, k, ne;
};

__global__ void group_kernel(const GroupArgs a) {
    extern __shared__ int32_t cursor[];   // ne ints
    const int e = threadIdx.x;
    for (int i = e; i < a.ne; i += blockDim.x) {
        a.counts[i] = 0;
        cursor[i] = 0;
    }
    __syncthreads();
    for (int i = e; i < a.T * a.k; i += blockDim.x) atomicAdd(&a.counts[a.ids[i]], 1);
    __syncthreads();
    if (e == 0) {
        int off = 0;
        for (int i = 0; i < a.ne; ++i) {
            a.offsets[i] = off;
            off += a.counts[i];
        }
        a.offsets[a.ne] = off;
    }
    __syncthreads();
    for (int i = e; i < a.T * a.k; i += blockDim.x) {
        const int ex = a.ids[i];
        const int pos = a.offsets[ex] + atomicAdd(&cursor[ex], 1);
        a.items_t[pos] = i / a.k;
        a.items_j[pos] = i % a.k;
    }
}

// ---- the grouped experts: one block per expert, its items in turn; per item the latent is quantised, the up
// row run with the relu^2 clamp into the shared activation, re-quantised, and the down row run into the slot
struct ExpertArgs {
    const uint8_t* up;
    const uint8_t* down;
    size_t up_e, down_e;   // bytes per expert
    const float* latent;
    const int32_t* counts;
    const int32_t* offsets;
    const int32_t* items_t;
    const int32_t* items_j;
    float* a;
    float* slots;
    int lat, fexp, k;
    float clamp;
    // N1.3's residency: per-expert device pointers (null = not on this card - its slots are the lane's);
    // null tables = the layer's contiguous up / down above
    const uint8_t* const* up_tab;
    const uint8_t* const* down_tab;
};

template <uint32_t TU, uint32_t TD>
__global__ void __launch_bounds__(kThreads) expert_kernel(const ExpertArgs a) {
    extern __shared__ int8_t sh[];
    int8_t* lcodes = sh;                                // lat
    float* lscales = (float*)(sh + a.lat);              // lat / 32 (Q8_0) or lat / 256 (Q8_K)
    float* ash = (float*)(sh + a.lat + (size_t)(a.lat / 32) * 4);   // fexp
    int8_t* acodes = (int8_t*)(ash + a.fexp);           // fexp
    float* ascales = (float*)(acodes + a.fexp);         // fexp / 32 or fexp / 256
    const int e = blockIdx.x;
    if (a.counts[e] == 0) return;
    const uint8_t* up_e = a.up_tab ? a.up_tab[e] : a.up + (size_t)e * a.up_e;
    const uint8_t* down_e = a.down_tab ? a.down_tab[e] : a.down + (size_t)e * a.down_e;
    if (!up_e || !down_e) return;   // the lane's expert
    // N0.11's item split: gridDim.y blocks share an expert's work list by contiguous slices (disjoint
    // items, disjoint slot writes - the same arithmetic per item); 1 is N0.7's whole-list block
    const int cnt = a.offsets[e + 1] - a.offsets[e], isplit = (int) gridDim.y;
    const int lo = a.offsets[e] + (int) ((int64_t) blockIdx.y * cnt / isplit);
    const int hi = a.offsets[e] + (int) ((int64_t) (blockIdx.y + 1) * cnt / isplit);
    for (int it = lo; it < hi; ++it) {
        const int t = a.items_t[it], j = a.items_j[it];
        act_quant_d<TU>(a.latent + (size_t)t * a.lat, a.lat, lcodes, lscales);
        __syncthreads();
        for (int o = threadIdx.x; o < a.fexp; o += (int) blockDim.x) {
            const uint8_t* row = up_e + (size_t) o * row_bytes_d<TU>((size_t) a.lat);
            const float av = relu2_d(qrow_dot_d<TU>(row, a.lat, lcodes, lscales), a.clamp);
            ash[o] = av;
            a.a[((size_t)t * a.k + j) * a.fexp + o] = av;
        }
        __syncthreads();
        act_quant_d<TD>(ash, a.fexp, acodes, ascales);
        __syncthreads();
        for (int l = threadIdx.x; l < a.lat; l += (int) blockDim.x) {
            const uint8_t* row = down_e + (size_t) l * row_bytes_d<TD>((size_t) a.fexp);
            a.slots[((size_t)t * a.k + j) * a.lat + l] = qrow_dot_d<TD>(row, a.fexp, acodes, ascales);
        }
        __syncthreads();
    }
}

// ---- acc = the weighted slots summed (j order), routed = rms_norm(acc, ffn_routed_norm)
struct AccNormArgs {
    const float* slots;
    const float* weights;
    const float* norm;
    float* acc;
    float* routed;
    int lat, k;
    float eps;
};

__global__ void __launch_bounds__(kThreads) acc_norm_kernel(const AccNormArgs a) {
    extern __shared__ float shacc[];   // lat
    __shared__ float sinv;
    __shared__ double part[kWarps];
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < a.lat; i += (int) blockDim.x) {
        float s = 0;
        for (int j = 0; j < a.k; ++j)
            s += a.slots[((size_t)t * a.k + j) * a.lat + i] * a.weights[(size_t)t * a.k + j];
        shacc[i] = s;
        a.acc[(size_t)t * a.lat + i] = s;
    }
    __syncthreads();
    double s = 0;   // the f64 sum by warps, then over them
    for (int i = threadIdx.x; i < a.lat; i += (int) blockDim.x) s += (double)shacc[i] * shacc[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        s = 0;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += part[i];
        sinv = 1.0f / sqrtf((float)(s / (double)a.lat) + a.eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.lat; i += (int) blockDim.x)
        a.routed[(size_t)t * a.lat + i] = shacc[i] * sinv * a.norm[i];
}

// ---- the tiled rows x picks form of the Q8_0 / MXFP4 matmuls (the dense layers and the grouped experts): a
// block owns 128 output rows of one weight (a layer's, or one expert's) and walks its picks 16 at a time; the
// rows' 8-block slabs and the picks' pre-quantised codes are staged in shared, each row block decoded once and
// dotted with every pick.  Per (pick, row) the numbers are qrow_dot_d's: the exact int block dot times
// (ad * ws) added in f32 in block order, then the epilogue - the same bits as dense_kernel / expert_kernel.
__device__ __forceinline__ int nc_dp4a(int a, int b, int c) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610) || defined(MAYA_USE_HIP)
    return __dp4a(a, b, c);   // CUDA: the toolkit's, sm_61 and newer.  HIP: hip_compat's (its force-included
                              // cuda_runtime.h) - the signed dot4 of gfx11 / gfx12 and of the CDNA parts, the
                              // portable byte path on everything else; the same int32 as the loop below on any
                              // of them (hip_compat/intrinsics.hpp's dp4a; kernels/dp4a.hpp:13-14)
#else
    for (int i = 0; i < 4; ++i) c += (int) (int8_t) (a >> (8 * i)) * (int) (int8_t) (b >> (8 * i));
    return c;
#endif
}

// a row of n values quantised to Q8_0 codes, a warp a 32-block (q8_block_d, the kernels' own rule)
__global__ void quant_rows_kernel(const float* __restrict__ x, int8_t* __restrict__ codes, float* __restrict__ d,
                                  size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b < nblocks) q8_block_d(x + b * 32, codes + b * 32, d + b, threadIdx.x & 31);
}

struct TileArgs {
    const uint8_t* w;              // dense: the rows; experts: the layer's contiguous experts (w_e bytes each)
    const uint8_t* const* tab;     // experts: the residency's per-expert rows (null = not on this card)
    size_t w_row, w_e;
    int in, out;
    const int8_t* codes;           // the picks' activations as Q8_0 codes (in a row) and scales (in / 32 a row)
    const float* scales;
    int mode;                      // 0 dense (pick q = row q), 1 expert up (src t, dst t k + j), 2 expert down (t k + j)
    int T, k;
    const int32_t* offsets;
    const int32_t* items_t;
    const int32_t* items_j;
    float* y;                      // dst rows of `out`
    const float* add;              // EPI 2
    float clamp;
};
constexpr int kTO = 128, kSB = 8, kIT = 16;

template <uint32_t WT, int EPI>
__global__ void __launch_bounds__(kTO) tile_kernel(const TileArgs a) {
    constexpr int BB = WT == kTypeMXFP4 ? 17 : 34;
    constexpr int RSW = ((kSB * BB + 3) / 4) | 1;   // a row's slab in words, odd: the rows' reads spread over the banks
    __shared__ uint32_t wsh[kTO * RSW];
    __shared__ int32_t csh[kIT][kSB * 8];
    __shared__ float dsh[kIT][kSB];
    const int tid = threadIdx.x;
    const uint8_t* wb = a.w;
    int lo = 0, hi = a.T;
    if (a.mode != 0) {
        const int e = blockIdx.x;
        lo = a.offsets[e];
        hi = a.offsets[e + 1];
        if (hi == lo) return;
        wb = a.tab ? a.tab[e] : a.w + (size_t) e * a.w_e;
        if (!wb) return;   // the lane's expert
    }
    {
        const int cnt = hi - lo, zs = (int) gridDim.z, z = (int) blockIdx.z;
        const int l2 = lo + (int) ((int64_t) z * cnt / zs), h2 = lo + (int) ((int64_t) (z + 1) * cnt / zs);
        lo = l2, hi = h2;
    }
    const int o0 = (int) blockIdx.y * kTO, o = o0 + tid, nb = a.in / 32;
    const uint8_t* wsb = reinterpret_cast<const uint8_t*>(wsh);
    const bool wal = (a.w_row & 3) == 0 && ((uintptr_t) wb & 3) == 0;
    for (int q0 = lo; q0 < hi; q0 += kIT) {
        const int nq = hi - q0 < kIT ? hi - q0 : kIT;
        float acc[kIT];
#pragma unroll
        for (int q = 0; q < kIT; ++q) acc[q] = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += kSB) {
            const int sb = nb - b0 < kSB ? nb - b0 : kSB, bytes = sb * BB;
            __syncthreads();
            if (wal) {   // the rows' slabs in words (a slab starts 4-byte aligned: 8 blocks of 17 / 34 bytes)
                const int wds = bytes / 4, rem = bytes & 3;
                for (int e = tid; e < kTO * wds; e += kTO) {
                    const int r = e / wds, c = e % wds;
                    wsh[r * RSW + c] = o0 + r < a.out ? reinterpret_cast<const uint32_t*>(
                                                            wb + (size_t) (o0 + r) * a.w_row + (size_t) b0 * BB)[c]
                                                      : 0u;
                }
                for (int e = tid; e < kTO * rem; e += kTO) {
                    const int r = e / rem, c = wds * 4 + e % rem;
                    reinterpret_cast<uint8_t*>(wsh)[r * RSW * 4 + c] =
                        o0 + r < a.out ? wb[(size_t) (o0 + r) * a.w_row + (size_t) b0 * BB + c] : 0;
                }
            } else {
                for (int e = tid; e < kTO * bytes; e += kTO) {
                    const int r = e / bytes, c = e % bytes;
                    reinterpret_cast<uint8_t*>(wsh)[r * RSW * 4 + c] =
                        o0 + r < a.out ? wb[(size_t) (o0 + r) * a.w_row + (size_t) b0 * BB + c] : 0;
                }
            }
            for (int e = tid; e < nq * sb * 8; e += kTO) {
                const int qq = e / (sb * 8), wd = e % (sb * 8), it = q0 + qq;
                const int src = a.mode == 1 ? a.items_t[it] : a.mode == 2 ? a.items_t[it] * a.k + a.items_j[it] : it;
                csh[qq][wd] = reinterpret_cast<const int32_t*>(a.codes + (size_t) src * a.in + (size_t) b0 * 32)[wd];
            }
            for (int e = tid; e < nq * sb; e += kTO) {
                const int qq = e / sb, bb = e % sb, it = q0 + qq;
                const int src = a.mode == 1 ? a.items_t[it] : a.mode == 2 ? a.items_t[it] * a.k + a.items_j[it] : it;
                dsh[qq][bb] = a.scales[(size_t) src * nb + b0 + bb];
            }
            __syncthreads();
            if (o < a.out) {
                for (int bb = 0; bb < sb; ++bb) {
                    const uint8_t* bp = wsb + tid * RSW * 4 + bb * BB;
                    int wv[8];
                    float ws;
                    if (WT == kTypeMXFP4) {
                        ws = e8m0_half_d(bp[0]);
#pragma unroll
                        for (int w = 0; w < 4; ++w) {   // values 4w.. from the low nibbles, 16 + 4w.. from the high
                            uint32_t lo4 = 0, hi4 = 0;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint8_t cb = bp[1 + 4 * w + i];
                                lo4 |= (uint32_t) (uint8_t) kvalues_fp4[cb & 15] << (8 * i);
                                hi4 |= (uint32_t) (uint8_t) kvalues_fp4[cb >> 4] << (8 * i);
                            }
                            wv[w] = (int) lo4;
                            wv[w + 4] = (int) hi4;
                        }
                    } else {
                        ws = f16_d((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
#pragma unroll
                        for (int w = 0; w < 8; ++w)
                            wv[w] = (int) ((uint32_t) bp[2 + 4 * w] | ((uint32_t) bp[3 + 4 * w] << 8) |
                                           ((uint32_t) bp[4 + 4 * w] << 16) | ((uint32_t) bp[5 + 4 * w] << 24));
                    }
#pragma unroll
                    for (int q = 0; q < kIT; ++q) {
                        if (q < nq) {
                            int dot = 0;
#pragma unroll
                            for (int w = 0; w < 8; ++w) dot = nc_dp4a(wv[w], csh[q][bb * 8 + w], dot);
                            acc[q] += (float) dot * (dsh[q][bb] * ws);
                        }
                    }
                }
            }
        }
        if (o < a.out) {
#pragma unroll
            for (int q = 0; q < kIT; ++q) {
                if (q >= nq) break;
                const int it = q0 + q;
                const int dst = a.mode == 0 ? it : a.items_t[it] * a.k + a.items_j[it];
                float v = acc[q];
                if (EPI == 1) v = relu2_d(v, a.clamp);
                if (EPI == 2) v = a.add[(size_t) dst * a.out + o] + v;
                a.y[(size_t) dst * a.out + o] = v;
            }
        }
    }
}

// the pre-quantised activations, a grow-only buffer per (thread, card)
struct QuantScratch {
    int8_t* codes = nullptr;
    float* d = nullptr;
    size_t n = 0;
    ~QuantScratch() {
        if (codes) cudaFree(codes);
        if (d) cudaFree(d);
    }
};
QuantScratch* quant_scratch(size_t n) {
    static thread_local QuantScratch qs[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return nullptr;
    }
    QuantScratch& q = qs[dev];
    if (q.n < n) {
        ++kernels::scratch_moves();
        if (q.codes) cudaFree(q.codes);
        if (q.d) cudaFree(q.d);
        q.codes = nullptr, q.d = nullptr, q.n = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&q.codes), n) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&q.d), n / 32 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            if (q.codes) cudaFree(q.codes);
            q.codes = nullptr;
            q.d = nullptr;
            return nullptr;
        }
        q.n = n;
    }
    return &q;
}

// a second grow-only scratch (the decode GEMVs keep the latent's codes and the picks' codes apart)
constexpr size_t kPickItems = 640;   // ... and where the types have no tiled form (a short read, 64 rows)
constexpr size_t kGvItems = 192;   // the picks a decode step takes one by one (4 chats x 4 tokens: 160)
QuantScratch* quant_scratch2(size_t n) {
    static thread_local QuantScratch qs[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return nullptr;
    }
    QuantScratch& q = qs[dev];
    if (q.n < n) {
        ++kernels::scratch_moves();
        if (q.codes) cudaFree(q.codes);
        if (q.d) cudaFree(q.d);
        q.codes = nullptr, q.d = nullptr, q.n = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&q.codes), n) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&q.d), n / 32 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            if (q.codes) cudaFree(q.codes);
            q.codes = nullptr;
            q.d = nullptr;
            return nullptr;
        }
        q.n = n;
    }
    return &q;
}

// x (rows, in) quantised into the scratch; null when the scratch is refused (the caller keeps its old kernel)
QuantScratch* quant_rows(const float* x, size_t rows, size_t in, cudaStream_t s) {
    QuantScratch* q = quant_scratch(rows * in);
    if (!q) return nullptr;
    const size_t nblocks = rows * in / 32;
    quant_rows_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>(x, q->codes, q->d, nblocks);
    return q;
}

// The card's table key for kernels/mm_il_table.hpp's lookup (QFN's il_cc, engines/qfn/src/kernels/cuda/
// native_mmvq.cu:3451-3468, as kernels/mm.cu's): the compute capability major * 10 + minor on CUDA (the T4's
// 75, the P40's 61); the 9070 XT's gfx1201 on HIP (the gcn name's family - gdp_chunk.hpp's
// gdp_chunk_path_of_hip's matching - the plan's gfx1201 table's key).  0 - the old fixed dispatch - on any
// card without a table (and a cardless query's answer).  Cached per device ordinal, unlocked as QFN's il_cc
// is: the query is idempotent and the race benign.
int il_cc() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return 0;
    }
    if (cc[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
#if defined(__HIPCC__)
        cc[dev] = std::strncmp(p.gcnArchName, "gfx1201", 7) == 0 ? 1201 : 0;
#else
        cc[dev] = p.major * 10 + p.minor;
#endif
        cudaGetLastError();
    }
    return cc[dev];
}

// ---- the decode GEMVs (QFN's MMVQ shape, engines/qfn's mmvq / ggml mmvq.cu): a warp an output row, 4 lanes a
// 32-block (8 values each), dp4a on the Q8_0 activation codes, f32 sums reduced by shuffles.  Item mode
// (experts): blockIdx.y is the pick i = t k + j, its expert read from the device ids (no host round trip),
// its rows from the residency's table (null: the lane's pick, skipped - its slot came from moe_put_slots).
// The rows a warp are the card's table's (kernels/mm_il_table.hpp, PLAN-nc-speed-mmvq): launch_gemv asks it,
// and every cell is bitwise these kernels' output whatever it says (docs/MMVQ_IL_TABLE.md:6-8's rule).
constexpr int kGvRows = 8;   // the most token rows the dense GEMV takes (a decode step's rows x width)
constexpr int kGvWarps = 4;

// llama.cpp's get_int_from_table_16 (ggml-cuda/vecdotq.cuh): 8 nibbles -> their table bytes, low nibbles in .x
__device__ __forceinline__ int2 fp4_lut(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;   // kvalues_fp4
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> sh), hi = __byte_perm(t2, t3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

struct GemvArgs {
    const uint8_t* w;
    const uint8_t* const* tab;
    size_t w_row, w_e;
    int in, out;
    const int8_t* codes;
    const float* scales;
    int mode;            // 0 dense (rows 0..T-1), 1 expert up (act row t), 2 expert down (act row i)
    int T, k;
    const int32_t* ids;  // modes 1 / 2: (T, k) picks
    float* y;
    const float* add;    // EPI 2
    float clamp;
    const float* src; // fuse: the float rows, rounded into the block's shared memory by the kernel itself
    int fuse;
};

template <uint32_t WT, int EPI, int R>
__global__ void __launch_bounds__(32 * kGvWarps) gemv_kernel(const GemvArgs a) {
    // fused: rounded first, before any warp returns (all of them reach the barrier)
    extern __shared__ int8_t shq[];
    const int8_t* gcodes = a.codes;
    const float* gscales = a.scales;
    const uint8_t* wb = a.w;
    int r0 = 0, dst0 = 0;
    if (a.mode != 0) {
        const int i = (int) blockIdx.y, e = a.ids[i];
        wb = a.tab ? a.tab[e] : a.w + (size_t) e * a.w_e;
        if (!wb) return;
        r0 = a.mode == 1 ? i / a.k : i;
        dst0 = i;
        if (a.fuse) {
            act_quant_d<WT>(a.src + (size_t) r0 * a.in, a.in, shq, (float*) (shq + (size_t) a.in));
            __syncthreads();
            gcodes = shq;
            gscales = (const float*) (shq + (size_t) a.in);
            r0 = 0;
        }
    } else if (a.fuse) {
        act_quant_d<WT>(a.src, a.T * a.in, shq, (float*) (shq + (size_t) a.T * a.in));
        __syncthreads();
        gcodes = shq;
        gscales = (const float*) (shq + (size_t) a.T * a.in);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = (int) blockIdx.x * kGvWarps + warp;
    if (o >= a.out) return;
    const uint8_t* row = wb + (size_t) o * a.w_row;
    const int nb = a.in / 32, sub = lane & 3;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        int w0, w1, ao0, ao1;
        float ws;
        if (WT == kTypeMXFP4) {
            const uint8_t* bp = row + (size_t) b * 17;
            ws = e8m0_half_d(bp[0]);
            const uint32_t q4 = (uint32_t) bp[1 + 4 * sub] | ((uint32_t) bp[2 + 4 * sub] << 8) |
                                ((uint32_t) bp[3 + 4 * sub] << 16) | ((uint32_t) bp[4 + 4 * sub] << 24);
            const int2 v = fp4_lut(q4);
            w0 = v.x, w1 = v.y;
            ao0 = 4 * sub, ao1 = 16 + 4 * sub;
        } else {
            const uint8_t* bp = row + (size_t) b * 34;
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(bp);   // the blocks are 2-byte aligned
            ws = f16_d(hp[0]);
            const uint16_t* qp = hp + 1 + 4 * sub;
            w0 = (int) ((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            w1 = (int) ((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
            ao0 = 8 * sub, ao1 = 8 * sub + 4;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (a.mode == 0 && r >= a.T) break;
            const int ar = r0 + r;
            const int8_t* cp = gcodes + (size_t) ar * a.in + (size_t) b * 32;
            const int c0 = *reinterpret_cast<const int*>(cp + ao0), c1 = *reinterpret_cast<const int*>(cp + ao1);
            const int dot = nc_dp4a(w1, c1, nc_dp4a(w0, c0, 0));
            acc[r] += (float) dot * (ws * gscales[(size_t) ar * nb + b]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        acc[r] = v;
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (a.mode == 0 && r >= a.T) break;
        const int dst = dst0 + r;
        float v = acc[r];
        if (EPI == 1) v = relu2_d(v, a.clamp);
        if (EPI == 2) v = a.add[(size_t) dst * a.out + o] + v;
        a.y[(size_t) dst * a.out + o] = v;
    }
}

// The experts' decode GEMV, MXFP4 (QFN's MMVQ: several rows a warp for the loads in flight, aligned word loads):
// a warp RPW consecutive rows of one pick, 4 lanes a 32-block; each lane reads its 4 quant bytes and the block's
// e8m0 byte as aligned 32-bit words (funnel-shifted out of the 17-byte block), so the row's bytes come in as
// whole words instead of byte loads.  Same products and order as gemv_kernel: bit-identical output.
// Modes 1 / 2 only, one activation row an item; w_row and the bases 4-byte aligned (the launcher checks).
template <int EPI, int RPW>
__global__ void __launch_bounds__(32 * kGvWarps) gemv_mx_rows_kernel(const GemvArgs a) {
    extern __shared__ int8_t shq[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = (int) blockIdx.y, e = a.ids[i];
    const uint8_t* wb = a.tab ? a.tab[e] : a.w + (size_t) e * a.w_e;
    if (!wb) return;
    const int ar = a.mode == 1 ? i / a.k : i;
    const int nb = a.in / 32, sub = lane & 3;
    const int8_t* cbase;
    const float* sbase;
    if (a.fuse) {
        act_quant_d<kTypeMXFP4>(a.src + (size_t) ar * a.in, a.in, shq, (float*) (shq + (size_t) a.in));
        __syncthreads();
        cbase = shq;
        sbase = (const float*) (shq + (size_t) a.in);
    } else {
        cbase = a.codes + (size_t) ar * a.in;
        sbase = a.scales + (size_t) ar * nb;
    }
    const int o0 = ((int) blockIdx.x * kGvWarps + warp) * RPW;
    if (o0 >= a.out) return;
    const int nrow = min(RPW, a.out - o0);
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const float as = sbase[b];
        const int c0 = *reinterpret_cast<const int*>(cbase + (size_t) b * 32 + 4 * sub);
        const int c1 = *reinterpret_cast<const int*>(cbase + (size_t) b * 32 + 16 + 4 * sub);
        const size_t off = (size_t) b * 17, qo = off + 1 + 4 * sub;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrow) break;
            const uint8_t* row = wb + (size_t) (o0 + r) * a.w_row;
            uint32_t q4;
            if ((qo & ~(size_t) 3) + 8 > a.w_row && o0 + r == a.out - 1) {   // the matrix's last bytes: no over-read
                const uint8_t* qp = row + qo;
                q4 = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
            } else {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(row + (qo & ~(size_t) 3));
                q4 = __funnelshift_r(__ldg(wp), __ldg(wp + 1), (unsigned) (qo & 3) * 8);
            }
            const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(row + (off & ~(size_t) 3)));
            const float ws = e8m0_half_d((uint8_t) (sw >> ((off & 3) * 8)));
            const int2 v = fp4_lut(q4);
            acc[r] += (float) nc_dp4a(v.y, c1, nc_dp4a(v.x, c0, 0)) * (ws * as);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        acc[r] = v;
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrow) break;
        const int o = o0 + r;
        float v = acc[r];
        if (EPI == 1) v = relu2_d(v, a.clamp);
        if (EPI == 2) v = a.add[(size_t) i * a.out + o] + v;
        a.y[(size_t) i * a.out + o] = v;
    }
}

// a fused GEMV's shared memory: its activation rows' codes and scales
size_t fuse_gemv_shm(const GemvArgs& a) {
    if (!a.fuse) return 0;
    const size_t nq = a.mode == 0 ? (size_t) a.T : 1;
    return nq * (size_t) a.in + nq * ((size_t) a.in / 32) * sizeof(float);
}

template <int RPW>
void launch_mx_rows(int epi, const GemvArgs& a, unsigned items, cudaStream_t s) {
    const dim3 g((unsigned) ((a.out + kGvWarps * RPW - 1) / (kGvWarps * RPW)), items);
    const size_t shm = fuse_gemv_shm(a);
    if (epi == 0) gemv_mx_rows_kernel<0, RPW><<<g, 32 * kGvWarps, shm, s>>>(a);
    else if (epi == 1) gemv_mx_rows_kernel<1, RPW><<<g, 32 * kGvWarps, shm, s>>>(a);
    else gemv_mx_rows_kernel<2, RPW><<<g, 32 * kGvWarps, shm, s>>>(a);
}
int g_gv_stage = -1;   // NEMOCHONK_GV_STAGE (0: the per-row kernel; the bench sets it).  The old stage rule:
                       // it governs the decline path (the table's 0 cell) only - a table cell that names
                       // rows wins over it (kernels/mm_il_table.hpp, PLAN-nc-speed-mmvq)
template <uint32_t WT>
bool launch_stage(int epi, const GemvArgs& a, unsigned items, cudaStream_t s) {
    if (g_gv_stage < 0) {
        const char* e = std::getenv("NEMOCHONK_GV_STAGE");
        g_gv_stage = e ? std::atoi(e) : 1;
    }
    if (WT != kTypeMXFP4 || !g_gv_stage || a.mode == 0 || a.w_row % 4 || a.w_e % 4 ||
        (!a.tab && ((uintptr_t) a.w % 4)))
        return false;
    if (a.in <= 1024) launch_mx_rows<4>(epi, a, items, s);   // the up's short rows: 4 a warp
    else launch_mx_rows<2>(epi, a, items, s);                // the down's 2176-byte rows
    return true;
}

// The same for Q2_K rows: a lane a 32-bit word of the block's 64 code bytes.  A half block of 128 values is 32 bytes, a
// 2-bit plane j its values 32 j .. 32 j + 31 - so a word holds 4 values of each plane, under 4 activation scales and 4 of
// the 16 sub-blocks' 4-bit scales and minimums.
template <int EPI, int RPW>
__global__ void __launch_bounds__(32 * kGvWarps) gemv_q2k_rows_kernel(const GemvArgs a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o0 = ((int) blockIdx.x * kGvWarps + warp) * RPW;
    if (o0 >= a.out) return;
    const int i = (int) blockIdx.y, e = a.ids[i];
    const uint8_t* wb = a.tab ? a.tab[e] : a.w + (size_t) e * a.w_e;
    if (!wb) return;
    const int nrow = min(RPW, a.out - o0), ar = a.mode == 1 ? i / a.k : i, nw = a.in / 16;
    const int8_t* cbase = a.codes + (size_t) ar * a.in;
    const float* sbase = a.scales + (size_t) ar * (a.in / 32);
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.0f;
    for (int m = lane; m < nw; m += 32) {
        const int b = m >> 4, n = (m >> 3) & 1, c = m & 7;
        const int* cp = reinterpret_cast<const int*>(cbase + (size_t) b * 256 + n * 128 + c * 4);
        const float* sp = sbase + b * 8 + n * 4;
        int code[4], sum[4];
        float sa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) code[j] = cp[8 * j], sum[j] = nc_dp4a(0x01010101, code[j], 0), sa[j] = sp[j];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrow) break;
            const uint32_t* bp = reinterpret_cast<const uint32_t*>(wb + (size_t) (o0 + r) * a.w_row + (size_t) b * 84);
            const uint32_t s0 = __ldg(bp + 2 * n), s1 = __ldg(bp + 2 * n + 1), q = __ldg(bp + 4 + (m & 15)), dm = __ldg(bp + 20);
            const float d = f16_d((uint16_t) dm), dmin = f16_d((uint16_t) (dm >> 16));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t sb = ((j < 2 ? s0 : s1) >> (8 * (2 * (j & 1) + (c >> 2)))) & 255u;
                const int dot = nc_dp4a((int) ((q >> (2 * j)) & 0x03030303u), code[j], 0);
                acc[r] += sa[j] * (d * (float) (dot * (int) (sb & 15u)) - dmin * (float) (sum[j] * (int) (sb >> 4)));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0 && r < nrow)
            a.y[(size_t) i * a.out + o0 + r] = EPI == 1 ? relu2_d(v, a.clamp) : v;
    }
}

template <uint32_t WT, int R>
void launch_gemv_r(int epi, const GemvArgs& a, dim3 g, cudaStream_t s) {
    const size_t shm = fuse_gemv_shm(a);
    if (epi == 0) gemv_kernel<WT, 0, R><<<g, 32 * kGvWarps, shm, s>>>(a);
    else if (epi == 1) gemv_kernel<WT, 1, R><<<g, 32 * kGvWarps, shm, s>>>(a);
    else gemv_kernel<WT, 2, R><<<g, 32 * kGvWarps, shm, s>>>(a);
}
template <uint32_t WT>
void launch_gemv(int epi, const GemvArgs& a, unsigned items, cudaStream_t s) {
    // The card's table (kernels/mm_il_table.hpp, PLAN-nc-speed-mmvq; QFN's native_mmvq_il's call shape,
    // native_mmvq.cu:3530-3567): the rows a warp the table names win.  The experts run one activation row
    // an item, so their lookup's row count is 1 and their cell is the output rows a warp (gemv_mx_rows_
    // kernel's RPW: 2 / 4, or 1 the per-row kernel); the dense Q8_0's is the token count and its cell the
    // activation rows (gemv_kernel's R: 1 / 4 / 8, guarded to cover them - mm_il_table.hpp's rows_valid).
    // 0 - no table, the switch off (unset, the rc2 default, or NEMOCHONK_MMVQ_IL=0), or a cell no kernel of
    // the type takes - the old dispatch below runs
    // bit for bit (QFN's decline-to-native_mmvq shape, native_mmvq.cu:3532-3535).  Every cell is bitwise
    // these kernels' output whatever it says (docs/MMVQ_IL_TABLE.md:6-8's rule).
    constexpr int tt = WT == kTypeMXFP4 ? kernels::il_table::kTypeMXFP4
                      : WT == kTypeQ8_0 ? kernels::il_table::kTypeQ8_0
                                        : 0;   // the other experts' types have no table: gemv_rows declines
    const int r = kernels::il_table::gemv_rows(il_cc(), tt, a.mode != 0 ? 1 : (int) a.T, a.out);
    if (WT == kTypeMXFP4 && (r == 2 || r == 4)) {   // the MXFP4 experts' rows kernel (a Q8_0 cell of 4 is
                                                     // gemv_kernel's R, not the rows kernel's RPW)
        if (a.mode != 0 && a.w_row % 4 == 0 && a.w_e % 4 == 0 && (a.tab || ((uintptr_t) a.w % 4) == 0)) {
            if (r == 2) launch_mx_rows<2>(epi, a, items, s);
            else launch_mx_rows<4>(epi, a, items, s);
            return;
        }
        // the matrix's bytes unaligned: the per-row kernel - the stage kernel's own fall-through (:1148-1150)
    } else if (r != 0 && (a.mode == 0 || r == 1)) {
        // The per-row kernel at the table's R.  The experts' mode takes R = 1 only: one activation row an
        // item, and gemv_kernel's R > 1 reads the activation rows past the item's (ar = r0 + r, :1043-1047)
        // and writes the slots past it (dst = dst0 + r, :1061-1065) - a Q8_0 cell of 4 / 8 is the dense
        // GEMV's activation rows, so an expert call with such a cell declines to the old dispatch below (its
        // R = 1 an item's own), as a cell no kernel takes does.
        const dim3 g((unsigned) ((a.out + kGvWarps - 1) / kGvWarps), items);
        if (r == 1) launch_gemv_r<WT, 1>(epi, a, g, s);
        else if (r == 4) launch_gemv_r<WT, 4>(epi, a, g, s);
        else launch_gemv_r<WT, kGvRows>(epi, a, g, s);   // 8: the dense Q8_0's rows, guarded to cover a.T
        return;
    }
    if (launch_stage<WT>(epi, a, items, s)) return;
    const dim3 g((unsigned) ((a.out + kGvWarps - 1) / kGvWarps), items);
    if (a.mode != 0 || a.T <= 1) launch_gemv_r<WT, 1>(epi, a, g, s);
    else if (a.T <= 2) launch_gemv_r<WT, 2>(epi, a, g, s);
    else if (a.T <= 4) launch_gemv_r<WT, 4>(epi, a, g, s);
    else launch_gemv_r<WT, kGvRows>(epi, a, g, s);
}

// a decode step's experts, a type a side; false: no per-pick kernel for the type
bool items_type(uint32_t t, size_t in, size_t row) {
    return t == kTypeMXFP4 || t == kTypeQ8_0 || (t == kTypeQ2_K && in % 512 == 0 && row % 4 == 0);
}
// ... or llama.cpp's vector products (moe_pick.hpp), which take every other quantised type
bool pick_type(uint32_t t, size_t in) { return pick_wide() && pick_hooks().type && pick_hooks().type(t, (int) in); }
bool launch_items(uint32_t wt, int epi, const GemvArgs& a, unsigned items, cudaStream_t s) {
    if (!items_type(wt, (size_t) a.in, a.w_row)) return false;
    if (wt == kTypeMXFP4) launch_gemv<kTypeMXFP4>(epi, a, items, s);
    else if (wt == kTypeQ8_0) launch_gemv<kTypeQ8_0>(epi, a, items, s);
    else {
        const dim3 g((unsigned) ((a.out + kGvWarps * 2 - 1) / (kGvWarps * 2)), items);
        if (epi == 1) gemv_q2k_rows_kernel<1, 2><<<g, 32 * kGvWarps, 0, s>>>(a);
        else gemv_q2k_rows_kernel<0, 2><<<g, 32 * kGvWarps, 0, s>>>(a);
    }
    return true;
}

// the F32 rows (the router's gate) for a decode step: a warp a row, float4 loads, f32 sums
template <int R>
__global__ void __launch_bounds__(32 * kGvWarps) gemv_f32_kernel(const DenseArgs a, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = (int) blockIdx.x * kGvWarps + warp;
    if (o >= a.out) return;
    const float* wr = reinterpret_cast<const float*>(a.w + (size_t) o * a.w_row);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int n4 = a.in / 4;
    for (int c = lane; c < n4; c += 32) {
        const float4 w = reinterpret_cast<const float4*>(wr)[c];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= T) break;
            const float4 x = reinterpret_cast<const float4*>(a.x + (size_t) r * a.in)[c];
            acc[r] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        acc[r] = v;
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= T) break;
        a.y[(size_t) r * a.out + o] = acc[r];   // the router's gate is EPI 0
    }
}

// the F32 dense rows (the router's gate) tiled: 128 outputs x 16 tokens a block, 32-wide k slabs of W and x in
// shared, each thread one output's double sums in ascending k - dense_kernel<F32>'s order, the same bits
template <int EPI, int TR>
__global__ void __launch_bounds__(kTO) tile_f32_kernel(const DenseArgs a, int T) {
    __shared__ float ws[kTO][33];   // f32 (the G2 KL gate is the bar; FP64 is 1/32 rate on a T4)
    __shared__ float xs[TR][32];
    const int tid = threadIdx.x;
    const int o0 = (int) blockIdx.x * kTO, t0 = (int) blockIdx.y * TR, o = o0 + tid;
    float acc[TR];
#pragma unroll
    for (int r = 0; r < TR; ++r) acc[r] = 0.0f;
    for (int k0 = 0; k0 < a.in; k0 += 32) {
        const int kn = a.in - k0 < 32 ? a.in - k0 : 32;
        __syncthreads();
        for (int e = tid; e < kTO * 32; e += kTO) {
            const int oo = e / 32, kk = e % 32;
            ws[oo][kk] = (o0 + oo < a.out && kk < kn)
                             ? reinterpret_cast<const float*>(a.w + (size_t) (o0 + oo) * a.w_row)[k0 + kk]
                             : 0.0f;
        }
        for (int e = tid; e < TR * 32; e += kTO) {
            const int rr = e / 32, kk = e % 32;
            xs[rr][kk] = (t0 + rr < T && kk < kn) ? a.x[(size_t) (t0 + rr) * a.in + k0 + kk] : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < kn; ++kk) {
            const float w = ws[tid][kk];
#pragma unroll
            for (int r = 0; r < TR; ++r) acc[r] += w * xs[r][kk];
        }
    }
    if (o >= a.out) return;
#pragma unroll
    for (int r = 0; r < TR; ++r) {
        if (t0 + r >= T) break;
        float v = (float) acc[r];
        if (EPI == 1) v = relu2_d(v, a.clamp);
        if (EPI == 2) v = a.add[(size_t) (t0 + r) * a.out + o] + v;
        a.y[(size_t) (t0 + r) * a.out + o] = v;
    }
}

template <uint32_t WT>
void launch_tile(int epi, const TileArgs& a, dim3 grid, cudaStream_t s) {
    if (epi == 0) tile_kernel<WT, 0><<<grid, kTO, 0, s>>>(a);
    else if (epi == 1) tile_kernel<WT, 1><<<grid, kTO, 0, s>>>(a);
    else tile_kernel<WT, 2><<<grid, kTO, 0, s>>>(a);
}

void launch_dense(uint32_t wt, int epi, const DenseArgs& a, size_t T, cudaStream_t s) {
    if (T > (size_t) kGvRows && T <= 8 * (size_t) kGvRows && (wt == kTypeF32 || wt == kTypeQ8_0)) {
        // more rows than one GEMV takes: a few of them, still far under the tiled form's time
        for (size_t i = 0; i < T; i += kGvRows) {
            DenseArgs p = a;
            p.x += i * (size_t) a.in, p.y += i * (size_t) a.out;
            if (p.add) p.add += i * (size_t) a.out;
            launch_dense(wt, epi, p, std::min(T - i, (size_t) kGvRows), s);
        }
        return;
    }
    if (T <= 8 * (size_t) kGvRows && !items_type(wt, (size_t) a.in, a.w_row) && pick_type(wt, (size_t) a.in)) {
        if (QuantScratch* q = quant_scratch(pick_bytes(T * (size_t) a.in))) {
            pick_hooks().quant(a.x, q->codes, T * (size_t) a.in, s);
            PickArgs p;
            p.w = a.w, p.w_row = a.w_row, p.xq = q->codes, p.in = a.in, p.out = a.out, p.y = a.y, p.add = a.add, p.clamp = a.clamp;
            pick_hooks().run(wt, epi, p, (int) T, s);
            return;
        }
    }
    if (wt == kTypeF32 && epi == 0 && T <= (size_t) kGvRows && a.in % 4 == 0 && a.w_row % 16 == 0 &&
        ((uintptr_t) a.w & 15) == 0 && ((uintptr_t) a.x & 15) == 0) {
        const dim3 g((unsigned) ((a.out + kGvWarps - 1) / kGvWarps));
        if (T <= 1) gemv_f32_kernel<1><<<g, 32 * kGvWarps, 0, s>>>(a, (int) T);
        else if (T <= 4) gemv_f32_kernel<4><<<g, 32 * kGvWarps, 0, s>>>(a, (int) T);
        else gemv_f32_kernel<kGvRows><<<g, 32 * kGvWarps, 0, s>>>(a, (int) T);
        return;
    }
    if (wt == kTypeQ8_0 && a.in % 32 == 0 && T <= (size_t) kGvRows && a.w_row % 2 == 0 && ((uintptr_t) a.w & 1) == 0) {
        if (kernels::fuse_quant_on()) {
            const size_t shm = (size_t) T * a.in + (size_t) T * ((size_t) a.in / 32) * sizeof(float);
            if (shm <= kernels::kFuseShmMax) {
                const GemvArgs ga{a.w,
                                  nullptr,
                                  a.w_row,
                                  0,
                                  a.in,
                                  a.out,
                                  nullptr,
                                  nullptr,
                                  0,
                                  (int) T,
                                  0,
                                  nullptr,
                                  a.y,
                                  a.add,
                                  a.clamp,
                                  a.x,
                                  1};
                launch_gemv<kTypeQ8_0>(epi, ga, 1u, s);
                return;
            }
        }
        if (QuantScratch* q = quant_rows(a.x, T, (size_t) a.in, s)) {
            const GemvArgs ga{a.w, nullptr, a.w_row, 0, a.in, a.out, q->codes, q->d, 0, (int) T, 0, nullptr,
                              a.y, a.add, a.clamp};
            launch_gemv<kTypeQ8_0>(epi, ga, 1u, s);
            return;
        }
    }
    if (wt == kTypeF32) {
        const unsigned gx = (unsigned) ((a.out + kTO - 1) / kTO);
        if (T >= 16) {
            const dim3 g(gx, (unsigned) ((T + 15) / 16));
            if (epi == 0) tile_f32_kernel<0, 16><<<g, kTO, 0, s>>>(a, (int) T);
            else if (epi == 1) tile_f32_kernel<1, 16><<<g, kTO, 0, s>>>(a, (int) T);
            else tile_f32_kernel<2, 16><<<g, kTO, 0, s>>>(a, (int) T);
        } else {
            const dim3 g(gx, (unsigned) T);
            if (epi == 0) tile_f32_kernel<0, 1><<<g, kTO, 0, s>>>(a, (int) T);
            else if (epi == 1) tile_f32_kernel<1, 1><<<g, kTO, 0, s>>>(a, (int) T);
            else tile_f32_kernel<2, 1><<<g, kTO, 0, s>>>(a, (int) T);
        }
        return;
    }
    if (wt == kTypeQ8_0 && a.in % 32 == 0) {
        if (QuantScratch* q = quant_rows(a.x, T, (size_t) a.in, s)) {
            TileArgs ta{a.w, nullptr, a.w_row, 0, a.in, a.out, q->codes, q->d, 0, (int) T, 0, nullptr, nullptr,
                        nullptr, a.y, a.add, a.clamp};
            launch_tile<kTypeQ8_0>(epi, ta,
                                   dim3(1u, (unsigned) ((a.out + kTO - 1) / kTO), (unsigned) ((T + kIT - 1) / kIT)), s);
            return;
        }
    }
    const bool q8k = act_q8_K_d(wt);
    const size_t sh = wt == kTypeQ8_0 ? (size_t)a.in + (size_t)(a.in / 32) * 4
                                       : q8k ? (size_t)a.in + (size_t)(a.in / 256) * 4
                                             : 0;
    const unsigned grid = (unsigned)T, thr = (unsigned) moe_shape().threads;   // N0.11: the load-time shape
    if (wt == kTypeF32) {
        if (epi == 0) dense_kernel<kTypeF32, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeF32, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeF32, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeF16) {
        if (epi == 0) dense_kernel<kTypeF16, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeF16, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeF16, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeBF16) {
        if (epi == 0) dense_kernel<kTypeBF16, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeBF16, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeBF16, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeQ8_0) {
        if (epi == 0) dense_kernel<kTypeQ8_0, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeQ8_0, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeQ8_0, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeQ3_K) {
        if (epi == 0) dense_kernel<kTypeQ3_K, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeQ3_K, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeQ3_K, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeIQ4_XS) {
        if (epi == 0) dense_kernel<kTypeIQ4_XS, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeIQ4_XS, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeIQ4_XS, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeQ4_K) {
        if (epi == 0) dense_kernel<kTypeQ4_K, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeQ4_K, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeQ4_K, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeQ5_K) {
        if (epi == 0) dense_kernel<kTypeQ5_K, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeQ5_K, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeQ5_K, 2><<<grid, thr, sh, s>>>(a);
    } else if (wt == kTypeQ6_K) {
        if (epi == 0) dense_kernel<kTypeQ6_K, 0><<<grid, thr, sh, s>>>(a);
        else if (epi == 1) dense_kernel<kTypeQ6_K, 1><<<grid, thr, sh, s>>>(a);
        else dense_kernel<kTypeQ6_K, 2><<<grid, thr, sh, s>>>(a);
    } else {
        throw std::runtime_error("nemochonk moe: dense weight type " + std::to_string(wt));
    }
}

// the grouped experts' launch: the up type picks the kernel's TU, the down type its TD; the grid's
// second dimension is N0.11's item split (the kernel slices the expert's work list by gridDim.y)
template <uint32_t TU>
void launch_expert_down(uint32_t td, const ExpertArgs& ea, unsigned nexp, size_t sh, cudaStream_t s) {
    const unsigned thr = (unsigned) moe_shape().threads;
    const dim3 grid(nexp, (unsigned) moe_shape().isplit);
    if (td == kTypeMXFP4) expert_kernel<TU, kTypeMXFP4><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ3_S) expert_kernel<TU, kTypeIQ3_S><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeQ2_K) expert_kernel<TU, kTypeQ2_K><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ2_XXS) expert_kernel<TU, kTypeIQ2_XXS><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ2_XS) expert_kernel<TU, kTypeIQ2_XS><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ3_XXS) expert_kernel<TU, kTypeIQ3_XXS><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ1_S) expert_kernel<TU, kTypeIQ1_S><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ2_S) expert_kernel<TU, kTypeIQ2_S><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeQ3_K) expert_kernel<TU, kTypeQ3_K><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeIQ4_XS) expert_kernel<TU, kTypeIQ4_XS><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeQ4_K) expert_kernel<TU, kTypeQ4_K><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeQ5_K) expert_kernel<TU, kTypeQ5_K><<<grid, thr, sh, s>>>(ea);
    else if (td == kTypeQ6_K) expert_kernel<TU, kTypeQ6_K><<<grid, thr, sh, s>>>(ea);
    else expert_kernel<TU, kTypeQ8_0><<<grid, thr, sh, s>>>(ea);
}

}  // namespace

// a decode step's experts read their picks straight from ids: no work list
bool moe_gpu_direct(const Buffers& B, const Layer& L, size_t T) {
    const size_t lat = L.p.latent, fexp = L.p.ffn;
    const bool iu = items_type(L.t_up, lat, row_bytes(L.t_up, lat)), id = items_type(L.t_down, fexp, row_bytes(L.t_down, fexp));
    if ((uintptr_t) B.down % 4 || (uintptr_t) B.up % 4 || !(iu || pick_type(L.t_up, lat)) || !(id || pick_type(L.t_down, fexp)))
        return false;
    auto tiled = [](uint32_t t) { return t == kTypeMXFP4 || t == kTypeQ8_0; };   // (the others' work list is far slower)
    const bool t2 = tiled(L.t_up) && tiled(L.t_down);
    if (!pick_wide()) return t2 && T * L.p.top_k <= 64;
    return T * L.p.top_k <= (t2 ? kGvItems : kPickItems);
}

void moe_gpu_route(const Buffers& B, const Layer& L, size_t T, cudaStream_t s) {
    const size_t ne = L.p.experts, k = L.p.top_k, dim = L.p.dim;
    // 1. the router's logits: gate_inp (F32 / F16 / BF16 / Q8_0) on the shortcut read
    launch_dense(L.t_gate, 0, {B.gate, row_bytes(L.t_gate, dim), (int)dim, (int)ne, B.routed_in, B.logits, nullptr,
                               0.0f},
                 T, s);
    // 2. the router
    const RouterArgs ra{B.logits, B.bias, B.probs, B.sel, B.ids, B.weights, (int)ne, (int)k, L.p.routed_scale,
                        L.p.bias_in_score_space ? 1 : 0, L.p.renorm ? 1 : 0};
    router_kernel<<<(unsigned)T, (unsigned) moe_shape().threads, (size_t)ne, s>>>(ra);
}

void moe_gpu_front(const Buffers& B, const Layer& L, size_t T, cudaStream_t s) {
    const size_t ne = L.p.experts, k = L.p.top_k, dim = L.p.dim, lat = L.p.latent, fexp = L.p.ffn;
    if (T == 0 || ne == 0 || k == 0 || k > 16 || k > ne || dim == 0 || lat == 0 || fexp == 0)
        throw std::runtime_error("nemochonk moe: empty or past-the-kernel geometry");
    if (dim % 32 || lat % 32 || fexp % 32)
        throw std::runtime_error("nemochonk moe: the contractions must be multiples of 32");
    if (!type_supported(L.t_gate) || !type_supported(L.t_lat_down) || !type_supported(L.t_lat_up) ||
        !type_supported(L.t_sh_up) || !type_supported(L.t_sh_down))
        throw std::runtime_error("nemochonk moe: unsupported dense weight type");
    if ((act_q8_K_d(L.t_gate) || act_q8_K_d(L.t_lat_down) || act_q8_K_d(L.t_sh_up)) && dim % 256 ||
        (act_q8_K_d(L.t_sh_down) && fexp % 256) || (act_q8_K_d(L.t_lat_up) && lat % 256))
        throw std::runtime_error("nemochonk moe: the Q8_K types (Q2_K / Q3_K / IQ3_S / IQ3_XXS / IQ2_XXS / "
                                 "IQ2_XS / IQ2_S / IQ1_S / IQ4_XS / Q4_K / Q5_K / Q6_K) need their contraction "
                                 "a multiple of 256");
    moe_gpu_route(B, L, T, s);
    // 3. the latent down
    launch_dense(L.t_lat_down, 0,
                 {B.lat_down, row_bytes(L.t_lat_down, dim), (int)dim, (int)lat, B.routed_in, B.latent, nullptr,
                  0.0f},
                 T, s);
    // 4. the experts' work list
    if (moe_gpu_direct(B, L, T)) return;
    const GroupArgs ga{B.ids, B.counts, B.offsets, B.items_t, B.items_j, (int)T, (int)k, (int)ne};
    group_kernel<<<1, (unsigned) moe_shape().threads, ne * 4, s>>>(ga);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk moe launch: ") + cudaGetErrorString(err));
}

void moe_gpu_experts(const Buffers& B, const Layer& L, size_t T, cudaStream_t s, const uint8_t* const* up_tab,
                     const uint8_t* const* down_tab) {
    (void) T;
    const size_t ne = L.p.experts, k = L.p.top_k, lat = L.p.latent, fexp = L.p.ffn;
    const bool up_ok = L.t_up == kTypeMXFP4 || L.t_up == kTypeIQ3_S || L.t_up == kTypeQ8_0 || L.t_up == kTypeQ2_K ||
                       L.t_up == kTypeIQ2_XXS || L.t_up == kTypeIQ2_XS || L.t_up == kTypeIQ3_XXS ||
                       L.t_up == kTypeIQ1_S || L.t_up == kTypeIQ2_S || L.t_up == kTypeQ3_K ||
                       L.t_up == kTypeIQ4_XS || L.t_up == kTypeQ4_K || L.t_up == kTypeQ5_K ||
                       L.t_up == kTypeQ6_K;
    const bool down_ok =
        L.t_down == kTypeMXFP4 || L.t_down == kTypeIQ3_S || L.t_down == kTypeQ8_0 || L.t_down == kTypeQ2_K ||
        L.t_down == kTypeIQ2_XXS || L.t_down == kTypeIQ2_XS || L.t_down == kTypeIQ3_XXS ||
        L.t_down == kTypeIQ1_S || L.t_down == kTypeIQ2_S || L.t_down == kTypeQ3_K ||
        L.t_down == kTypeIQ4_XS || L.t_down == kTypeQ4_K || L.t_down == kTypeQ5_K ||
        L.t_down == kTypeQ6_K;
    if (!up_ok || !down_ok)
        throw std::runtime_error("nemochonk moe: F32 / BF16 experts are the CPU core's (no published file)");
    if ((act_q8_K_d(L.t_up) && lat % 256) || (act_q8_K_d(L.t_down) && fexp % 256))
        throw std::runtime_error("nemochonk moe: the Q8_K types (Q2_K / Q3_K / IQ3_S / IQ3_XXS / IQ2_XXS / "
                                 "IQ2_XS / IQ2_S / IQ1_S / IQ4_XS / Q4_K / Q5_K / Q6_K) need their contraction "
                                 "a multiple of 256");

    // 5. the grouped experts: the tiled form for the MXFP4 / Q8_0 experts (the latent quantised once a token,
    // the up's activations once a pick), expert_kernel for the rest
    auto tiled = [](uint32_t t) { return t == kTypeMXFP4 || t == kTypeQ8_0; };
    const bool aligned = down_tab || ((uintptr_t) B.down % 4 == 0 && (uintptr_t) B.up % 4 == 0);
    if (moe_gpu_direct(B, L, T)) {   // a decode step: the picks straight from ids
        // fused: the two GEMVs round their own activation row (not the Q2_K rows' kernel)
        auto fits = [](size_t n) { return n + n / 32 * sizeof(float) <= kernels::kFuseShmMax; };
        const bool fused = kernels::fuse_quant_on() && tiled(L.t_up) && tiled(L.t_down) && fits(lat) && fits(fexp);
        const bool pu = !items_type(L.t_up, lat, row_bytes(L.t_up, lat)), pd = !items_type(L.t_down, fexp, row_bytes(L.t_down, fexp));
        QuantScratch* ql = fused ? nullptr : pu ? quant_scratch(pick_bytes(T * lat)) : quant_rows(B.latent, T, lat, s);
        QuantScratch* qa = ql ? quant_scratch2(pd ? pick_bytes(T * k * fexp) : T * k * fexp) : nullptr;
        if (!fused && !qa) throw std::runtime_error("nemochonk moe: no room for a step's activations");
        {
            const GemvArgs gu{B.up, up_tab, row_bytes(L.t_up, lat), (size_t) fexp * row_bytes(L.t_up, lat), (int) lat,
                              (int) fexp, fused ? nullptr : ql->codes, fused ? nullptr : ql->d, 1, (int) T, (int) k,
                              B.ids, B.a, nullptr, L.p.clamp, B.latent, fused ? 1 : 0};
            if (pu) {
                pick_hooks().quant(B.latent, ql->codes, T * lat, s);
                PickArgs p;
                p.w = gu.w, p.tab = up_tab, p.ids = B.ids, p.w_row = gu.w_row, p.w_e = gu.w_e, p.xq = ql->codes, p.per_x = (int) k;
                p.in = gu.in, p.out = gu.out, p.y = B.a, p.clamp = L.p.clamp;
                pick_hooks().run(L.t_up, 1, p, (int) (T * k), s);
            } else {
                launch_items(L.t_up, 1, gu, (unsigned) (T * k), s);
            }
            if (pd) {
                pick_hooks().quant(B.a, qa->codes, T * k * fexp, s);
                PickArgs p;
                p.w = B.down, p.tab = down_tab, p.ids = B.ids, p.w_row = row_bytes(L.t_down, fexp), p.w_e = (size_t) lat * p.w_row;
                p.xq = qa->codes, p.in = (int) fexp, p.out = (int) lat, p.y = B.slots;
                pick_hooks().run(L.t_down, 0, p, (int) (T * k), s);
                return;
            }
            if (!fused) {
                const size_t nblocks = T * k * fexp / 32;
                quant_rows_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>(B.a, qa->codes, qa->d, nblocks);
            }
            const GemvArgs gd{B.down, down_tab, row_bytes(L.t_down, fexp), (size_t) lat * row_bytes(L.t_down, fexp),
                              (int) fexp, (int) lat, fused ? nullptr : qa->codes, fused ? nullptr : qa->d, 2, (int) T,
                              (int) k, B.ids, B.slots, nullptr, 0.0f, B.a, fused ? 1 : 0};
            launch_items(L.t_down, 0, gd, (unsigned) (T * k), s);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("nemochonk moe launch: ") + cudaGetErrorString(err));
            return;
        }
    }
    if (tiled(L.t_up) && tiled(L.t_down)) {
        QuantScratch* ql = quant_rows(B.latent, T, lat, s);
        if (ql) {
            const TileArgs tu{B.up, up_tab, row_bytes(L.t_up, lat), (size_t) fexp * row_bytes(L.t_up, lat), (int) lat,
                              (int) fexp, ql->codes, ql->d, 1, (int) T, (int) k, B.offsets, B.items_t, B.items_j,
                              B.a, nullptr, L.p.clamp};
            const dim3 gu((unsigned) ne, (unsigned) ((fexp + kTO - 1) / kTO), 1u);
            if (L.t_up == kTypeMXFP4) launch_tile<kTypeMXFP4>(1, tu, gu, s);
            else launch_tile<kTypeQ8_0>(1, tu, gu, s);
            // the picks' activations (a lane pick's row is quantised too and never read), in the scratch booked for them
            QuantScratch* qa = quant_scratch2(T * k * fexp);
            if (qa) {
                const size_t nblocks = T * k * fexp / 32;
                quant_rows_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>(B.a, qa->codes, qa->d, nblocks);
                const TileArgs td{B.down, down_tab, row_bytes(L.t_down, fexp), (size_t) lat * row_bytes(L.t_down, fexp),
                                  (int) fexp, (int) lat, qa->codes, qa->d, 2, (int) T, (int) k, B.offsets, B.items_t,
                                  B.items_j, B.slots, nullptr, 0.0f};
                const dim3 gd((unsigned) ne, (unsigned) ((lat + kTO - 1) / kTO), 1u);
                if (L.t_down == kTypeMXFP4) launch_tile<kTypeMXFP4>(0, td, gd, s);
                else launch_tile<kTypeQ8_0>(0, td, gd, s);
                const cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess)
                    throw std::runtime_error(std::string("nemochonk moe launch: ") + cudaGetErrorString(err));
                return;
            }
        }
    }
    const ExpertArgs ea{B.up, B.down, (size_t)fexp * row_bytes(L.t_up, lat), (size_t)lat * row_bytes(L.t_down, fexp),
                        B.latent, B.counts, B.offsets, B.items_t, B.items_j, B.a, B.slots, (int)lat, (int)fexp,
                        (int)k, L.p.clamp, up_tab, down_tab};
    const size_t sh_exp = (size_t)lat + (lat / 32) * 4 + (size_t)fexp * 4 + fexp + (fexp / 32) * 4;
    const unsigned nexp = (unsigned)ne;
    if (L.t_up == kTypeMXFP4) launch_expert_down<kTypeMXFP4>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ3_S) launch_expert_down<kTypeIQ3_S>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeQ2_K) launch_expert_down<kTypeQ2_K>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ2_XXS) launch_expert_down<kTypeIQ2_XXS>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ2_XS) launch_expert_down<kTypeIQ2_XS>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ3_XXS) launch_expert_down<kTypeIQ3_XXS>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ1_S) launch_expert_down<kTypeIQ1_S>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ2_S) launch_expert_down<kTypeIQ2_S>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeQ3_K) launch_expert_down<kTypeQ3_K>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeIQ4_XS) launch_expert_down<kTypeIQ4_XS>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeQ4_K) launch_expert_down<kTypeQ4_K>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeQ5_K) launch_expert_down<kTypeQ5_K>(L.t_down, ea, nexp, sh_exp, s);
    else if (L.t_up == kTypeQ6_K) launch_expert_down<kTypeQ6_K>(L.t_down, ea, nexp, sh_exp, s);
    else launch_expert_down<kTypeQ8_0>(L.t_down, ea, nexp, sh_exp, s);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk moe launch: ") + cudaGetErrorString(err));
}

void moe_gpu_back(const Buffers& B, const Layer& L, size_t T, cudaStream_t s) {
    const size_t k = L.p.top_k, dim = L.p.dim, lat = L.p.latent, fexp = L.p.ffn;
    // 6. the weighted slots and the routed norm
    const AccNormArgs an{B.slots, B.weights, B.routed_norm, B.acc, B.routed, (int)lat, (int)k, L.p.eps};
    acc_norm_kernel<<<(unsigned)T, (unsigned) moe_shape().threads, (size_t)lat * 4, s>>>(an);
    // 7. the shared expert on the FFN input: up with the relu^2 clamp, then down
    launch_dense(L.t_sh_up, 1,
                 {B.sh_up, row_bytes(L.t_sh_up, dim), (int)dim, (int)fexp, B.x, B.shared_inter, nullptr,
                  L.p.clamp},
                 T, s);
    launch_dense(L.t_sh_down, 0,
                 {B.sh_down, row_bytes(L.t_sh_down, fexp), (int)fexp, (int)dim, B.shared_inter, B.shared, nullptr,
                  0.0f},
                 T, s);
    // 8. y = shared + latent_up . routed
    launch_dense(L.t_lat_up, 2,
                 {B.lat_up, row_bytes(L.t_lat_up, lat), (int)lat, (int)dim, B.routed, B.y, B.shared, 0.0f}, T, s);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("nemochonk moe launch: ") + cudaGetErrorString(err));
}

bool moe_gpu_expert_types(uint32_t t_up, uint32_t t_down) {
    auto ok = [](uint32_t t) {
        return t == kTypeMXFP4 || t == kTypeIQ3_S || t == kTypeQ8_0 || t == kTypeQ2_K || t == kTypeIQ2_XXS ||
               t == kTypeIQ2_XS || t == kTypeIQ3_XXS || t == kTypeIQ1_S || t == kTypeIQ2_S || t == kTypeQ3_K ||
               t == kTypeIQ4_XS || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K;
    };
    return ok(t_up) && ok(t_down);
}

void moe_gpu_run(const Buffers& B, const Layer& L, size_t T, cudaStream_t s) {
    moe_gpu_front(B, L, T, s);
    moe_gpu_experts(B, L, T, s, nullptr, nullptr);
    moe_gpu_back(B, L, T, s);
}

size_t moe_gpu_scratch_bytes(size_t n_in, size_t n_items) {
    return n_in + n_in / 32 * sizeof(float) + n_items + n_items / 32 * sizeof(float);
}
bool moe_gpu_scratch_reserve(size_t n_in, size_t n_items) {
    return (n_in == 0 || quant_scratch(n_in)) && (n_items == 0 || quant_scratch2(n_items));
}

}  // namespace nemochonk::moe
