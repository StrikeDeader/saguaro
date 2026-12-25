// include/saguaro/kernels/glimmer_linear_body.inc - the linear layers' computation in ONE body, shared by the
// CPU backend (src/kernels/cpu/glimmer_linear.cpp) and the CUDA / HIP kernels
// (src/kernels/cuda/glimmer_linear.cu), and by the head's backends (models/glimmer/kernels/head_cpu.cpp,
// head.cu): every function here is portable C++, and GLM_LINEAR_DEVICE makes it host + device under
// nvcc / hipcc (the CUDA / HIP backend's embd_norm runs the same dequant and norm on the HOST, which is
// why the host half is here) and a plain inline under g++.  A block's decode, a GEMV row's dot, the
// head's epilogue and an element's op order are therefore the same on every backend; only the loop and
// reduction structure around them is per backend.  (The macro is named apart from the frozen
// family-local copy's own GL_DEVICE, so the two bodies can never collide in one translation unit.)
//
// Included exactly once per translation unit, after glimmer_linear.hpp.  Not a header on its own.
//
// The body moved here from models/glimmer/kernels/linear_body.inc (GL0.4 as delivered) with the five
// shared rows; the family-local version it moved from is frozen verbatim at
// src/kernels/glimmer_linear_local_ref.hpp, and src/kernels/glimmer_linear_parity.cpp holds the two to
// each other bitwise.
//
// The block decodes and the q8_1 quantise's warp butterfly are transcribed from ggml/src/ggml-quants.c at
// the pinned llama.cpp 3cf03257 (MIT License, Copyright (c) 2023-2026 The ggml authors) - the same source
// include/saguaro/artifact/dequant.hpp transcribes and src/kernels/cuda/dequant_bf16.cu carries this notice
// for; that header is host-only (std::vector), so a kernel cannot reuse it. models/glimmer's
// tests/linear_test.cpp checks this body's decodes against maya's on random blocks of every accepted type
// rather than trusting the copy.  The IQ2 / IQ3 decodes (nc-gl-quant-types) read the codebook grids from
// saguaro/kernels/glimmer_iq_grids.h - verbatim copies of third_party/ggml/ggml-common.h's tables, generated
// by tools/glimmer/gen_iq_grids.py.  The fp16 conversions come from saguaro/kernels/f16_bits.hpp, whose bits are
// checked against numpy's float16, rather than cuda_fp16.h - so one source serves nvcc and hipcc alike,
// and a q8_1 block's bits are the registry kernel's bits.
//
// The op order mirrors tools/glimmer/ref.py: a GEMV row accumulates f32 products in the head chain's
// accumulator (GL_ACC, double by default) and rounds once to f32, and a norm is a double sum of f32
// squares with an f32 mean and scale.

#include "saguaro/kernels/msvc_builtins.hpp"
#include "saguaro/kernels/f16_bits.hpp"

#include "saguaro/kernels/bf16_bits.hpp"
#include "saguaro/kernels/glimmer_iq_grids.h"

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define GLM_LINEAR_DEVICE __host__ __device__ __forceinline__
#else
#define GLM_LINEAR_DEVICE static inline
#endif

// The head chain's accumulator - a GEMV row's dot (dot_f32_act / dot_q81_act) and the epilogue's
// tanh (gl_tanh, via head_epilogue).  double on every build this tree ships: the CPU backend's
// arithmetic is the reference the goldens are held to, and the default instantiation below is
// today's bits bit for bit.  A build without a usable double (Metal / MSL) picks its own - float
// today, Kahan later - by defining GLIMMER_ACC before this include; a float build is held to the
// goldens' 1e-5 bar by head_fixture_test's float case.  Nothing in the head chain hard-codes
// double: the dots and the epilogue are parameterised on GL_ACC.
#ifndef GLIMMER_ACC
#define GLIMMER_ACC double
#endif

namespace maya::kernels {
namespace detail {

/// The head chain's accumulator type (the file note's GLIMMER_ACC - double unless the build says otherwise).
using GL_ACC = GLIMMER_ACC;

// ---- q8_1.  Layout is llama.cpp's and maya::kernels::native_mmvq's Q81Block: the fp16 scale, then the
// fp16 warp sum of the original floats, then the int8 codes - 36 bytes.
struct Q81Block {
    uint16_t d;    ///< fp16 bits of the block scale
    uint16_t sum;  ///< fp16 bits of the clamped warp sum
    int8_t qs[32];
};

GLM_LINEAR_DEVICE float q81_d(const Q81Block* b) { return maya::kernels::f32_from_f16(b->d); }

GLM_LINEAR_DEVICE float q81_sum(const Q81Block* b) { return maya::kernels::f32_from_f16(b->sum); }

GLM_LINEAR_DEVICE float clamp_fp16(float v) { return fmaxf(-65504.0f, fminf(65504.0f, v)); }

// The warp butterfly's add order, exactly: __shfl_xor_sync at 16, 8, 4, 2, 1 over 32 lanes, every lane
// reading the previous round's values.  Every lane lands on the same bits, so lane 0's is the block's
// sum - and reproducing the order here is what makes a block's sum identical on both backends.
GLM_LINEAR_DEVICE float butterfly_sum(const float* v) {
    float lane[32], next[32];
    for (int i = 0; i < 32; ++i) lane[i] = v[i];
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) next[i] = lane[i] + lane[i ^ off];
        for (int i = 0; i < 32; ++i) lane[i] = next[i];
    }
    return lane[0];
}

// One 32-value block of an activation, in llama.cpp's quantize_q8_1: the scale is min(amax / 127,
// 65504), the codes are round(x / d) clamped to +-127, and the stored sum is the butterfly sum of the
// ORIGINAL floats - not of the codes times the scale, which is not the same number.
GLM_LINEAR_DEVICE void quantize_q81_block(const float* x, Q81Block* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float d = fminf(amax / 127.0f, 65504.0f);
    out->d = maya::kernels::f16_from_f32(d);
    out->sum = maya::kernels::f16_from_f32(clamp_fp16(butterfly_sum(x)));
    for (int i = 0; i < 32; ++i) {
        if (amax == 0.0f) {
            out->qs[i] = 0;
        } else {
            out->qs[i] = (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(x[i] / d)));
        }
    }
}

// The activation a q8_1 block stands for: the codes times the block's own scale.
GLM_LINEAR_DEVICE void q81_expand(const Q81Block* b, float* out) {
    const float d = q81_d(b);
    for (int i = 0; i < 32; ++i) out[i] = (float) b->qs[i] * d;
}

GLM_LINEAR_DEVICE uint16_t rd16(const uint8_t* p) { return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8)); }

// ---- weight blocks.  Each takes one GGUF block of its type and writes its elements in element order.
// Sizes are the pinned commit's: 18 B / 32 (Q4_0, IQ4_NL), 22 / 32 (Q5_0), 34 / 32 (Q8_0), 18 / 64
// (Q2_0), 110 / 256 (Q3_K), 136 / 256 (IQ4_XS), 144 / 256 (Q4_K), 176 / 256 (Q5_K), 210 / 256 (Q6_K).

GLM_LINEAR_DEVICE void dequant_f32(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* q = p + i * 4;
        const uint32_t bits = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) |
                            ((uint32_t) q[3] << 24);
        float v;
        __builtin_memcpy(&v, &bits, 4);
        out[i] = v;
    }
}

GLM_LINEAR_DEVICE void dequant_q8_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const int8_t* qs = (const int8_t*) (block + 2);
    for (int j = 0; j < 32; ++j) out[j] = (float) qs[j] * d;
}

GLM_LINEAR_DEVICE void dequant_q4_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
        out[j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
    }
}

GLM_LINEAR_DEVICE void dequant_q5_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qh = block + 2;
    const uint8_t* qs = block + 6;
    const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                       ((uint32_t) qh[3] << 24);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
        const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
        out[j] = (float) (x0 - 16) * d;
        out[j + 16] = (float) (x1 - 16) * d;
    }
}

// IQ4_NL's codebook, verbatim from ggml-common.h at 3cf03257.  Not a linear grid, so it has to be exact
// rather than derived.
GLM_LINEAR_DEVICE float iq4_nl_value(int code) {
    static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,     13,   25,   38,   53,   69,   89,   113};
    return (float) kIQ4NL[code];
}

GLM_LINEAR_DEVICE void dequant_iq4_nl(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * iq4_nl_value(qs[j] & 0x0F);
        out[j + 16] = d * iq4_nl_value(qs[j] >> 4);
    }
}

GLM_LINEAR_DEVICE void dequant_q2_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        out[j] = (float) (code - 1) * d;
    }
}

// The 6-bit scale / min unpack the K-formats share: the low 4 bits of the second half come from q[j + 4]
// and the high 2 from the low halves' top bits.  It cannot be recalled reliably, so it is written out.
GLM_LINEAR_DEVICE void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = (uint8_t) (q[j] & 63);
        m = (uint8_t) (q[j + 4] & 63);
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

GLM_LINEAR_DEVICE void dequant_q4_K(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const float mn = maya::kernels::f32_from_f16(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* q = block + 16;
    float* y = out;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

GLM_LINEAR_DEVICE void dequant_q5_K(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const float mn = maya::kernels::f32_from_f16(rd16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;
    uint8_t u1 = 1, u2 = 2;
    int is = 0;
    float* y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l)
            *y++ = d1 * (float) ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t) (u1 << 2);
        u2 = (uint8_t) (u2 << 2);
    }
}

GLM_LINEAR_DEVICE void dequant_q6_K(const uint8_t* block, float* out) {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = (const int8_t*) (block + 192);
    const float d = maya::kernels::f32_from_f16(rd16(block + 208));
    float* y = out;
    for (int nn = 0; nn < 256; nn += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * (float) sc[is] * (float) q1;
            y[l + 32] = d * (float) sc[is + 2] * (float) q2;
            y[l + 64] = d * (float) sc[is + 4] * (float) q3;
            y[l + 96] = d * (float) sc[is + 6] * (float) q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

GLM_LINEAR_DEVICE void dequant_iq4_xs(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint16_t sh = rd16(block + 2);
    const uint8_t* sl = block + 4;
    const uint8_t* qs = block + 8;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j] = dl * iq4_nl_value(qs[j] & 0x0F);
            y[j + 16] = dl * iq4_nl_value(qs[j] >> 4);
        }
        y += 32;
        qs += 16;
    }
}

GLM_LINEAR_DEVICE uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// The IQ2 / IQ3 super-block decodes (nc-gl-quant-types): 256 elements from 66 / 98 / 110 / 82-byte blocks,
// transcribed from ggml's dequantize_row_iq2_xxs / iq3_xxs / iq3_s / iq2_s (ggml-quants.c, 3cf03257) - the
// same computations nemochonk's MoE library carries (moe.hpp's decode_row, held bit-exact against ggml's
// to_float).  The grids and sign tables are glimmer_iq_grids.h's; an iq2xxs / iq2s entry is 8 unsigned
// int8 grid values read as a uint64, an iq3xxs / iq3s entry 4 read as a uint32, and the sign comes from
// ksigns_iq2xs's bit per value (kmask_iq2xs says which bit).

// IQ3_S: fp16 d, qs[64] (8 bits a value), qh[8] (the 9th bit of each 8-bit grid index), signs[32],
// scales[4] (two 4-bit scales a 32-value group, odd: 1 + 2 x nibble).  Eight 9-bit grid indices a
// 32-value sub-block, each an unsigned grid value the sign bit flips.
GLM_LINEAR_DEVICE void dequant_iq3_s(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    const uint32_t* grid = iq3s_grid();
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t w0 = rd32(qs + 8 * ib), w1 = rd32(qs + 8 * ib + 4);
        const uint32_t h = qh[ib], s4 = rd32(signs + 4 * ib);
        const float dl = d * (float) (1 + 2 * (int) ((scales[ib >> 1] >> (4 * (ib & 1))) & 15));
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? w0 : w1, sh = (uint32_t) (16 * (l & 1));
            const uint32_t i1 = ((w >> sh) & 255u) | ((h << (8 - 2 * l)) & 256u);
            const uint32_t i2 = ((w >> (sh + 8)) & 255u) | ((h << (7 - 2 * l)) & 256u);
            const uint32_t sg = s4 >> (8 * l);
            const uint32_t g[2] = {grid[i1], grid[i2]};
            for (int t = 0; t < 2; ++t)
                for (int j = 0; j < 4; ++j) {
                    const int v = (int) ((g[t] >> (8 * j)) & 0xffu);
                    out[32 * ib + 8 * l + 4 * t + j] = dl * (float) ((sg >> (4 * t + j)) & 1u ? -v : v);
                }
        }
    }
}

// IQ3_XXS: fp16 d, qs[64] (two 4-value grid indices a group), aux[32] (4 bytes a 32-value group: the
// top 4 bits the scale's low bit, 7 bits a group the sign selector).  db = d x (0.5 + scale bit) x 0.5.
GLM_LINEAR_DEVICE void dequant_iq3_xxs(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* aux = block + 66;
    const uint8_t* ksigns = ksigns_iq2xs();
    const uint8_t* kmask = kmask_iq2xs();
    const uint32_t* grid = iq3xxs_grid();
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t a = rd32(aux + 4 * ib32);
        const float db = d * (0.5f + (float) (a >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = ksigns[(a >> (7 * l)) & 127];
            const uint8_t* g1 = (const uint8_t*) (grid + qs[8 * ib32 + 2 * l]);
            const uint8_t* g2 = (const uint8_t*) (grid + qs[8 * ib32 + 2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                out[32 * ib32 + 8 * l + j] = db * (float) g1[j] * (float) (sg & kmask[j] ? -1 : 1);
                out[32 * ib32 + 8 * l + 4 + j] = db * (float) g2[j] * (float) (sg & kmask[j + 4] ? -1 : 1);
            }
        }
    }
}

// IQ2_S: fp16 d, qs[32] (grid indices), signs[32], qh[8] (two grid bits a lookup), scales[8] (two 4-bit
// scales a 32-value group).  db = d x (0.5 + scale nibble) x 0.25.
GLM_LINEAR_DEVICE void dequant_iq2_s(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* signs = block + 34;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    const uint8_t* kmask = kmask_iq2xs();
    const uint64_t* grid = iq2s_grid();
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + (float) (scales[ib32] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float) (scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const int idx = (int) qs[4 * ib32 + l] | (((int) qh[ib32] << (8 - 2 * l)) & 0x300);
            const uint8_t* g = (const uint8_t*) (grid + idx);
            const uint8_t sg = signs[4 * ib32 + l];
            const float dl = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j)
                out[32 * ib32 + 8 * l + j] = dl * (float) g[j] * (float) (sg & kmask[j] ? -1 : 1);
        }
    }
}

// IQ2_XXS: fp16 d, then 32 uint16 - 8 bytes a 32-value group: 4 grid indices, then 4 bytes whose top 4
// bits are the group's scale bit and whose 7-bit slices pick the sign selectors.  db = d x (0.5 + scale
// bit) x 0.25.
GLM_LINEAR_DEVICE void dequant_iq2_xxs(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* aux = block + 2;
    const uint8_t* ksigns = ksigns_iq2xs();
    const uint8_t* kmask = kmask_iq2xs();
    const uint64_t* grid = iq2xxs_grid();
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* g8 = aux + 8 * ib32;
        const uint32_t hi = rd32(g8 + 4);
        const float db = d * (0.5f + (float) (hi >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g = (const uint8_t*) (grid + g8[l]);
            const uint8_t sg = ksigns[(hi >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j)
                out[32 * ib32 + 8 * l + j] = db * (float) g[j] * (float) (sg & kmask[j] ? -1 : 1);
        }
    }
}

// BF16 is the top half of an f32 (saguaro/kernels/bf16_bits.hpp): an element type, one pass over the row.
GLM_LINEAR_DEVICE void dequant_bf16(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = maya::kernels::f32_from_bf16(rd16(p + 2 * i));
}

// Q3_K has no dmin: its 16 six-bit scales are SIGNED with a -32 bias, and they do not fit in 12 bytes
// linearly, so ggml bit-repacks them through three 32-bit masks before use.  The low 2 bits are offset
// by -4 when the high bit is CLEAR, i.e. the correction is negative.  Both details are easy to get
// backwards, which is why this is transcribed rather than recalled.
GLM_LINEAR_DEVICE void dequant_q3_K(const uint8_t* block, float* out) {
    const uint8_t* hm = block;
    const uint8_t* q = block + 32;
    const float d_all = maya::kernels::f32_from_f16(rd16(block + 108));
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0F0F0F0Fu;
    const uint32_t a0 = rd32(block + 96), a1 = rd32(block + 100), tmp = rd32(block + 104);
    const uint32_t sc[4] = {(a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
                            (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
                            ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
                            ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)};
    float* y = out;
    int is = 0;
    uint8_t m = 1;  // declared before the n loop, as ggml does: it does not reset between halves
    for (int nn = 0; nn < 256; nn += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float) ((int8_t) ((sc[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32);
            ++is;
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (float) ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (float) ((int8_t) ((sc[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32);
            ++is;
            for (int l = 0; l < 16; ++l)
                *y++ = dl * (float) ((int8_t) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2;
            m = (uint8_t) (m << 1);
        }
        q += 32;
    }
}

GLM_LINEAR_DEVICE void dequant_f16(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = maya::kernels::f32_from_f16(rd16(p + 2 * i));
}

// Elements and bytes per GGUF block.  The element types are not block-structured, so they report the
// whole row and dequant_row treats them as one pass.
GLM_LINEAR_DEVICE int64_t block_elems(int type) {
    switch (type) {
        case 2: case 20: case 8: return 32;   // Q4_0, IQ4_NL, Q8_0
        case 6: return 32;                    // Q5_0
        case 42: return 64;                   // Q2_0
        case 11: case 12: case 13: case 14: case 23: return 256;  // Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
        case 16: case 18: case 21: case 22: return 256;           // IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S
        default: return 0;                    // 0 (F32), 1 (F16), 30 (BF16): element types
    }
}

GLM_LINEAR_DEVICE int64_t block_bytes(int type) {
    switch (type) {
        case 2: case 20: return 18;   // Q4_0, IQ4_NL
        case 6: return 22;            // Q5_0
        case 8: return 34;            // Q8_0
        case 42: return 18;           // Q2_0
        case 11: return 110;          // Q3_K
        case 23: return 136;          // IQ4_XS
        case 16: return 66;           // IQ2_XXS
        case 18: return 98;           // IQ3_XXS
        case 21: return 110;          // IQ3_S
        case 22: return 82;           // IQ2_S
        case 12: return 144;          // Q4_K
        case 13: return 176;          // Q5_K
        case 14: return 210;          // Q6_K
        default: return 0;
    }
}

GLM_LINEAR_DEVICE void dequant_block(int type, const uint8_t* block, float* out) {
    switch (type) {
        case 2: dequant_q4_0(block, out); break;
        case 6: dequant_q5_0(block, out); break;
        case 8: dequant_q8_0(block, out); break;
        case 42: dequant_q2_0(block, out); break;
        case 11: dequant_q3_K(block, out); break;
        case 12: dequant_q4_K(block, out); break;
        case 13: dequant_q5_K(block, out); break;
        case 14: dequant_q6_K(block, out); break;
        case 16: dequant_iq2_xxs(block, out); break;
        case 18: dequant_iq3_xxs(block, out); break;
        case 20: dequant_iq4_nl(block, out); break;
        case 21: dequant_iq3_s(block, out); break;
        case 22: dequant_iq2_s(block, out); break;
        case 23: dequant_iq4_xs(block, out); break;
        default: break;
    }
}

// One weight row, n elements -> out.  Element types are one pass; the quantised types walk their blocks.
// This is the only place a weight block is interpreted, on either backend.
GLM_LINEAR_DEVICE void dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == 0) { dequant_f32(w, out, n); return; }
    if (type == 1) { dequant_f16(w, out, n); return; }
    if (type == 30) { dequant_bf16(w, out, n); return; }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n; k += be) dequant_block(type, w + (k / be) * bb, out + k);
}

// ---- the dots (GL0.5 moved them here from linear.cu, so the head's kernel runs the very same one):
// one weight row against one activation row, the CPU backend's accumulation order - the f32 products
// added in the accumulator (GL_ACC, double by default) in element order, rounded once to f32.  The
// weight dequantises block by block into a 256-element stack scratch (the largest GGUF block); the
// element types run through the same scratch in 256-element chunks.  A block's decode is the body's,
// so the products are the CPU's products.

template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE Acc dot_f32_act(int type, const uint8_t* w, int64_t n_in, const float* xr) {
    Acc s = (Acc) 0;
    float sc[256];
    if (type == 0 || type == 1) {
        for (int64_t k = 0; k < n_in; k += 256) {
            const int64_t m = n_in - k < 256 ? n_in - k : 256;
            if (type == 0)
                dequant_f32(w + 4 * k, sc, m);
            else
                dequant_f16(w + 2 * k, sc, m);
            for (int64_t j = 0; j < m; ++j) s += (Acc) sc[j] * (Acc) xr[k + j];
        }
        return s;
    }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; ++j) s += (Acc) sc[j] * (Acc) xr[k + j];
    }
    return s;
}

template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE Acc dot_q81_act(int type, const uint8_t* w, int64_t n_in, const uint8_t* xq_row) {
    Acc s = (Acc) 0;
    float sc[256], xa[32];
    const Q81Block* col = (const Q81Block*) xq_row;
    if (type == 0 || type == 1) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            q81_expand(col + b, xa);
            if (type == 0)
                dequant_f32(w + 128 * b, sc, 32);
            else
                dequant_f16(w + 64 * b, sc, 32);
            for (int j = 0; j < 32; ++j) s += (Acc) sc[j] * (Acc) xa[j];
        }
        return s;
    }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        dequant_block(type, w + (k / be) * (size_t) bb, sc);
        for (int64_t j = 0; j < be; j += 32) {
            q81_expand(col + (k + j) / 32, xa);
            for (int l = 0; l < 32; ++l) s += (Acc) sc[j + l] * (Acc) xa[l];
        }
    }
    return s;
}

// ---- the element ops the fused entries share with their unfused compositions, so the two cannot drift.

GLM_LINEAR_DEVICE float silu_f(float x) { return (float) ((double) x / (1.0 + std::exp(-(double) x))); }

GLM_LINEAR_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-(double) x)); }

// ref.py's rms_norm in ggml-cpu's order: the mean is the double sum of f32 squares over n rounded to
// f32, the scale is 1 / sqrt(mean + eps), and an element is (x * scale) * w.  The weight is applied
// last, which is what makes the weightless post-norm (`rms_norm(y, null, eps) * w`) the same expression
// as the weighted pre-norm.
GLM_LINEAR_DEVICE float rms_mean(double ss, int64_t n) { return (float) (ss / (double) n); }

GLM_LINEAR_DEVICE float rms_scale(float mean, float eps) { return 1.0f / sqrtf(mean + eps); }

GLM_LINEAR_DEVICE float rms_elem(float x, float scale, float w) { return (x * scale) * w; }

// The epilogue's accumulator hooks: the tanh at the accumulator's precision.  double takes
// std::tanh in double - today's arithmetic, bit for bit; float takes the global ::tanhf - the
// MSL-shaped path a Metal build runs, and the one name every compiler here has: std::tanhf is
// GCC 12+'s libstdc++ (Ubuntu 22.04's GCC 11 does not know it, the old-compiler gate's catch) and
// nvcc 12.0's device pass does not know it either, while ::tanhf is the same libm function
// std::tanhf wraps where it exists.  A Kahan build replaces the pair with its own compensation.
GLM_LINEAR_DEVICE double gl_tanh(double v) { return std::tanh(v); }
GLM_LINEAR_DEVICE float gl_tanh(float v) { return ::tanhf(v); }

// ---- the head's epilogue (GL0.5), ref.py's head chain in its op order: the raw head output scaled
// by logit_scale (f32), then - when the cap is on - the cap's reciprocal applied in f32, the tanh in
// the accumulator (GL_ACC, via gl_tanh) rounded once to f32, and the cap multiplied back in f32.
// inv_cap is head_inv_cap's (1 / softcap in f32 when on, 0 when off); softcap <= 0 leaves the
// scaled value (the 27B's head).
template <class Acc = GL_ACC>
GLM_LINEAR_DEVICE float head_epilogue(float raw, float logit_scale, float softcap, float inv_cap) {
    const float scaled = raw * logit_scale;
    if (softcap > 0.0f) {
        const float t = (float) gl_tanh((Acc) (scaled * inv_cap));
        return t * softcap;
    }
    return scaled;
}

// ---- per-token INT8 activations (GL0.10).  The recipe is the tree's own int8 activation rule
// (engines/qfn's quantize_act, as engines/qfn/include/saguaro_qfn/kernels/dp4a_mmq.hpp pins it: the f32
// scale amax / 127, the codes dividing it IN DOUBLE, rounded half to even, clamped to [-128, 127],
// the all-zero row's codes zero) applied per token - one scale per row - which is Meta's "dynamic
// per-token symmetric INT8" (PLAN-glimmer Q4; the rounding differs from llama.cpp's q8_1's
// roundf/+-127 above).  A row is its n_in codes then the f32 scale; the scale is read and written
// through memcpy, so no alignment or aliasing assumption enters the walk.

/// Round to nearest, ties to even - the spec's "rtne", the mode nearbyint uses by default (the same
/// expression dp4a_mmq.hpp's rint_even carries: __double2int_rn on a CUDA device, std::nearbyint
/// elsewhere - gl0-3a's glm_kv_fmt.hpp compiles nearbyintf as device code under hipcc).
GLM_LINEAR_DEVICE int rint_even_i(double v) {
#if defined(__CUDA_ARCH__)
    return __double2int_rn(v);
#else
    return (int) std::nearbyint(v);
#endif
}

/// The row's amax: the max of fabsf in index order, f32 (exact under any add order, so the GPU's
/// shuffle-tree reduction lands on the same bits as this loop).
GLM_LINEAR_DEVICE float act_i8_amax(const float* x, int64_t n) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = fmaxf(amax, fabsf(x[i]));
    return amax;
}

GLM_LINEAR_DEVICE float act_i8_scale(float amax) { return amax / 127.0f; }

/// The row's codes at the scale: the values divided by the f32 scale IN DOUBLE (an f32 divide would
/// shift every quant near a .5 boundary - dp4a_mmq.hpp's rule 2), rint-even, clamped; an all-zero
/// row (scale 0) gets zero codes.
GLM_LINEAR_DEVICE void act_i8_quant(const float* x, int64_t n, float d32, int8_t* codes) {
    if (d32 == 0.0f) {
        for (int64_t i = 0; i < n; ++i) codes[i] = 0;
        return;
    }
    const double d = (double) d32;
    for (int64_t i = 0; i < n; ++i) {
        int q = rint_even_i((double) x[i] / d);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        codes[i] = (int8_t) q;
    }
}

GLM_LINEAR_DEVICE void act_i8_write_scale(uint8_t* row, float d32) {
    __builtin_memcpy(row, &d32, 4);
}

GLM_LINEAR_DEVICE float act_i8_read_scale(const uint8_t* row) {
    float d32;
    __builtin_memcpy(&d32, row, 4);
    return d32;
}

/// One row of x into its act_i8 row buffer (codes then scale) - the CPU backend's and the reference's
/// quantise in one call.
GLM_LINEAR_DEVICE void act_i8_quant_row(const float* x, int64_t n, uint8_t* row) {
    const float d32 = act_i8_scale(act_i8_amax(x, n));
    act_i8_quant(x, n, d32, (int8_t*) row);
    act_i8_write_scale(row + n, d32);
}

// ---- the integer dot: the exact int32 code products and the f32 per-sub-block combine of
// dp4a_mmq.hpp's block walks, with the per-token scale (d_row) in place of the q8_1 block's fp16 d.
// The code products are exact integers (order-free by construction - dp4a chains, IMMA fragments and
// the byte-wise fallback below all land on the same int32), and the combine is dp4a_mmq.hpp's
// expression and order: per sub-block, the q term then the min term, explicit fmaf.

/// dp4a over the four signed bytes of two words: __dp4a on a CUDA device (sm_61+; saguaro/kernels/
/// dp4a.hpp's vmad fallback below sm_61) and on HIP (hip_compat's strata_dp4a: v_dot4_i32_iu8 on
/// gfx11/12, v_dot4_i32_i8 on gfx103x/gfx906, the byte-wise form elsewhere), the byte-wise reference
/// on the host - the contract dp4a_mmq.hpp's dot4 states, and the same int32 on every one.
GLM_LINEAR_DEVICE int dot4(int a, int b, int c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += (int) (int8_t) (a & 0xFF) * (int) (int8_t) (b & 0xFF);
    r += (int) (int8_t) ((a >> 8) & 0xFF) * (int) (int8_t) ((b >> 8) & 0xFF);
    r += (int) (int8_t) ((a >> 16) & 0xFF) * (int) (int8_t) ((b >> 16) & 0xFF);
    r += (int) (int8_t) ((a >> 24) & 0xFF) * (int) (int8_t) ((b >> 24) & 0xFF);
    return r;
#endif
}

/// One sub-block's combine, dp4a_mmq.hpp's fma_combine: the q term first, then the min term.
GLM_LINEAR_DEVICE void act_fma_combine(float& acc, float scale_q, int32_t i32, float scale_m, int32_t sa) {
    acc = fmaf(scale_q, (float) i32, acc);
    acc = fmaf(scale_m, (float) sa, acc);
}

/// One Q4_K block (144 B: f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes) against the row's 256
/// codes: the 8 sub-blocks of 32 in ascending order, the even sub-block's codes the bytes' low
/// nibbles and the odd's the high (dequant_q4_K above reads the same bytes the same way).
GLM_LINEAR_DEVICE void act_dot_q4_K(const uint8_t* blk, const int8_t* aq, float d_row, float& acc) {
    const float d = maya::kernels::f32_from_f16(rd16(blk)), dmin = maya::kernels::f32_from_f16(rd16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    for (int g = 0; g < 8; ++g) {
        uint8_t sc = 0, mn = 0;
        scale_min_k4(g, scales, sc, mn);
        const int nsh = (g & 1) * 4;
        const uint8_t* q32 = q + 32 * (g / 2);
        const int8_t* a32 = aq + g * 32;
        int32_t i32 = 0, sa = 0;
        for (int p = 0; p < 8; ++p) {
            const uint32_t x = rd32(q32 + 4 * p);
            const int a = (int) rd32((const uint8_t*) a32 + 4 * p);
            i32 = dot4((int) ((x >> nsh) & 0x0F0F0F0Fu), a, i32);
            sa = dot4(a, 0x01010101, sa);
        }
        act_fma_combine(acc, d_row * (d * (float) sc), i32, -(d_row * (dmin * (float) mn)), sa);
    }
}

/// One Q5_K block (176 B) against the row's 256 codes: the Q4_K walk plus the 5th-bit plane - value
/// v takes bit g of byte v%32 (dequant_q5_K above, u1 = 1 << g).
GLM_LINEAR_DEVICE void act_dot_q5_K(const uint8_t* blk, const int8_t* aq, float d_row, float& acc) {
    const float d = maya::kernels::f32_from_f16(rd16(blk)), dmin = maya::kernels::f32_from_f16(rd16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 48;
    for (int g = 0; g < 8; ++g) {
        uint8_t sc = 0, mn = 0;
        scale_min_k4(g, scales, sc, mn);
        const int nsh = (g & 1) * 4;
        const uint8_t* q32 = ql + 32 * (g / 2);
        const int8_t* a32 = aq + g * 32;
        int32_t i32 = 0, sa = 0;
        for (int p = 0; p < 8; ++p) {
            const uint32_t x = rd32(q32 + 4 * p);
            const uint32_t h = rd32(qh + 4 * p);
            const int a = (int) rd32((const uint8_t*) a32 + 4 * p);
            const uint32_t w = ((x >> nsh) & 0x0F0F0F0Fu) | (((h >> g) & 0x01010101u) << 4);
            i32 = dot4((int) w, a, i32);
            sa = dot4(a, 0x01010101, sa);
        }
        act_fma_combine(acc, d_row * (d * (float) sc), i32, -(d_row * (dmin * (float) mn)), sa);
    }
}

/// One Q6_K block (210 B: ql[128], qh[64], 16 signed scales, f16 d LAST) against the row's 256
/// codes: 16 groups of 16 values (dequant_q6_K above), the -32 code bias folded into the integer sum
/// exactly (i16 - 32 * sa is the sum of the biased products, dp4a_mmq.hpp's sub_q6), one fmaf a group.
GLM_LINEAR_DEVICE void act_dot_q6_K(const uint8_t* blk, const int8_t* aq, float d_row, float& acc) {
    const float d = maya::kernels::f32_from_f16(rd16(blk + 208));
    const int8_t* scs = (const int8_t*) (blk + 192);
    for (int g = 0; g < 16; ++g) {
        const int c = (g % 8) / 2;
        const int nsh = (c >= 2) * 4;
        const uint8_t* ql16 = blk + (g / 8) * 64 + 32 * (c & 1) + 16 * (g & 1);
        const uint8_t* qh16 = blk + 128 + (g / 8) * 32 + 16 * (g & 1);
        const int8_t* a16 = aq + g * 16;
        int32_t i16 = 0, sa = 0;
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = ((rd32(ql16 + 4 * p) >> nsh) & 0x0F0F0F0Fu) |
                               ((rd32(qh16 + 4 * p) >> (2 * c)) & 0x03030303u) << 4;
            const int a = (int) rd32((const uint8_t*) a16 + 4 * p);
            i16 = dot4((int) w, a, i16);
            sa = dot4(a, 0x01010101, sa);
        }
        acc = fmaf(d_row * (d * (float) scs[g]), (float) (i16 - 32 * sa), acc);
    }
}

/// One Q8_0 block (34 B: f16 d, 32 signed codes) against the row's 32 codes.
GLM_LINEAR_DEVICE void act_dot_q8_0(const uint8_t* blk, const int8_t* aq, float d_row, float& acc) {
    const float d = maya::kernels::f32_from_f16(rd16(blk));
    int32_t i32 = 0;
    for (int p = 0; p < 8; ++p) i32 = dot4((int) rd32(blk + 2 + 4 * p), (int) rd32((const uint8_t*) aq + 4 * p), i32);
    acc = fmaf(d_row * d, (float) i32, acc);
}

/// One weight block of an act_int8_types type against the row's codes for those values.
GLM_LINEAR_DEVICE void act_dot_block(int type, const uint8_t* blk, const int8_t* aq, float d_row, float& acc) {
    switch (type) {
        case 12: act_dot_q4_K(blk, aq, d_row, acc); break;
        case 13: act_dot_q5_K(blk, aq, d_row, acc); break;
        case 14: act_dot_q6_K(blk, aq, d_row, acc); break;
        default: act_dot_q8_0(blk, aq, d_row, acc); break;   // 8
    }
}

// The activation a row's act_i8 buffer stands for: the codes times the row's scale.
GLM_LINEAR_DEVICE void act_i8_expand(const int8_t* codes, float scale, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = (float) codes[i] * scale;
}

}  // namespace detail
}  // namespace maya::kernels