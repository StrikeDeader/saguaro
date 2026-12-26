// models/nemochonk/moe/moe.hpp - NemoChonk (Mistral 5 Nano) MoE, jobs N0.7 / N0.7b: the CPU core - router
// (sigmoid, score-space bias, top-k, normalised-sigmoid weights), the latent down/up path, the MXFP4 / IQ3_S /
// Q8_0 / Q2_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS experts (+ N1.1's Q4_K / Q5_K / Q6_K, the UD-Q4_K_XL
// file's K-quants; nc-gl-quant-types' Q3_K experts and IQ4_XS dense tensors) with the relu^2 tanh-clamp
// epilogue, and the shared expert.  The arithmetic is ref.py's Model.moe (tools/nemochonk) held to llama.cpp
// 3ea58b12's seams,
// op for op:
//   - F32 / F16 / BF16 weights: activations rounded per the round_act rule (BF16 -> bf16, else pass), the dot
//     accumulated in f64 and cast to f32 - ref.py's mm();
//   - Q8_0 / MXFP4 weights (ggml-cpu's vec_dot_type Q8_0): activations quantised the ggml-cpu SIMD way
//     (q8_0_quant: id = 127/amax, ties to even, f16 scale), every 32-value block's dot an exact int32 of the
//     codes scaled by (act_scale * weight_scale) in f32, accumulated in f32;
//   - the Q8_K types - Q2_K / Q3_K / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS / IQ4_XS / Q4_K /
//     Q5_K / Q6_K (vec_dot_type Q8_K - ggml-cpu.c's dispatch table): activations quantised per 256 values by
//     ggml's quantize_row_q8_K_ref (q8_K_quant: iscale = -127/max, f32 scale), the row dot taken as ggml-cpu's
//     quants.c generic rows do it (exact ints; one f32 step a block for the iq / Q2_K shapes, eight float lanes
//     a row for the K-quants incl. Q3_K, two steps a 32-value sub-block for IQ4_XS; the iq formats' final
//     0.125 / 0.25 step once a row).
//   moe_gpu.cu runs the same arithmetic, so the device path is the CPU path's bits up to FMA contraction (the
//   bars absorb that; ref.py's f64 matmul of the decoded values differs by ~1e-7 relative).
// Block layouts and codebook grids: llama.cpp MIT (third_party/ggml/ggml-common.h); the decodes and dots are
// ggml's dequantize_row_* / ggml-cpu's quants.c generic rows (Q1_S's delta term reads the Q8_K activation
// codes' 16-value sums, which quantize_row_q8_K_ref fills as bsums - derived from the codes here).  No IQ2_M:
// the manager amendment (12-19) - no IQ2_M file is published; Q2_K is ggml-org's small file's expert type.
#pragma once

#include "nemochonk/moe/moe_types.hpp"

#if !defined(GGML_COMMON_DECL) && !defined(GGML_COMMON_IMPL)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nemochonk::moe {

inline bool quantized(uint32_t t) {
    return t == kTypeQ8_0 || t == kTypeMXFP4 || t == kTypeIQ3_S || t == kTypeQ2_K || t == kTypeIQ2_XXS ||
           t == kTypeIQ2_XS || t == kTypeIQ3_XXS || t == kTypeIQ1_S || t == kTypeIQ2_S || t == kTypeQ3_K ||
           t == kTypeIQ4_XS || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K;
}
// the types whose ggml-cpu vec_dot_type is Q8_K (256-value activation blocks); the rest take Q8_0
inline bool act_q8_K(uint32_t t) {
    return t == kTypeQ2_K || t == kTypeIQ3_S || t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ3_XXS ||
           t == kTypeIQ1_S || t == kTypeIQ2_S || t == kTypeQ3_K || t == kTypeIQ4_XS || t == kTypeQ4_K ||
           t == kTypeQ5_K || t == kTypeQ6_K;
}
// the K-quants whose ggml-cpu rows keep eight float lanes across the row's blocks (kquant_row_dot)
inline bool kquant_lanes(uint32_t t) { return t == kTypeQ3_K || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K; }

// ggml's get_scale_min_k4: the 6-bit scale and min of sub-block j (Q4_K / Q5_K's packed 12 scale bytes)
inline void kq_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---- the bit-exact encodings, ggml-cpu's rows (the parity test cross-checks each against nemochonk/ref)
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_bf16(float f) {   // ggml_compute_fp32_to_bf16: round to nearest even, NaN kept quiet
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_f16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t sh = (uint32_t)(14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t out = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return (uint16_t)out;
}
inline float e8m0_half(uint8_t x) {   // GGML_E8M0_TO_FP32_HALF: the scale of the doubled kvalues
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline float f16_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return f16_to_f32(h);
}

// quantize_row_q8_0 as llama.cpp's x86 path runs it (id = 127/amax, ties to even - the goldens' path; the
// ARM NEON path computes id = 1.0f/(amax/127) instead, a 1-ulp difference that can flip a tie on an ARM
// host), split into the codes and the f16 scale the exact-int matmuls consume: value j of a 32-block =
// (float)code[j] * dh[block]; a block whose amax underflows f16 gets dh 0 and zeroed codes, so it
// contributes nothing.  Idempotent on its own output (the amax element always codes to +-127), which is
// what lets the experts re-quantise rounded values.
inline void q8_0_quant(const float* x, size_t n, int8_t* codes, float* dh) {
    for (size_t b = 0; b < n; b += 32) {
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b + j]));
        const float d = f16_to_f32(f32_to_f16(amax / 127.0f)), id = amax != 0 ? 127.0f / amax : 0.0f;
        dh[b / 32] = d;
        for (size_t j = 0; j < 32; ++j) codes[b + j] = (int8_t)(d != 0 ? std::nearbyint(x[b + j] * id) : 0.0f);
    }
}
inline void round_q8_0(const float* x, float* y, size_t n) {
    std::vector<int8_t> c(n);
    std::vector<float> d(n / 32);
    q8_0_quant(x, n, c.data(), d.data());
    for (size_t i = 0; i < n; ++i) y[i] = (float)c[i] * d[i / 32];
}

// ggml's quantize_row_q8_K_ref (the x86 quantize_row_q8_K calls it): per 256 values the first largest |x|
// gives max, iscale = -127/max, code = min(127, nearest_int(iscale * x)), d = 1/iscale (f32); value j =
// (float)code[j] * d[block].  An all-zero block gets d 0 and zeroed codes.
inline int nearest_int(float f) {   // ggml-quants.c's: the 1.5 * 2^23 add, ties to even
    float v = f + 12582912.f;
    int i;
    std::memcpy(&i, &v, 4);
    return (i & 0x007fffff) - 0x00400000;
}
inline void q8_K_quant(const float* x, size_t n, int8_t* codes, float* d) {
    for (size_t b = 0; b < n; b += 256) {
        float mx = 0, amax = 0;
        for (size_t j = 0; j < 256; ++j) {
            const float ax = std::fabs(x[b + j]);
            if (ax > amax) {
                amax = ax;
                mx = x[b + j];
            }
        }
        if (!amax) {
            d[b / 256] = 0;
            std::memset(codes + b, 0, 256);
            continue;
        }
        const float iscale = -127.f / mx;
        for (size_t j = 0; j < 256; ++j) {
            const int v = nearest_int(iscale * x[b + j]);
            codes[b + j] = (int8_t)(v < 127 ? v : 127);
        }
        d[b / 256] = 1 / iscale;
    }
}
inline void round_q8_K(const float* x, float* y, size_t n) {
    std::vector<int8_t> c(n);
    std::vector<float> d(n / 256);
    q8_K_quant(x, n, c.data(), d.data());
    for (size_t i = 0; i < n; ++i) y[i] = d[i / 256] * (float)c[i];
}
// the activation codes and scales a quantised weight type's dot consumes (Q8_0 per 32, Q8_K per 256)
inline void act_quant(uint32_t wt, const float* x, size_t n, int8_t* codes, float* d) {
    if (act_q8_K(wt)) q8_K_quant(x, n, codes, d);
    else q8_0_quant(x, n, codes, d);
}

// the activation a matmul sees, per ref.py's round_act: BF16 weights round to bf16, the quantised ones to their
// vec_dot_type (Q8_K for Q2_K / IQ3_S, Q8_0 for the rest), F32 / F16 leave them alone
inline void round_act(uint32_t wtype, const float* x, float* y, size_t n) {
    if (wtype == kTypeBF16) {
        for (size_t i = 0; i < n; ++i) y[i] = round_bf16(x[i]);
    } else if (act_q8_K(wtype)) {
        round_q8_K(x, y, n);
    } else if (quantized(wtype)) {
        round_q8_0(x, y, n);
    } else {
        std::memcpy(y, x, n * 4);
    }
}

// ---- the model's ops, in ref.py's (ggml-cpu's) order
inline float sigmoid_f32(float x) { return (float)(1.0 / (1.0 + std::exp(-(double)x))); }

inline void relu2_one(float x, float* y, float limit) {   // build_relu_clamp + ggml_sqr on one value
    float t = std::tanh(x * (1.0f / limit)) * limit;
    t = t > 0.0f ? t : 0.0f;
    *y = t * t;
}
inline void relu2_clamp(const float* x, float* y, size_t n, float limit) {
    for (size_t i = 0; i < n; ++i) relu2_one(x[i], y + i, limit);
}

// ggml_rms_norm (+ ggml_mul) in ggml-cpu's order: f64 sum of f32 squares, f32 mean and 1/sqrt, f32 (x * inv) * w
inline void rms_norm(const float* x, float* y, const float* w, size_t n, float eps) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i] * x[i];
    const float mean = (float)(s / (double)n), inv = 1.0f / std::sqrt(mean + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// ref.py's topk_set: the k largest, equal scores to the lower index, ids ascending
inline void topk_row(const float* scores, size_t ne, size_t k, int32_t* ids) {
    std::vector<uint8_t> taken(ne, 0);
    for (size_t j = 0; j < k; ++j) {
        float best = -INFINITY;
        size_t bi = ne;
        for (size_t i = 0; i < ne; ++i)
            if (!taken[i] && scores[i] > best) {
                best = scores[i];
                bi = i;
            }
        if (bi == ne)
            for (size_t i = 0; i < ne; ++i)
                if (!taken[i]) {
                    bi = i;
                    break;
                }
        taken[bi] = 1;
        ids[j] = (int32_t)bi;
    }
    std::sort(ids, ids + k);
}

// ref.py's route_weights: the picked probs, ggml_sum_rows (f64 sum) clamped at 2^-14 and divided in f32, times
// the routed scale
inline void route_weights(const float* probs, const int32_t* ids, float* w, size_t k, float scale, bool renorm) {
    double s = 0;
    for (size_t j = 0; j < k; ++j) {
        w[j] = probs[ids[j]];
        s += (double)w[j];
    }
    if (renorm) {
        const float sf = (float)s, den = sf > 6.103515625e-5f ? sf : 6.103515625e-5f;
        for (size_t j = 0; j < k; ++j) w[j] = w[j] / den;
    }
    for (size_t j = 0; j < k; ++j) w[j] = w[j] * scale;
}

// IQ3_S: one 32-value sub-block of a 256-value block (110 bytes: f16 d, qs[64] at 2, qh[8] at 66, signs[32] at
// 74, scales[4] at 106) as 32 signed grid codes - DS4's ds4_iq.cu decode: eight 9-bit grid indices (8 bits of
// qs + the qh bit), the sign bits, and the value d * s * code with s = 1 + 2*nibble odd per sub-block.
inline void iq3s_sub_codes(const uint8_t* blk, int ib, int8_t* codes) {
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

// a weight row as float (the f64 paths and the tests' views); n a multiple of the format's block
inline void decode_row(uint32_t type, const uint8_t* raw, size_t n, float* out) {
    switch (type) {
    case kTypeF32:
        std::memcpy(out, raw, n * 4);
        return;
    case kTypeF16:
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
        return;
    case kTypeBF16:
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32((uint16_t)(raw[2 * i] | raw[2 * i + 1] << 8));
        return;
    case kTypeQ8_0:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 34 * b;
            const float d = f16_at(blk);
            for (int j = 0; j < 32; ++j) out[32 * b + j] = (float)(int8_t)blk[2 + j] * d;
        }
        return;
    case kTypeMXFP4:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 17 * b;
            const float d = e8m0_half(blk[0]);
            for (int j = 0; j < 16; ++j) {
                out[32 * b + j] = kvalues_fp4[blk[1 + j] & 15] * d;
                out[32 * b + j + 16] = kvalues_fp4[blk[1 + j] >> 4] * d;
            }
        }
        return;
    case kTypeIQ3_S:
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 110 * b;
            const float d = f16_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                int8_t c[32];
                iq3s_sub_codes(blk, ib, c);
                const float s = 1.0f + 2.0f * (float)((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
                for (int j = 0; j < 32; ++j) out[256 * b + 32 * ib + j] = d * s * (float)c[j];
            }
        }
        return;
    case kTypeQ2_K:   // ggml's dequantize_row_q2_K: value = dl*code - ml per 16-value sub-block
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 84 * b;
            const float d = f16_at(blk + 80), dmin = f16_at(blk + 82);
            for (size_t v = 0; v < 256; ++v) {
                const uint8_t sc = blk[v >> 4];
                const float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
                const uint8_t qb = blk[16 + 32 * (v >> 7) + 16 * ((v >> 4) & 1) + (v & 15)];
                out[256 * b + v] = dl * (float)((qb >> (2 * ((v >> 5) & 3))) & 3) - ml;
            }
        }
        return;
    case kTypeQ3_K:   // ggml's dequantize_row_q3_K: 110-byte blocks, hmask[32], qs[64], scales[12] (16 six-bit
        for (size_t b = 0; b < n / 256; ++b) {   // scales, -32 when read) and f16 d at 108; value = d*(sc - 32) *
            const uint8_t* blk = raw + 110 * b;   // (2-bit code - (hmask bit ? 0 : 4)) per 16 values
            const float d = f16_at(blk + 108);
            uint32_t aux[4];
            std::memcpy(aux, blk + 96, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
            const int8_t* sc = (const int8_t*)aux;
            const uint8_t* hm = blk;
            const uint8_t* q3 = blk + 32;
            float* y = out + 256 * b;
            int is = 0;
            uint8_t m = 1;
            for (int nn = 0; nn < 2; ++nn) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    const float dl = d * (float)(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        y[128 * nn + 32 * j + l] =
                            dl * (float)((int8_t)((q3[32 * nn + l] >> shift) & 3) - (int8_t)((hm[l] & m) ? 0 : 4));
                    const float dl2 = d * (float)(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        y[128 * nn + 32 * j + 16 + l] = dl2 *
                            (float)((int8_t)((q3[32 * nn + 16 + l] >> shift) & 3) - (int8_t)((hm[16 + l] & m) ? 0 : 4));
                    shift += 2;
                    m = (uint8_t)(m << 1);
                }
            }
        }
        return;
    case kTypeIQ2_XXS:   // ggml's dequantize_row_iq2_xxs: 66-byte blocks, d + 32 uint16; the 32-value group's
        for (size_t b = 0; b < n / 256; ++b) {   // scale from the top 4 bits, the grid from the low bytes
            const uint8_t* blk = raw + 66 * b;
            const float d = f16_at(blk);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32[2];
                std::memcpy(aux32, blk + 2 + 8 * ib32, 8);
                const uint8_t* aux8 = (const uint8_t*)aux32;
                const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                    const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                    for (int j = 0; j < 8; ++j)
                        out[256 * b + 32 * ib32 + 8 * l + j] =
                            db * (float)grid[j] * (float)(signs & kmask_iq2xs[j] ? -1 : 1);
                }
            }
        }
        return;
    case kTypeIQ2_XS:   // ggml's dequantize_row_iq2_xs: 74-byte blocks, d + 32 uint16 + 8 scale bytes
        for (size_t b = 0; b < n / 256; ++b) {   // (two 4-bit scales a 32-value group)
            const uint8_t* blk = raw + 74 * b;
            const float d = f16_at(blk);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + (float)(blk[66 + ib32] & 0xf)) * 0.25f;
                const float db1 = d * (0.5f + (float)(blk[66 + ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | (blk[3 + 8 * ib32 + 2 * l] << 8));
                    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
                    const uint8_t signs = ksigns_iq2xs[q >> 9];
                    const float db = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; ++j)
                        out[256 * b + 32 * ib32 + 8 * l + j] =
                            db * (float)grid[j] * (float)(signs & kmask_iq2xs[j] ? -1 : 1);
                }
            }
        }
        return;
    case kTypeIQ2_S:   // ggml's dequantize_row_iq2_s: 82-byte blocks, d + qs[64] (32 grid + 32 signs) +
        for (size_t b = 0; b < n / 256; ++b) {   // qh[8] (two grid bits a lookup) + scales[8]
            const uint8_t* blk = raw + 82 * b;
            const float d = f16_at(blk);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + (float)(blk[74 + ib32] & 0xf)) * 0.25f;
                const float db1 = d * (0.5f + (float)(blk[74 + ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const int idx = (int)blk[2 + 4 * ib32 + l] | (((int)blk[66 + ib32] << (8 - 2 * l)) & 0x300);
                    const uint8_t* grid = (const uint8_t*)(iq2s_grid + idx);
                    const uint8_t sg = blk[34 + 4 * ib32 + l];
                    const float dl = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; ++j)
                        out[256 * b + 32 * ib32 + 8 * l + j] =
                            dl * (float)grid[j] * (float)(sg & kmask_iq2xs[j] ? -1 : 1);
                }
            }
        }
        return;
    case kTypeIQ4_XS:   // ggml's dequantize_row_iq4_xs: 136-byte blocks, f16 d, scales_h u16, scales_l[4] and
        for (size_t b = 0; b < n / 256; ++b) {   // qs[128]; per 32-value sub-block dl = d * (ls - 32), ls the
            const uint8_t* blk = raw + 136 * b;   // four scale bits plus two from scales_h; value = dl * kvalue
            const float d = f16_at(blk);
            const uint16_t sh = (uint16_t)(blk[2] | (blk[3] << 8));
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            float* y = out + 256 * b;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[32 * ib + j] = dl * (float)kvalues_iq4nl[qs[16 * ib + j] & 0xf];
                    y[32 * ib + j + 16] = dl * (float)kvalues_iq4nl[qs[16 * ib + j] >> 4];
                }
            }
        }
        return;
    case kTypeIQ3_XXS:   // ggml's dequantize_row_iq3_xxs: 98-byte blocks, d + qs[96] (64 grid + 32 scale/sign)
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 98 * b;
            const float d = f16_at(blk);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32;
                std::memcpy(&aux32, blk + 66 + 4 * ib32, 4);
                const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                    const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l]);
                    const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        out[256 * b + 32 * ib32 + 8 * l + j] =
                            db * (float)grid1[j] * (float)(signs & kmask_iq2xs[j] ? -1 : 1);
                        out[256 * b + 32 * ib32 + 8 * l + 4 + j] =
                            db * (float)grid2[j] * (float)(signs & kmask_iq2xs[j + 4] ? -1 : 1);
                    }
                }
            }
        }
        return;
    case kTypeIQ1_S:   // ggml's dequantize_row_iq1_s: 50-byte blocks, d + qs[32] + qh[8] uint16 (three grid
        for (size_t b = 0; b < n / 256; ++b) {   // bits a lookup, a 3-bit scale, the delta's sign); value = dl*(grid + delta)
            const uint8_t* blk = raw + 50 * b;
            const float d = f16_at(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qh = (uint16_t)(blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
                const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const int idx = (int)blk[2 + 4 * ib + l] | (((qh >> 3 * l) & 7) << 8);
                    const int8_t* grid = (const int8_t*)(iq1s_grid + idx);
                    for (int j = 0; j < 8; ++j) out[256 * b + 32 * ib + 8 * l + j] = dl * ((float)grid[j] + delta);
                }
            }
        }
        return;
    case kTypeQ4_K:   // ggml's dequantize_row_q4_K: 144-byte blocks, f16 d / dmin, scales[12], qs[128]
    case kTypeQ5_K:   // ggml's dequantize_row_q5_K: 176-byte blocks, + qh[32] (the fifth bit) before qs
        for (size_t b = 0; b < n / 256; ++b) {
            const bool five = type == kTypeQ5_K;
            const uint8_t* blk = raw + (five ? 176 : 144) * b;
            const float d = f16_at(blk), mn = f16_at(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* q = blk + (five ? 48 : 16);
            float* y = out + 256 * b;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
                uint8_t s0, m0, s1, m1;
                kq_scale_min(is, sc, &s0, &m0);
                kq_scale_min(is + 1, sc, &s1, &m1);
                const float d1 = d * s0, mm1 = mn * m0, d2 = d * s1, mm2 = mn * m1;
                for (int l = 0; l < 32; ++l)
                    *y++ = d1 * (float)((q[l] & 0xF) + (five && (qh[l] & u1) ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; ++l)
                    *y++ = d2 * (float)((q[l] >> 4) + (five && (qh[l] & u2) ? 16 : 0)) - mm2;
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
        }
        return;
    case kTypeQ6_K:   // ggml's dequantize_row_q6_K: 210-byte blocks, ql[128], qh[64], int8 scales[16], f16 d
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* blk = raw + 210 * b;
            const float d = f16_at(blk + 208);
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = (const int8_t*)(blk + 192);
            float* y = out + 256 * b;
            for (int nn = 0; nn < 256; nn += 128, y += 128, ql += 64, qh += 32, sc += 8)
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l] = d * sc[is] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
        }
        return;
    default:
        break;
    }
}

// one F32 / F16 / BF16 weight value
inline float wval(uint32_t wt, const uint8_t* p) {
    if (wt == kTypeF32) {
        float f;
        std::memcpy(&f, p, 4);
        return f;
    }
    if (wt == kTypeF16) return f16_to_f32((uint16_t)(p[0] | p[1] << 8));
    return bf16_to_f32((uint16_t)(p[0] | p[1] << 8));
}

// the codes and the scale of 32 values (block b) of a Q8_0 / MXFP4 weight row: MXFP4 (the doubled E2M1
// values under an E8M0 scale), Q8_0 (int8 under f16).  The CPU mirror of moe_gpu.cu's device decode.
inline void wcode32(uint32_t wt, const uint8_t* row, size_t b, int8_t* codes, float* ws) {
    if (wt == kTypeMXFP4) {
        const uint8_t* blk = row + b * 17;
        const float d = e8m0_half(blk[0]);
        for (int j = 0; j < 16; ++j) {
            codes[j] = kvalues_fp4[blk[1 + j] & 15];
            codes[j + 16] = kvalues_fp4[blk[1 + j] >> 4];
        }
        *ws = d;
    } else {
        const uint8_t* blk = row + b * 34;
        for (int j = 0; j < 32; ++j) codes[j] = (int8_t)blk[2 + j];
        *ws = f16_at(blk);
    }
}

// Q8_0 / MXFP4: the f32 contribution of 32-value block b against 32 Q8_0 activation codes (ggml-cpu's
// vec_dot_q8_0_q8_0 / vec_dot_mxfp4_q8_0 rows: the exact int dot times the two scales)
inline float wblock32(uint32_t wt, const uint8_t* row, size_t b, const int8_t* ac, float ad) {
    int8_t wc[32];
    float ws;
    wcode32(wt, row, b, wc, &ws);
    int dot = 0;
    for (int j = 0; j < 32; ++j) dot += (int)ac[j] * (int)wc[j];
    return (float)dot * (ad * ws);
}

// the quantised types' 256-value block dots against 256 Q8_K activation codes under scale ad, ggml-cpu's
// generic rows step for step (the f32 step a block; the iq formats' final 0.125 / 0.25 step is qrow_dot's).
// Q2_K (84 bytes: scales[16], qs[64], f16 d at 80, f16 dmin at 82; value = d*(sc&0xF)*code - dmin*(sc>>4) per
// 16 values): dall*isum - dmin*summs, isum the scale-weighted int code dots, summs the min-weighted activation
// sums (Q8_K's bsums).  IQ3_S: (d * ad) * sum over 32-value sub-blocks of (2*nibble+1) * the signed grid dot.
// The iq2 formats: d * the 32-value groups' signed grid dots weighted by the group scales' ints.  IQ3_XXS:
// the same with two 4-value grids a group.  IQ1_S: d * (sumi + IQ1S_DELTA * sumi1), sumi1 the delta-signed
// activation 16-value sums (Q8_K's bsums, derived from the codes here).
inline float wblock256(uint32_t wt, const uint8_t* row, size_t b, const int8_t* ac, float ad) {
    if (wt == kTypeQ2_K) {
        const uint8_t* blk = row + b * 84;
        const uint8_t* sc = blk;
        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += ac[16 * j + l];
            summs += bs * (sc[j] >> 4);
        }
        const float dall = ad * f16_at(blk + 80), dmin = ad * f16_at(blk + 82);
        int isum = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* q2 = blk + 16 + 32 * n;
            for (int j = 0; j < 4; ++j)
                for (int h = 0; h < 2; ++h) {
                    const int8_t* q8 = ac + 128 * n + 32 * j + 16 * h;
                    int isuml = 0;
                    for (int l = 0; l < 16; ++l) isuml += q8[l] * ((q2[16 * h + l] >> (2 * j)) & 3);
                    isum += (sc[8 * n + 2 * j + h] & 0xF) * isuml;
                }
        }
        return dall * (float)isum - dmin * (float)summs;
    }
    if (wt == kTypeIQ2_XXS) {
        const uint8_t* blk = row + b * 66;
        const float d = f16_at(blk) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32[2];
            std::memcpy(aux32, blk + 2 + 8 * ib32, 8);
            const uint8_t* aux8 = (const uint8_t*)aux32;
            const int ls = 2 * (int)(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls;
        }
        return d * (float)bsum;
    }
    if (wt == kTypeIQ2_XS) {
        const uint8_t* blk = row + b * 74;
        const float d = f16_at(blk) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const int ls1 = 2 * (blk[66 + ib32] & 0xf) + 1, ls2 = 2 * (blk[66 + ib32] >> 4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint16_t q = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | (blk[3 + 8 * ib32 + 2 * l] << 8));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint16_t q = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | (blk[3 + 8 * ib32 + 2 * l] << 8));
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q & 511));
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j)
                    sumi += (int)grid[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
            }
            bsum += sumi * ls2;
        }
        return d * (float)bsum;
    }
    if (wt == kTypeIQ2_S) {
        const uint8_t* blk = row + b * 82;
        const float d = f16_at(blk) * ad;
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
    if (wt == kTypeIQ3_XXS) {
        const uint8_t* blk = row + b * 98;
        const float d = f16_at(blk) * ad;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32;
            std::memcpy(&aux32, blk + 66 + 4 * ib32, 4);
            const int ls = 2 * (int)(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l]);
                const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + blk[2 + 8 * ib32 + 2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    sumi += (int)grid1[j] * (int)ac[32 * ib32 + 8 * l + j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                    sumi += (int)grid2[j] * (int)ac[32 * ib32 + 8 * l + 4 + j] * (signs & kmask_iq2xs[j + 4] ? -1 : 1);
                }
            }
            bsum += sumi * ls;
        }
        return d * (float)bsum;
    }
    if (wt == kTypeIQ1_S) {
        const uint8_t* blk = row + b * 50;
        const float d = f16_at(blk) * ad;
        int32_t bsums[16];
        for (int g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (int l = 0; l < 16; ++l) s += ac[16 * g + l];
            bsums[g] = s;
        }
        int32_t sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qh = (uint16_t)(blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
            const int ls = 2 * ((qh >> 12) & 7) + 1;
            const int delta = (qh & 0x8000) ? -1 : 1;
            int32_t lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int idx = (int)blk[2 + 4 * ib + l] | (((qh >> 3 * l) & 7) << 8);
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx);
                for (int j = 0; j < 8; ++j) lsum += (int)ac[32 * ib + 8 * l + j] * (int)grid[j];
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (bsums[2 * ib] + bsums[2 * ib + 1]);
        }
        return d * ((float)sumi + IQ1S_DELTA * (float)sumi1);
    }
    const uint8_t* blk = row + b * 110;
    const float d = f16_at(blk) * ad;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib) {
        int8_t wc[32];
        iq3s_sub_codes(blk, ib, wc);
        int32_t sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += (int)wc[j] * (int)ac[32 * ib + j];
        bsum += sumi * (int32_t)(2 * ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15) + 1);
    }
    return d * (float)bsum;
}

// Q4_K / Q5_K / Q6_K rows against Q8_K activation codes: ggml-cpu's generic vec_dot_q{4,5,6}_K_q8_K step for
// step - each 256-block's codes widened to int8 (the fifth bit / the 6-bit halves, Q6_K's -32 offset), the
// scale-weighted int products in eight int32 lanes, d * lane added into eight float lanes that run the whole
// row, the mins' term (Q4_K / Q5_K: dmin * the Q8_K bsums weighted by the 6-bit mins) subtracted from the
// row's sum a block at a time, and the lanes added in at the end.  The lanes are why these rows are a whole-
// row function and not wblock256's per-block shape: the f32 order is ggml's, bit for bit where
// ggml-cpu's -march=native build does not fuse a mul into an add (moe_ggml_test's bound covers where
// it does).
inline float kquant_row_dot(uint32_t wt, const uint8_t* row, size_t in, const int8_t* ac, const float* ad) {
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sumf = 0;
    int8_t aux8[256];
    for (size_t i = 0; i < in / 256; ++i) {
        const int8_t* q8 = ac + 256 * i;
        int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (wt == kTypeQ6_K) {
            const uint8_t* blk = row + 210 * i;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            int8_t* a = aux8;
            for (int j = 0; j < 256; j += 128, a += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; ++l) {
                    a[l] = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    a[l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    a[l + 64] = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    a[l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                }
            const int8_t* sc = (const int8_t*)(blk + 192);
            const int8_t* aa = aux8;
            const int8_t* qq = q8;
            for (int j = 0; j < 16; ++j) {
                const int scale = sc[j];
                for (int h = 0; h < 2; ++h, qq += 8, aa += 8)
                    for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
            }
            const float d = f16_at(blk + 208) * ad[i];
            for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
            continue;
        }
        if (wt == kTypeQ3_K) {
            const uint8_t* blk = row + 110 * i;
            uint32_t aux[4];
            std::memcpy(aux, blk + 96, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
            const int8_t* sc = (const int8_t*)aux;
            int8_t* a = aux8;
            uint8_t m = 1;
            for (int nn = 0; nn < 2; ++nn) {
                const uint8_t* q3 = blk + 32 + 32 * nn;
                const uint8_t* hm = blk;
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    for (int l = 0; l < 32; ++l)
                        a[l] = (int8_t)((q3[l] >> shift) & 3) - (int8_t)((hm[l] & m) ? 0 : 4);
                    a += 32;
                    shift += 2;
                    m = (uint8_t)(m << 1);
                }
            }
            const int8_t* aa = aux8;
            const int8_t* qq = q8;
            for (int v = 0; v < 256; ++v)
                aux32[v & 7] += (sc[v >> 4] - 32) * (int)(int16_t)((int)qq[v] * (int)aa[v]);
            const float d = f16_at(blk + 108) * ad[i];
            for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
            continue;
        }
        const bool five = wt == kTypeQ5_K;
        const uint8_t* blk = row + (five ? 176 : 144) * i;
        const uint8_t* q4 = blk + (five ? 48 : 16);
        const uint8_t* hm = blk + 16;
        int8_t* a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < 4; ++j, q4 += 32) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)((q4[l] & 0xF) + (five && (hm[l] & m) ? 16 : 0));
            a += 32;
            m = (uint8_t)(m << 1);
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)((q4[l] >> 4) + (five && (hm[l] & m) ? 16 : 0));
            a += 32;
            m = (uint8_t)(m << 1);
        }
        uint8_t scales[8], mins[8];
        for (int j = 0; j < 8; ++j) kq_scale_min(j, blk + 4, scales + j, mins + j);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += q8[16 * j + l];
            sumi += bs * mins[j / 2];
        }
        const int8_t* aa = aux8;
        const int8_t* qq = q8;
        for (int j = 0; j < 8; ++j) {
            const int32_t scale = scales[j];
            for (int h = 0; h < 4; ++h, qq += 8, aa += 8)
                for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
        }
        const float d = f16_at(blk) * ad[i];
        for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
        const float dmin = f16_at(blk + 2) * ad[i];
        sumf -= dmin * (float)sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    return sumf;
}

// ggml-cpu's generic rows take the row's sum once and scale it at the end: 0.125f for the iq2 formats (their
// decode's (0.5 + s) * 0.25 against the dot's (2s + 1)), 0.25f for IQ3_XXS, 1 for the rest - the library sums
// the same per-block terms and applies the same final step (x * 1.0f is the identity, so the existing types'
// bits do not move)
inline float qrow_tail(uint32_t wt) {
    if (wt == kTypeIQ2_XXS || wt == kTypeIQ2_XS || wt == kTypeIQ2_S) return 0.125f;
    if (wt == kTypeIQ3_XXS) return 0.25f;
    return 1.0f;
}

// IQ4_XS rows against Q8_K activation codes: ggml-cpu's generic vec_dot_iq4_xs_q8_K step for step - per
// 256-block, per 32-value sub-block the two 4-bit-half int dots against kvalues_iq4nl, each scaled by
// d4d8 * (ls - 32) (the four scale bits plus two from scales_h, -32 when read) and added into the row's
// sum in order (two f32 steps a sub-block, not one a block: the sub-blocks' scales differ, so this is a
// row function and not wblock256's per-block shape)
inline float iq4xs_row_dot(const uint8_t* row, size_t in, const int8_t* ac, const float* ad) {
    float sumf = 0;
    for (size_t ibl = 0; ibl < in / 256; ++ibl) {
        const uint8_t* blk = row + ibl * 136;
        const float d4d8 = f16_at(blk) * ad[ibl];
        uint16_t h = (uint16_t)(blk[2] | (blk[3] << 8));
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        const int8_t* q8 = ac + ibl * 256;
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

// a quantised weight row of `in` values against its activation codes / scales (act_quant's): the per-block
// contributions summed in f32 in block order - ggml's vec_dot rows (qrow_tail's final step once a row)
inline float qrow_dot(uint32_t wt, const uint8_t* row, size_t in, const int8_t* ac, const float* ad) {
    if (kquant_lanes(wt)) return kquant_row_dot(wt, row, in, ac, ad);
    if (wt == kTypeIQ4_XS) return iq4xs_row_dot(row, in, ac, ad);
    float acc = 0;
    if (act_q8_K(wt))
        for (size_t b = 0; b < in / 256; ++b) acc += wblock256(wt, row, b, ac + 256 * b, ad[b]);
    else
        for (size_t b = 0; b < in / 32; ++b) acc += wblock32(wt, row, b, ac + 32 * b, ad[b]);
    return acc * qrow_tail(wt);
}
inline size_t act_blocks(uint32_t wt, size_t in) { return act_q8_K(wt) ? in / 256 : in / 32; }

// ---- the matmuls
// y (T, out) = W (out, in) @ x (T, in) with W's activation rounding and, for the quantised weights, the
// exact-int path above.  in a multiple of 32 (256 for Q2_K / IQ3_S).
inline void dense_mm(uint32_t wt, const uint8_t* wraw, size_t in, size_t out, const float* x, float* y, size_t T) {
    if (quantized(wt)) {
        const size_t nb = act_blocks(wt, in);
        std::vector<int8_t> ac(T * in);
        std::vector<float> ad(T * nb);
        for (size_t t = 0; t < T; ++t) act_quant(wt, x + t * in, in, ac.data() + t * in, ad.data() + t * nb);
        for (size_t t = 0; t < T; ++t)
            for (size_t o = 0; o < out; ++o)
                y[t * out + o] = qrow_dot(wt, wraw + o * row_bytes(wt, in), in, ac.data() + t * in, ad.data() + t * nb);
        return;
    }
    std::vector<float> xr(T * in);
    round_act(wt, x, xr.data(), T * in);
    for (size_t t = 0; t < T; ++t)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            const uint8_t* row = wraw + o * (wt == kTypeF32 ? in * 4 : in * 2);
            for (size_t k = 0; k < in; ++k) s += (double)wval(wt, row + k * (wt == kTypeF32 ? 4 : 2)) * xr[t * in + k];
            y[t * out + o] = (float)s;
        }
}

// one expert row set against one input: out[o] = W[o] . v (v rounded per W's type), relu^2 clamped when relu;
// the quantised types take the exact-int path, the rest f64
inline void expert_rows(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const float* v, float* y, bool relu,
                        float clamp) {
    if (quantized(wt)) {
        std::vector<int8_t> ac(in);
        std::vector<float> ad(act_blocks(wt, in));
        act_quant(wt, v, in, ac.data(), ad.data());
        for (size_t o = 0; o < out; ++o) {
            const float acc = qrow_dot(wt, wrow + o * row_bytes(wt, in), in, ac.data(), ad.data());
            if (relu) relu2_one(acc, y + o, clamp);
            else y[o] = acc;
        }
        return;
    }
    std::vector<float> vr(in);
    round_act(wt, v, vr.data(), in);
    for (size_t o = 0; o < out; ++o) {
        const uint8_t* row = wrow + o * row_bytes(wt, in);
        double s = 0;
        for (size_t k = 0; k < in; ++k) s += (double)wval(wt, row + k * (wt == kTypeF32 ? 4 : 2)) * vr[k];
        if (relu) relu2_one((float)s, y + o, clamp);
        else y[o] = (float)s;
    }
}
// one expert's up rows: a = relu2_clamp(W_up[e] . v)
inline void expert_up(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const float* v, float* a, float clamp) {
    expert_rows(wt, wrow, in, out, v, a, true, clamp);
}
// one expert's down rows: slot = W_down[e] . a, a the relu^2 clamped up output
inline void expert_down(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const float* a, float* slot) {
    expert_rows(wt, wrow, in, out, a, slot, false, 0.0f);
}

// ---- the layer
// moe_forward: ref.py's Model.moe on one block.  x is the FFN input (the mixer's read; the shared expert's),
// routed the shortcut stream's read (the router's and the latent path's).  Every MoeResult seam is filled.
inline void moe_forward(const Layer& L, const float* x, const float* routed, size_t T, MoeResult& R) {
    const LayerParams& p = L.p;
    const size_t ne = p.experts, k = p.top_k, dim = p.dim, lat = p.latent, fexp = p.ffn;
    // moe_gpu_run's geometry guards, minus the two the CPU core does not share: k <= 16 is the kernel's
    // picks[16] limit, and F32 / BF16 experts are the CPU core's own.  One check is stricter here: the
    // margin seam below reads an unselected k+1-th expert, so k == ne is rejected (the device computes
    // no margin and admits it)
    if (T == 0 || ne == 0 || k == 0 || k >= ne || dim == 0 || lat == 0 || fexp == 0)
        throw std::runtime_error("nemochonk moe: empty or invalid geometry");
    if (dim % 32 || lat % 32 || fexp % 32)
        throw std::runtime_error("nemochonk moe: the contractions must be multiples of 32");
    if (!type_supported(L.t_gate) || !type_supported(L.t_lat_down) || !type_supported(L.t_lat_up) ||
        !type_supported(L.t_sh_up) || !type_supported(L.t_sh_down) || !type_supported(L.t_up) ||
        !type_supported(L.t_down))
        throw std::runtime_error("nemochonk moe: unsupported weight type");
    if ((act_q8_K(L.t_up) && lat % 256) || (act_q8_K(L.t_down) && fexp % 256) ||
        ((act_q8_K(L.t_gate) || act_q8_K(L.t_lat_down) || act_q8_K(L.t_sh_up)) && dim % 256) ||
        (act_q8_K(L.t_sh_down) && fexp % 256) || (act_q8_K(L.t_lat_up) && lat % 256))
        throw std::runtime_error("nemochonk moe: the Q8_K types (Q2_K / Q3_K / IQ3_S / IQ3_XXS / IQ2_XXS / "
                                 "IQ2_XS / IQ2_S / IQ1_S / IQ4_XS / Q4_K / Q5_K / Q6_K) need their contraction "
                                 "a multiple of 256");
    R.logits.assign(T * ne, 0);
    R.probs.assign(T * ne, 0);
    R.sel.assign(T * ne, 0);
    R.ids.assign(T * k, 0);
    R.weights.assign(T * k, 0);
    R.margin.assign(T, 0);
    R.latent.assign(T * lat, 0);
    R.acc.assign(T * lat, 0);
    R.routed.assign(T * lat, 0);
    R.shared.assign(T * dim, 0);
    R.y.assign(T * dim, 0);

    dense_mm(L.t_gate, L.gate, dim, ne, routed, R.logits.data(), T);
    for (size_t i = 0; i < T * ne; ++i) R.probs[i] = sigmoid_f32(R.logits[i]);
    std::vector<float> srt(ne);
    for (size_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < ne; ++e)
            R.sel[t * ne + e] = (p.bias_in_score_space ? R.probs[t * ne + e] : R.logits[t * ne + e]) + L.bias[e];
        topk_row(R.sel.data() + t * ne, ne, k, R.ids.data() + t * k);
        route_weights(R.probs.data() + t * ne, R.ids.data() + t * k, R.weights.data() + t * k, k, p.routed_scale,
                      p.renorm);
        std::memcpy(srt.data(), R.sel.data() + t * ne, ne * 4);
        std::partial_sort(srt.begin(), srt.begin() + k + 1, srt.end(), std::greater<float>());
        R.margin[t] = srt[k - 1] - srt[k];
    }

    dense_mm(L.t_lat_down, L.lat_down, dim, lat, routed, R.latent.data(), T);

    // the routed experts, grouped over the rows' picks (ref.py's per-expert loop); the slot of a pick lands in
    // acc weighted, in j order
    std::vector<float> a(fexp), slot(lat);
    for (size_t e = 0; e < ne; ++e) {
        const uint8_t* up_e = L.up + row_bytes(L.t_up, fexp * lat) * e;
        const uint8_t* dn_e = L.down + row_bytes(L.t_down, lat * fexp) * e;
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < k; ++j) {
                if (R.ids[t * k + j] != (int32_t)e) continue;
                expert_up(L.t_up, up_e, lat, fexp, R.latent.data() + t * lat, a.data(), p.clamp);
                expert_down(L.t_down, dn_e, fexp, lat, a.data(), slot.data());
                for (size_t i = 0; i < lat; ++i) R.acc[t * lat + i] += slot[i] * R.weights[t * k + j];
            }
    }
    for (size_t t = 0; t < T; ++t)
        rms_norm(R.acc.data() + t * lat, R.routed.data() + t * lat, L.routed_norm, lat, p.eps);

    std::vector<float> si(T * fexp);
    dense_mm(L.t_sh_up, L.sh_up, dim, fexp, x, si.data(), T);
    relu2_clamp(si.data(), si.data(), T * fexp, p.clamp);
    dense_mm(L.t_sh_down, L.sh_down, fexp, dim, si.data(), R.shared.data(), T);

    std::vector<float> ly(T * dim);
    dense_mm(L.t_lat_up, L.lat_up, lat, dim, R.routed.data(), ly.data(), T);
    for (size_t i = 0; i < T * dim; ++i) R.y[i] = R.shared[i] + ly[i];
}

}  // namespace nemochonk::moe