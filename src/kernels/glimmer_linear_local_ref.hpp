// src/kernels/glimmer_linear_local_ref.hpp - THE FROZEN FAMILY-LOCAL VERSION of the GL0.4 linear
// library: models/glimmer/kernels/{linear.hpp, linear_body.inc, linear_cpu.cpp} exactly as GL0.4
// delivered them (the tree before the shared move), under their own namespace (glimmer::kernels),
// made header-only - the public entries `inline`, the body's GL_DEVICE already static inline under
// g++ - and the three files' contents under one #pragma once.
//
// WHY IT EXISTS.  The five shared rows moved to include/saguaro/kernels/ + src/kernels/{cpu,cuda}/ (Q15:
// "what both need goes in the shared registry, not the family"); this snapshot is what
// src/kernels/glimmer_linear_parity.cpp holds the shared CPU backend (maya::kernels,
// src/kernels/cpu/glimmer_linear.cpp) to, bitwise, entry for entry - the move's pin.  It is a
// reference, not code the build runs: do not edit it to follow the shared side.  If the shared side's
// bits must change, this snapshot is what the change is measured against, and the parity test's
// failure is the conversation.
//
// The ggml MIT notice (D-043) rides in the body below, verbatim.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>


#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define GL_DEVICE __host__ __device__ __forceinline__
#else
#define GL_DEVICE static inline
#endif

namespace glimmer::kernels {

/// The stable ggml type ids this library accepts.  The same ids maya::kernels::native_mmvq takes, so a
/// weight tensor's type reaches either backend unchanged.
enum WeightType : int {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ5_0 = 6,
    kQ8_0 = 8,
    kQ3_K = 11,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kIQ4_NL = 20,
    kIQ4_XS = 23,
    kQ2_0 = 42,
};

/// True for a type gemv / gemv_q / embd_norm take.  The capability query only; the entries below throw on
/// an id this returns false for.
inline bool supported(int type) noexcept {
    switch (type) {
        case 0: case 1: case 2: case 6: case 8: case 11: case 12: case 13: case 14: case 20: case 23:
        case 42:
            return true;
        default:
            return false;
    }
}

/// The reduction axis's minimum, per type: 256 for the super-block formats (Q3_K, Q4_K, Q5_K, Q6_K,
/// IQ4_XS), 64 for Q2_0, 32 otherwise.  Glimmer's real dims satisfy all of them (6656 = 26 x 256,
/// 19968 = 78 x 256, 4096, 256).
inline int64_t min_n_in(int type) noexcept {
    switch (type) {
        case 11: case 12: case 13: case 14: case 23: return 256;
        case 42: return 64;
        default: return 32;
    }
}

/// One weight tensor's bytes: n_out rows of n_in elements each, GGUF blocks unmodified.
inline std::size_t weight_bytes(int type, int64_t n_in, int64_t n_out) {
    switch (type) {
        case 0: return (std::size_t) n_in * (std::size_t) n_out * 4;
        case 1: return (std::size_t) n_in * (std::size_t) n_out * 2;
        case 2: case 20: return (std::size_t) (n_in / 32) * 18 * (std::size_t) n_out;
        case 6: return (std::size_t) (n_in / 32) * 22 * (std::size_t) n_out;
        case 8: return (std::size_t) (n_in / 32) * 34 * (std::size_t) n_out;
        case 42: return (std::size_t) (n_in / 64) * 18 * (std::size_t) n_out;
        case 11: return (std::size_t) (n_in / 256) * 110 * (std::size_t) n_out;
        case 23: return (std::size_t) (n_in / 256) * 136 * (std::size_t) n_out;
        case 12: return (std::size_t) (n_in / 256) * 144 * (std::size_t) n_out;
        case 13: return (std::size_t) (n_in / 256) * 176 * (std::size_t) n_out;
        case 14: return (std::size_t) (n_in / 256) * 210 * (std::size_t) n_out;
        default: return 0;
    }
}

// ---- q8_1 activations.  36 bytes per 32 values, no row padding: column j of a (rows, n_in) activation
// starts at (const uint8_t *) xq + j * q8_1_row_bytes(n_in).
inline std::size_t q8_1_row_bytes(std::int64_t n_in) {
    return ((std::size_t) n_in / 32) * 36;
}
inline std::size_t q8_1_bytes(int64_t n_in, std::int64_t rows) {
    return (std::size_t) rows * q8_1_row_bytes(n_in);
}

namespace detail {

// ---- q8_1.  Layout is llama.cpp's and maya::kernels::native_mmvq's Q81Block: the fp16 scale, then the
// fp16 warp sum of the original floats, then the int8 codes - 36 bytes.
struct Q81Block {
    uint16_t d;    ///< fp16 bits of the block scale
    uint16_t sum;  ///< fp16 bits of the clamped warp sum
    int8_t qs[32];
};

GL_DEVICE float q81_d(const Q81Block* b) { return maya::kernels::f32_from_f16(b->d); }

GL_DEVICE float q81_sum(const Q81Block* b) { return maya::kernels::f32_from_f16(b->sum); }

GL_DEVICE float clamp_fp16(float v) { return fmaxf(-65504.0f, fminf(65504.0f, v)); }

// The warp butterfly's add order, exactly: __shfl_xor_sync at 16, 8, 4, 2, 1 over 32 lanes, every lane
// reading the previous round's values.  Every lane lands on the same bits, so lane 0's is the block's
// sum - and reproducing the order here is what makes a block's sum identical on both backends.
GL_DEVICE float butterfly_sum(const float* v) {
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
GL_DEVICE void quantize_q81_block(const float* x, Q81Block* out) {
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
GL_DEVICE void q81_expand(const Q81Block* b, float* out) {
    const float d = q81_d(b);
    for (int i = 0; i < 32; ++i) out[i] = (float) b->qs[i] * d;
}

GL_DEVICE uint16_t rd16(const uint8_t* p) { return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8)); }

// ---- weight blocks.  Each takes one GGUF block of its type and writes its elements in element order.
// Sizes are the pinned commit's: 18 B / 32 (Q4_0, IQ4_NL), 22 / 32 (Q5_0), 34 / 32 (Q8_0), 18 / 64
// (Q2_0), 110 / 256 (Q3_K), 136 / 256 (IQ4_XS), 144 / 256 (Q4_K), 176 / 256 (Q5_K), 210 / 256 (Q6_K).

GL_DEVICE void dequant_f32(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* q = p + i * 4;
        const uint32_t bits = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) |
                            ((uint32_t) q[3] << 24);
        float v;
        __builtin_memcpy(&v, &bits, 4);
        out[i] = v;
    }
}

GL_DEVICE void dequant_q8_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const int8_t* qs = (const int8_t*) (block + 2);
    for (int j = 0; j < 32; ++j) out[j] = (float) qs[j] * d;
}

GL_DEVICE void dequant_q4_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
        out[j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
    }
}

GL_DEVICE void dequant_q5_0(const uint8_t* block, float* out) {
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
GL_DEVICE float iq4_nl_value(int code) {
    static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,     13,   25,   38,   53,   69,   89,   113};
    return (float) kIQ4NL[code];
}

GL_DEVICE void dequant_iq4_nl(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * iq4_nl_value(qs[j] & 0x0F);
        out[j + 16] = d * iq4_nl_value(qs[j] >> 4);
    }
}

GL_DEVICE void dequant_q2_0(const uint8_t* block, float* out) {
    const float d = maya::kernels::f32_from_f16(rd16(block));
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; ++j) {
        const int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        out[j] = (float) (code - 1) * d;
    }
}

// The 6-bit scale / min unpack the K-formats share: the low 4 bits of the second half come from q[j + 4]
// and the high 2 from the low halves' top bits.  It cannot be recalled reliably, so it is written out.
GL_DEVICE void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = (uint8_t) (q[j] & 63);
        m = (uint8_t) (q[j + 4] & 63);
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

GL_DEVICE void dequant_q4_K(const uint8_t* block, float* out) {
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

GL_DEVICE void dequant_q5_K(const uint8_t* block, float* out) {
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

GL_DEVICE void dequant_q6_K(const uint8_t* block, float* out) {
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

GL_DEVICE void dequant_iq4_xs(const uint8_t* block, float* out) {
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

GL_DEVICE uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// Q3_K has no dmin: its 16 six-bit scales are SIGNED with a -32 bias, and they do not fit in 12 bytes
// linearly, so ggml bit-repacks them through three 32-bit masks before use.  The low 2 bits are offset
// by -4 when the high bit is CLEAR, i.e. the correction is negative.  Both details are easy to get
// backwards, which is why this is transcribed rather than recalled.
GL_DEVICE void dequant_q3_K(const uint8_t* block, float* out) {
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

GL_DEVICE void dequant_f16(const uint8_t* p, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = maya::kernels::f32_from_f16(rd16(p + 2 * i));
}

// Elements and bytes per GGUF block.  The element types are not block-structured, so they report the
// whole row and dequant_row treats them as one pass.
GL_DEVICE int64_t block_elems(int type) {
    switch (type) {
        case 2: case 20: case 8: return 32;   // Q4_0, IQ4_NL, Q8_0
        case 6: return 32;                    // Q5_0
        case 42: return 64;                   // Q2_0
        case 11: case 12: case 13: case 14: case 23: return 256;  // Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
        default: return 0;                    // 0 (F32), 1 (F16): element types
    }
}

GL_DEVICE int64_t block_bytes(int type) {
    switch (type) {
        case 2: case 20: return 18;   // Q4_0, IQ4_NL
        case 6: return 22;            // Q5_0
        case 8: return 34;            // Q8_0
        case 42: return 18;           // Q2_0
        case 11: return 110;          // Q3_K
        case 23: return 136;          // IQ4_XS
        case 12: return 144;          // Q4_K
        case 13: return 176;          // Q5_K
        case 14: return 210;          // Q6_K
        default: return 0;
    }
}

GL_DEVICE void dequant_block(int type, const uint8_t* block, float* out) {
    switch (type) {
        case 2: dequant_q4_0(block, out); break;
        case 6: dequant_q5_0(block, out); break;
        case 8: dequant_q8_0(block, out); break;
        case 42: dequant_q2_0(block, out); break;
        case 11: dequant_q3_K(block, out); break;
        case 12: dequant_q4_K(block, out); break;
        case 13: dequant_q5_K(block, out); break;
        case 14: dequant_q6_K(block, out); break;
        case 20: dequant_iq4_nl(block, out); break;
        case 23: dequant_iq4_xs(block, out); break;
        default: break;
    }
}

// One weight row, n elements -> out.  Element types are one pass; the quantised types walk their blocks.
// This is the only place a weight block is interpreted, on either backend.
GL_DEVICE void dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == 0) { dequant_f32(w, out, n); return; }
    if (type == 1) { dequant_f16(w, out, n); return; }
    const int64_t be = block_elems(type), bb = block_bytes(type);
    for (int64_t k = 0; k < n; k += be) dequant_block(type, w + (k / be) * bb, out + k);
}

// ---- the element ops the fused entries share with their unfused compositions, so the two cannot drift.

GL_DEVICE float silu_f(float x) { return (float) ((double) x / (1.0 + std::exp(-(double) x))); }

GL_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-(double) x)); }

// ref.py's rms_norm in ggml-cpu's order: the mean is the double sum of f32 squares over n rounded to
// f32, the scale is 1 / sqrt(mean + eps), and an element is (x * scale) * w.  The weight is applied
// last, which is what makes the weightless post-norm (`rms_norm(y, null, eps) * w`) the same expression
// as the weighted pre-norm.
GL_DEVICE float rms_mean(double ss, int64_t n) { return (float) (ss / (double) n); }

GL_DEVICE float rms_scale(float mean, float eps) { return 1.0f / sqrtf(mean + eps); }

GL_DEVICE float rms_elem(float x, float scale, float w) { return (x * scale) * w; }

}  // namespace detail

namespace {

void require(int type, int64_t n_in) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type))
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " below type " +
                                 std::to_string(type) + "'s minimum " + std::to_string(min_n_in(type)));
    if (n_in % 32 != 0)
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " is not a multiple of 32");
}

// One norm row: the double sum of f32 squares, then f32 (x * scale) * w.  Returned is the scale, so a
// fused caller can keep the row's scale without recomputing it.
float norm_row(const float* x, float* y, const float* w, float eps, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float scale = detail::rms_scale(detail::rms_mean(ss, n), eps);
    for (int64_t i = 0; i < n; ++i)
        y[i] = detail::rms_elem(x[i], scale, w ? w[i] : 1.0f);
    return scale;
}

}  // namespace

inline void quantize_q8_1(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    detail::Q81Block* out = (detail::Q81Block*) xq;
    const int64_t nb = n_in / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const float* src = x + (size_t) r * (size_t) n_in;
        detail::Q81Block* dst = out + (size_t) r * (size_t) nb;
        for (int64_t b = 0; b < nb; ++b) detail::quantize_q81_block(src + b * 32, dst + b);
    }
}

inline void gemv(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
           void* stream) {
    (void) stream;
    require(type, n_in);
    if (rows <= 0) return;
    const std::size_t wr = weight_bytes(type, n_in, 1);
    std::vector<float> wrow((size_t) n_in);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(type, wp + (std::size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const float* xr = x + (size_t) r * (size_t) n_in;
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k) s += (double) wrow[(std::size_t) k] * (double) xr[k];
            y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
        }
    }
}

inline void gemv_q(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
            int64_t rows, void* stream) {
    (void) stream;
    require(type, n_in);
    if (rows <= 0) return;
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = q8_1_row_bytes(n_in);
    std::vector<float> wrow((size_t) n_in), xa(32);
    const uint8_t* wp = (const uint8_t*) w;
    const uint8_t* xp = (const uint8_t*) xq;
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(type, wp + (size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const detail::Q81Block* col = (const detail::Q81Block*) (xp + (size_t) r * xr);
            double s = 0.0;
            for (int64_t b = 0; b < n_in / 32; ++b) {
                detail::q81_expand(col + b, xa.data());
                for (int j = 0; j < 32; ++j) s += (double) wrow[(size_t) (b * 32 + j)] * (double) xa[(std::size_t) j];
            }
            y[(size_t) r * (size_t) n_out + (std::size_t) o] = (float) s;
        }
    }
}

inline void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
              int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_q8_1(x, xq, n_in, rows, stream);
    gemv_q(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

inline void silu_mul(const float* gate, const float* up, float* act, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) act[i] = detail::silu_f(gate[i]) * up[i];
}

inline void swiglu(const float* gate, const float* up, float* act, void* actq, int64_t n, int64_t rows,
             void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_q8_1(act, actq, n, rows, stream);
}

inline void rms_norm(const float* x, const float* w, float eps, int64_t n, int64_t rows, float* y, void* stream) {
    (void) stream;
    if (rows <= 0 || n <= 0) return;
    for (int64_t r = 0; r < rows; ++r)
        norm_row(x + (size_t) r * (size_t) n, y + (size_t) r * (size_t) n, w, eps, n);
}

inline void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n <= 0) return;
    std::vector<float> pa((size_t) n);
    for (int64_t r = 0; r < rows; ++r) {
        const float* yr = y + (size_t) r * (size_t) n;
        const float* xr = xin + (size_t) r * (size_t) n;
        float* rr = res_out + (size_t) r * (size_t) n;
        float* pr = pre + (size_t) r * (size_t) n;
        norm_row(yr, pa.data(), post_w, eps_post, n);
        for (int64_t i = 0; i < n; ++i) rr[i] = pa[(size_t) i] + xr[i];
        norm_row(rr, pr, pre_w, eps, n);
    }
    if (preq != nullptr) quantize_q8_1(pre, preq, n, rows, stream);
}

inline void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, int64_t n_embd,
               int64_t n_tokens, float* out, void* stream) {
    (void) stream;
    require(type, n_embd);
    if (n_tokens <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> row((size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n_tokens; ++t) {
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr, row.data(), n_embd);
        norm_row(row.data(), out + (size_t) t * (size_t) n_embd, nullptr, eps, n_embd);
    }
}

}  // namespace glimmer::kernels
