// src/kernels/dp4a_tile_parity.cpp - the Pascal dp4a tiles' arithmetic, pinned on CPU (no CUDA, header-only).
//
// include/saguaro_qfn/kernels/dp4a_mmq.hpp computes one K-quant weight block against a token's q8_1 blocks with word
// operations (nibbles gathered with shifts and masks, 5th-bit planes with per-byte spreads, products through the
// dp4a reference in int32).  Word tricks and GGUF layouts fail silently and multiply, so two independent checks
// run over random blocks and random activation rows:
//
//   1. STRUCTURE: every value's decoded code and FP32 scale, computed from the block by this test's own scalar
//      formulas, reproduces `include/saguaro_qfn/artifact/dequant.hpp`'s float output EXACTLY - that is the dequantizer
//      that loads the model, so agreeing with it block for block IS agreeing with the GGUF.  This is what pins the
//      K-quant value-to-byte orders (the Q4_K/Q5_K one-nibble-per-byte groups, Q5_K's bit-g-of-byte-(v%32) plane,
//      Q6_K's strided halves with `d` last, Q5_1's non-interleaved bit plane).
//   2. CONTRACT: the header's block walk equals this file's scalar walk - the same integer sums taken element by
//      element (int64, order-free), the same FP32 fmaf chain (activation d folded into the group scales, the q
//      term before the min term, groups ascending).  That is the expression the CUDA kernel runs; bit-parity here
//      is what the header comment promises and what the tile's correctness rests on.
//
// Plus `q81_block` against an independent transcription of the quantizer's rules (amax, the FP32 d32 divided in
// double and clamped to [-128, 127], round-half-to-even done with floor/frac rather than nearbyint, the fp16 d and
// the dequantized-sum s), including
// the adversarial regimes the rules were written for: every-code-zero blocks, values quantizing EXACTLY onto the
// .5 boundary, and an amax whose amax/127 is an fp16 SUBNORMAL (where the engine's other fp16 copies flush to zero
// - f16_bits.hpp's comment says why that is a 100% relative error).
#include "saguaro_qfn/kernels/dp4a_mmq.hpp"
#include "saguaro_qfn/artifact/dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace dk = strata::kernels::dp4a;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using strata::fp16_to_fp32;
using strata::read_u16;

constexpr int NK = 5;
const int kBlkBytes[NK] = {dk::block_bytes(dk::KIND_Q4_K), dk::block_bytes(dk::KIND_Q5_K),
                           dk::block_bytes(dk::KIND_Q6_K), dk::block_bytes(dk::KIND_Q5_1),
                           dk::block_bytes(dk::KIND_Q8_0)};   // the header's table - the kernel strides with the
                                                               // same constant, and its .cu asserts it against the
                                                               // ggml-common.h structs
const int kBlkValues[NK] = {256, 256, 256, 32, 32};

int fail(const char* what) {
    std::fprintf(stderr, "dp4a_tile_parity: %s\n", what);
    std::exit(1);
}

uint16_t rnd_h(std::mt19937& rng) {   // a finite, normal fp16: no inf/NaN/subnormal for the WEIGHT scales
    std::uniform_int_distribution<int> exp_(1, 30), man(0, 1023), sgn(0, 1);   // 5-bit exponent, neither 0 nor 31
    return (uint16_t) (sgn(rng) << 15 | exp_(rng) << 10 | man(rng));
}

// ---- (1) STRUCTURE: this test's scalar value decode, per value, against dequant.hpp's floats ----

/// The code of value `v` in the block and its 6-bit group index, as plain byte formulas (the header comment's
/// layouts).  Q6_K returns the raw 6-bit q (the -32 is the walk's, and check_structure applies it too).
int decode(const uint8_t* b, int kind, int v, int* group) {
    switch (kind) {
        case dk::KIND_Q4_K: {
            const int g = v / 32;
            *group = g;
            const uint8_t q = b[16 + 32 * (g / 2) + (v % 32)];
            return (g & 1) ? (q >> 4) : (q & 0xF);
        }
        case dk::KIND_Q5_K: {
            const int g = v / 32;
            *group = g;
            const uint8_t q = b[48 + 32 * (g / 2) + (v % 32)];
            const int nib = (g & 1) ? (q >> 4) : (q & 0xF);
            return nib | (((b[16 + (v % 32)] >> g) & 1u) << 4);
        }
        case dk::KIND_Q6_K: {
            const int g = v / 16;
            *group = g;
            const int h = v / 128, u = v % 128, l = u % 32, c = u / 32;
            const uint8_t ql = b[64 * h + 32 * (c & 1) + l];
            const int nib = (c >= 2) ? (ql >> 4) : (ql & 0xF);
            const uint8_t qh = b[128 + 32 * h + l];
            return nib | (((qh >> (2 * c)) & 3u) << 4);
        }
        case dk::KIND_Q5_1: {
            *group = 0;
            const uint32_t h = (uint32_t) b[4] | ((uint32_t) b[5] << 8) | ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
            if (v < 16) return (b[8 + v] & 0xF) | (int) (((h >> v) & 1u) << 4);
            return (b[8 + v - 16] >> 4) | (int) (((h >> (v - 16 + 16)) & 1u) << 4);
        }
        default: {
            *group = 0;
            return (int) (int8_t) b[2 + v];
        }
    }
}

/// The value's float, in dequant.hpp's own float expressions with the decoded code.
float value_of(const uint8_t* b, int kind, int /*v*/, int code, int group) {
    switch (kind) {
        case dk::KIND_Q4_K:
        case dk::KIND_Q5_K: {
            const float d = fp16_to_fp32(read_u16(b)), mn = fp16_to_fp32(read_u16(b + 2));
            int sc, m;
            dk::qk_scale_min(b + 4, group, sc, m);   // = dequant.hpp's get_scale_min_k4 (checked below by use)
            const float d1 = d * (float) sc, m1 = mn * (float) m;
            return d1 * (float) code - m1;
        }
        case dk::KIND_Q6_K: {
            const float d = fp16_to_fp32(read_u16(b + 208));
            const int8_t sc = (int8_t) b[192 + group];
            return d * (float) sc * (float) (code - 32);
        }
        case dk::KIND_Q5_1: {
            const float d = fp16_to_fp32(read_u16(b)), m = fp16_to_fp32(read_u16(b + 2));
            return (float) code * d + m;
        }
        default: {
            const float d = fp16_to_fp32(read_u16(b));
            return (float) code * d;
        }
    }
}

void check_structure(int kind, const uint8_t* blk, float* wref) {
    switch (kind) {
        case dk::KIND_Q4_K: strata::dequantize_q4_K(blk, wref); break;
        case dk::KIND_Q5_K: strata::dequantize_q5_K(blk, wref); break;
        case dk::KIND_Q6_K: strata::dequantize_q6_K(blk, wref); break;
        case dk::KIND_Q5_1: strata::dequantize_q5_1(blk, wref); break;
        default: strata::dequantize_q8_0(blk, wref); break;
    }
    for (int v = 0; v < kBlkValues[kind]; ++v) {
        int group;
        const int code = decode(blk, kind, v, &group);
        const float e = value_of(blk, kind, v, code, group);
        if (std::memcmp(&wref[v], &e, sizeof(float)) != 0) {
            std::fprintf(stderr, "kind %d v %d: dequant %.9g vs decode %.9g\n", kind, v, wref[v], e);
            fail("a decoded value disagrees with dequant.hpp (structure)");
        }
    }
}

// ---- (2) CONTRACT: the scalar walk with the header's exact FP32 chain ----

float h_at(const uint8_t* p) { return fp16_to_fp32(read_u16(p)); }

float ref_block(int kind, const uint8_t* blk, const uint8_t* aqs) {
    float acc = 0.0f;
    const int* nb = kBlkValues;
    if (kind == dk::KIND_Q5_1 || kind == dk::KIND_Q8_0) {
        const float da = h_at(aqs);
        int64_t i = 0, sa = 0;
        for (int v = 0; v < nb[kind]; ++v) {
            int g;
            const int a = (int) (int8_t) aqs[4 + v];
            i += (int64_t) a * decode(blk, kind, v, &g);
            sa += a;
        }
        if (kind == dk::KIND_Q5_1) {
            acc = fmaf(da * h_at(blk), (float) i, acc);
            acc = fmaf(da * h_at(blk + 2), (float) sa, acc);
        } else {
            acc = fmaf(da * h_at(blk), (float) i, acc);
        }
        return acc;
    }
    if (kind == dk::KIND_Q6_K) {
        const float d = h_at(blk + 208);
        for (int g = 0; g < 16; ++g) {
            const float da = h_at(aqs + (g / 2) * dk::Q81_BYTES);
            int64_t i = 0, sa = 0;
            for (int v = 16 * g; v < 16 * g + 16; ++v) {
                int gg;
                const int a = (int) (int8_t) aqs[(g / 2) * dk::Q81_BYTES + 4 + (g % 2) * 16 + (v - 16 * g)];
                i += (int64_t) a * decode(blk, kind, v, &gg);
                sa += a;
            }
            const float sc = (float) (int8_t) blk[192 + g];
            acc = fmaf(da * (d * sc), (float) (i - 32 * sa), acc);
        }
        return acc;
    }
    const float d = h_at(blk), dmin = h_at(blk + 2);
    for (int g = 0; g < 8; ++g) {
        const float da = h_at(aqs + g * dk::Q81_BYTES);
        int64_t i = 0, sa = 0;
        for (int v = 32 * g; v < 32 * g + 32; ++v) {
            int gg;
            const int a = (int) (int8_t) aqs[g * dk::Q81_BYTES + 4 + (v - 32 * g)];
            i += (int64_t) a * decode(blk, kind, v, &gg);
            sa += a;
        }
        int sc, mn;
        dk::qk_scale_min(blk + 4, g, sc, mn);
        acc = fmaf(da * (d * (float) sc), (float) i, acc);
        acc = fmaf(-(da * (dmin * (float) mn)), (float) sa, acc);
    }
    return acc;
}

void walk_block(int kind, const uint8_t* blk, const uint8_t* aqs, float& acc) {
    dk::block_walk(kind, blk, aqs, acc);   // the kernel's own dispatch, not a test-side copy of it
}

// ---- (3) q81_block against an independent transcription ----

int64_t rne(double v) {   // round-half-to-even with floor/frac, NOT nearbyint
    const double fl = std::floor(v);
    const double fr = v - fl;
    if (fr > 0.5) return (int64_t) fl + 1;
    if (fr < 0.5) return (int64_t) fl;
    return ((int64_t) fl % 2 == 0) ? (int64_t) fl : (int64_t) fl + 1;
}

void ref_q81(const float* x, uint8_t* blk) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    const float d32f = amax / 127.0f;   // the contract's FP32 d32, divided in double (quantize_act.cu rules 1-2)
    int64_t q[32];
    if (amax == 0.0f) {
        for (int i = 0; i < 32; ++i) q[i] = 0;
    } else {
        const double d32 = d32f;
        for (int i = 0; i < 32; ++i) {
            int64_t v = rne((double) x[i] / d32);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            q[i] = v;
        }
    }
    const uint16_t d16 = f16_from_f32(d32f);
    const float d16f = f32_from_f16(d16);
    int64_t sum = 0;
    for (int i = 0; i < 32; ++i) sum += q[i];
    const uint16_t s16 = f16_from_f32((float) sum * d16f);
    blk[0] = (uint8_t) (d16 & 0xFF);
    blk[1] = (uint8_t) (d16 >> 8);
    blk[2] = (uint8_t) (s16 & 0xFF);
    blk[3] = (uint8_t) (s16 >> 8);
    for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) (int8_t) q[i];
}

void random_block(uint8_t* blk, int kind, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_(0, 255);
    for (int i = 0; i < kBlkBytes[kind]; ++i) blk[i] = (uint8_t) byte_(rng);
    if (kind == dk::KIND_Q6_K) {   // d LAST
        const uint16_t d = rnd_h(rng);
        blk[208] = (uint8_t) (d & 0xFF);
        blk[209] = (uint8_t) (d >> 8);
        return;
    }
    const uint16_t d = rnd_h(rng), dm = rnd_h(rng);
    blk[0] = (uint8_t) (d & 0xFF);
    blk[1] = (uint8_t) (d >> 8);
    blk[2] = (uint8_t) (dm & 0xFF);
    blk[3] = (uint8_t) (dm >> 8);
}

std::vector<uint8_t> random_row(std::mt19937& rng, int nblocks) {
    std::vector<uint8_t> row((size_t) nblocks * dk::Q81_BYTES);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x(32);
    for (int b = 0; b < nblocks; ++b) {
        for (int i = 0; i < 32; ++i) x[i] = u(rng);
        dk::q81_block(x.data(), row.data() + (size_t) b * dk::Q81_BYTES);
    }
    return row;
}

}  // namespace

int main() {
    std::mt19937 rng(20261203u);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);

    // ---- q81_block: random rows, then the adversarial regimes ----
    for (int t = 0; t < 20000; ++t) {
        float x[32];
        uint8_t a[36], b[36];
        for (int i = 0; i < 32; ++i) x[i] = u(rng);
        if (t % 7 == 0) for (int i = 0; i < 32; ++i) x[i] = 0.0f;
        dk::q81_block(x, a);
        ref_q81(x, b);
        if (std::memcmp(a, b, 36) != 0) fail("q81_block disagrees with the reference on a random row");
    }
    {
        float x[32];
        uint8_t a[36], b[36];
        // exact .5 boundaries: amax = 127 -> d32 = 1.0 exactly, so every odd-half-integer value quantizes onto a
        // k+0.5 tie and the round-half-to-even rule decides each one
        for (int i = 0; i < 32; ++i) x[i] = ((i % 2) ? 127.0f : (float) (2 * i - 31) * 0.5f);
        dk::q81_block(x, a);
        ref_q81(x, b);
        if (std::memcmp(a, b, 36) != 0) fail("q81_block disagrees with the reference on .5-boundary ties");
        // an fp16-subnormal scale: amax = 2^-20 -> d32 ~ 2^-27 (subnormal); every nonzero code rides on the
        // subnormal d16, which the engine's other fp16 copies flush to zero
        for (int i = 0; i < 32; ++i) x[i] = (i == 3 ? 0.0f : (i % 2 ? 0x1p-20f : -0x1p-24f));
        dk::q81_block(x, a);
        ref_q81(x, b);
        if (std::memcmp(a, b, 36) != 0) fail("q81_block disagrees with the reference on a subnormal scale");
    }

    // ---- structure + contract over random blocks and rows ----
    float wref[256];
    for (int t = 0; t < 4000; ++t) {
        for (int kind = 0; kind < NK; ++kind) {
            uint8_t blk[210];
            random_block(blk, kind, rng);
            check_structure(kind, blk, wref);

            const int nblocks = kBlkValues[kind] / 32;
            std::vector<uint8_t> row = random_row(rng, nblocks);
            float acc = 0.0f;
            walk_block(kind, blk, row.data(), acc);
            const float ref = ref_block(kind, blk, row.data());
            if (std::memcmp(&acc, &ref, sizeof(float)) != 0) {
                std::fprintf(stderr, "kind %d iter %d: walk %.9g ref %.9g (t %d)\n", kind, t, acc, ref, t);
                fail("the block walk disagrees with the scalar walk");
            }
        }
    }

    // qk_scale_min is dequant.hpp's get_scale_min_k4: every (sc, mn) pair round-trips through its bit layout
    {
        std::uniform_int_distribution<int> six(0, 63);
        for (int t = 0; t < 100000; ++t) {
            int g = t % 8;
            int sc = six(rng), mn = six(rng);
            uint8_t s12[12] = {};
            if (g < 4) {
                s12[g] |= (uint8_t) sc;
                s12[g + 4] |= (uint8_t) mn;
            } else {
                s12[g + 4] |= (uint8_t) (sc & 0xF);
                s12[g - 4] |= (uint8_t) ((sc >> 4) << 6);
                s12[g + 4] |= (uint8_t) (mn & 0xF) << 4;
                s12[g] |= (uint8_t) ((mn >> 4) << 6);
            }
            int ds, dm;
            dk::qk_scale_min(s12, g, ds, dm);
            if (ds != sc || dm != mn) fail("qk_scale_min does not invert its own bit layout");
        }
    }

    std::printf("dp4a_tile_parity: OK (q8_1 20000 + 3 adversarial, %d random blocks x 5 kinds x structure+contract,\n"
                "                  100000 scale/min round trips)\n", 4000);
    return 0;
}
