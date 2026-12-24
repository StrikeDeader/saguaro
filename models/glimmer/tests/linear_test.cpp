// The linear layers on synthetic tensors: every accepted quant type through a synthetic tensor, the rows
// dimension, the fused entries against the compositions they fuse, and the q8_1 activation format.
//
// GL0.4-shared: this runs the SHARED library (maya::kernels, include/saguaro/kernels/glimmer_linear.hpp +
// src/kernels/cpu/glimmer_linear.cpp) - the five shared rows moved there from models/glimmer/kernels/ and
// the family links them; src/kernels/glimmer_linear_parity.cpp pins the move bitwise against the frozen
// family-local version.
//
// No fixtures: the weights are random blocks and the activations random floats, so this runs wherever the
// library does.  Two references, neither of them this library's own: the decodes are held against
// include/saguaro/artifact/dequant.hpp (the scalar path already validated against ggml), and the fused
// entries against the composition of the entries they fuse.
#include "saguaro/kernels/glimmer_linear.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro/artifact/dequant.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace maya::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

static std::mt19937 g_rng(20261219);

static float urand() { return (float) ((double) (g_rng() % 2000000) / 1000000.0 - 1.0); }

static const int kTypes[] = {0, 1, 2, 6, 8, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 30, 42};
static const int kNTypes = (int) (sizeof(kTypes) / sizeof(kTypes[0]));

static const char* type_name(int t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        case 42: return "Q2_0";
        default: return "?";
    }
}

// maya's scalar decode of one block: the reference this library's own decode is held to.
static void ref_block(int t, const uint8_t* blk, float* out) {
    switch (t) {
        case 2: maya::dequantize_q4_0(blk, out); break;
        case 6: maya::dequantize_q5_0(blk, out); break;
        case 8: maya::dequantize_q8_0(blk, out); break;
        case 42: maya::dequantize_q2_0(blk, out); break;
        case 11: maya::dequantize_q3_K(blk, out); break;
        case 12: maya::dequantize_q4_K(blk, out); break;
        case 13: maya::dequantize_q5_K(blk, out); break;
        case 14: maya::dequantize_q6_K(blk, out); break;
        case 16: maya::dequantize_iq2_xxs(blk, out); break;
        case 18: maya::dequantize_iq3_xxs(blk, out); break;
        case 20: maya::dequantize_iq4_nl(blk, out); break;
        case 21: maya::dequantize_iq3_s(blk, out); break;
        case 22: maya::dequantize_iq2_s(blk, out); break;
        case 23: maya::dequantize_iq4_xs(blk, out); break;
        default: break;
    }
}

// One weight row through maya's decoders, block by block.
static void ref_dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == 0) {
        std::memcpy(out, w, (size_t) n * 4);
        return;
    }
    if (type == 1) {
        maya::dequantize_f16(w, out, (int) n);
        return;
    }
    if (type == 30) {
        maya::dequantize_bf16(w, out, (int) n);
        return;
    }
    const int64_t be = detail::block_elems(type);
    const int64_t bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n; k += be) ref_block(type, w + (k / be) * bb, out + k);
}

// The reference a GEMV row is held to: maya's decode of the weight row against the activation rebuilt
// from its q8_1 blocks, both dotted in double.
static void ref_gemv_q(int type, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in, int64_t n_out,
                        int64_t rows) {
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = q8_1_row_bytes(n_in);
    std::vector<float> wrow((size_t) n_in), xhat((size_t) rows * (size_t) n_in), xa(32);
    for (int64_t r = 0; r < rows; ++r) {
        const detail::Q81Block* col = (const detail::Q81Block*) (xq + (size_t) r * xr);
        for (int64_t b = 0; b < n_in / 32; ++b) {
            const detail::Q81Block* blk = col + b;
            const float d = maya::kernels::f32_from_f16(blk->d);
            for (int j = 0; j < 32; ++j)
                xhat[(size_t) r * (size_t) n_in + (size_t) b * 32 + (size_t) j] = (float) blk->qs[j] * d;
        }
    }
    for (int64_t o = 0; o < n_out; ++o) {
        ref_dequant_row(type, w + (size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k)
                s += (double) wrow[(size_t) k] * (double) xhat[(size_t) r * (size_t) n_in + (size_t) k];
            y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
        }
    }
}

// ---- 1. the type table: what the library accepts, and what each costs
static void test_types() {
    for (int t = 0; t < 64; ++t) {
        bool want = false;
        for (int i = 0; i < kNTypes; ++i)
            if (kTypes[i] == t) want = true;
        CHECK(supported(t) == want, "type %d: supported() = %d, want %d", t, supported(t), want);
    }
    CHECK(!supported(3) && !supported(31) && !supported(99), "an unaccepted type reported as accepted");
    CHECK(min_n_in(12) == 256 && min_n_in(14) == 256 && min_n_in(23) == 256 && min_n_in(42) == 64 &&
              min_n_in(16) == 256 && min_n_in(18) == 256 && min_n_in(21) == 256 && min_n_in(22) == 256 &&
              min_n_in(8) == 32 && min_n_in(0) == 32 && min_n_in(30) == 32,
          "min_n_in");
    CHECK(weight_bytes(12, 256, 1) == 144 && weight_bytes(14, 256, 1) == 210 &&
              weight_bytes(8, 32, 1) == 34 && weight_bytes(2, 32, 1) == 18,
          "weight_bytes of one block");
    CHECK(weight_bytes(16, 256, 1) == 66 && weight_bytes(18, 256, 1) == 98 &&
              weight_bytes(21, 256, 1) == 110 && weight_bytes(22, 256, 1) == 82,
          "weight_bytes of one IQ2 / IQ3 block");
    CHECK(weight_bytes(12, 512, 3) == 3 * 2 * 144, "weight_bytes scales with the rows");
    CHECK(weight_bytes(0, 8, 2) == 64 && weight_bytes(1, 8, 2) == 32 && weight_bytes(30, 8, 2) == 32,
          "weight_bytes of the element types");
}

// ---- 2. this body's decodes against maya's, block for block, on random bytes
static void test_dequant_parity() {
    for (int t = 0; t < kNTypes; ++t) {
        const int t_ = kTypes[t];
        if (t_ == 0 || t_ == 1 || t_ == 30) continue;   // element types are one pass, not blocks
        const int64_t be = detail::block_elems(t_), bb = detail::block_bytes(t_);
        const int64_t nb = 5;
        std::vector<uint8_t> raw((size_t) nb * (size_t) bb);
        for (auto& v : raw) v = (uint8_t) (g_rng() & 0xFF);
        std::vector<float> a((size_t) nb * (size_t) be), b((size_t) nb * (size_t) be);
        for (int64_t i = 0; i < nb; ++i) {
            detail::dequant_block(t_, raw.data() + (size_t) i * (size_t) bb, a.data() + (size_t) i * (size_t) be);
            ref_block(t_, raw.data() + (size_t) i * (size_t) bb, b.data() + (size_t) i * (size_t) be);
        }
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i)
            // a NaN scale decodes to NaN on both sides, and NaN != NaN - so compare for equality, or for
            // both being NaN, which is what "this body agrees with maya's" has to mean here
            if (!(a[i] == b[i]) && !(std::isnan(a[i]) && std::isnan(b[i]))) ++bad;
        CHECK(bad == 0, "%s: %zu of %zu decoded values differ from maya's", type_name(t_), bad, a.size());
    }
    // BF16 is an element type (nc-gl-quant-types): the body's one pass against maya's, on random bits -
    // both do the identical bf16 -> f32 bit manipulation, so they agree value for value (two NaNs count
    // as equal, as in the block loop above)
    {
        const int64_t n = 512;
        std::vector<uint8_t> raw((size_t) n * 2);
        for (auto& v : raw) v = (uint8_t) (g_rng() & 0xFF);
        std::vector<float> a((size_t) n), b((size_t) n);
        detail::dequant_bf16(raw.data(), a.data(), n);
        maya::dequantize_bf16(raw.data(), b.data(), (int) n);
        size_t bad = 0;
        for (int64_t i = 0; i < n; ++i)
            if (!(a[i] == b[i]) && !(std::isnan(a[i]) && std::isnan(b[i]))) ++bad;
        CHECK(bad == 0, "BF16: %zu of %zu decoded values differ from maya's", bad, (size_t) n);
    }
}

// ---- 3. the q8_1 activation format: the scale, the codes and the round trip
static void test_q81() {
    const int64_t n = 256, rows = 3;
    std::vector<float> x((size_t) rows * (size_t) n);
    for (auto& v : x) v = urand() * 4.0f;
    std::vector<uint8_t> xq(q8_1_bytes(n, rows));
    quantize_q8_1(x.data(), xq.data(), n, rows, nullptr);
    CHECK(q8_1_bytes(n, rows) == (size_t) rows * ((size_t) n / 32) * 36, "q8_1_bytes");

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < n / 32; ++b) {
            const float* src = x.data() + (size_t) r * (size_t) n + (size_t) b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(src[i]));
            const float d = std::fmin(amax / 127.0f, 65504.0f);
            const uint8_t* raw = xq.data() + (size_t) r * q8_1_row_bytes(n) + (size_t) b * 36;
            const float got_d = maya::kernels::f32_from_f16((uint16_t) (raw[0] | (raw[1] << 8)));
            CHECK(got_d == maya::kernels::f32_from_f16(maya::kernels::f16_from_f32(d)),
                  "block scale %.9g vs %.9g", got_d, d);
            double want_sum = 0.0;
            for (int i = 0; i < 32; ++i) want_sum += src[i];
            const float got_sum =
                maya::kernels::f32_from_f16((uint16_t) (raw[2] | (raw[3] << 8)));
            CHECK(std::fabs(got_sum - want_sum) <= 1e-2 * (1.0 + std::fabs(want_sum)), "block sum %.6g vs %.6g",
                  got_sum, want_sum);
            for (int i = 0; i < 32; ++i) {
                const float q = amax == 0.0f ? 0.0f : std::roundf(src[i] / d);
                const int want = (int) std::fmin(127.0f, std::fmax(-127.0f, q));
                CHECK((int) (int8_t) raw[4 + i] == want, "block %d code %d: %d vs %d", (int) b, i,
                      (int) (int8_t) raw[4 + i], want);
            }
        }
    }

    std::vector<float> back((size_t) rows * (size_t) n);
    for (int64_t r = 0; r < rows; ++r) {
        const detail::Q81Block* col = (const detail::Q81Block*) (xq.data() + (size_t) r * q8_1_row_bytes(n));
        for (int64_t b = 0; b < n / 32; ++b) detail::q81_expand(col + b, back.data() + (size_t) r * (size_t) n + (size_t) b * 32);
    }
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i)
        worst = std::fmax(worst, std::fabs(back[i] - x[i]));
    CHECK(worst <= 0.05, "q8_1 round trip: worst abs err %.3g", worst);
}

// A synthetic weight tensor of one type.  The payload is random; the block's fp16 scale is pinned to a
// representable value so every decoded block is finite and the comparison below means something.
static void ref_weights(int type, int64_t n_in, int64_t n_out, std::vector<uint8_t>& w) {
    const std::size_t total = weight_bytes(type, n_in, n_out);
    w.assign(total, 0);
    if (type == 0) {
        std::vector<float> f((size_t) n_in * (size_t) n_out);
        for (auto& v : f) v = urand();
        std::memcpy(w.data(), f.data(), total);
        return;
    }
    if (type == 1) {
        std::vector<uint16_t> h((size_t) n_in * (size_t) n_out);
        for (auto& v : h) v = maya::kernels::f16_from_f32(urand());
        std::memcpy(w.data(), h.data(), total);
        return;
    }
    if (type == 30) {
        std::vector<uint16_t> h((size_t) n_in * (size_t) n_out);
        for (auto& v : h) v = maya::kernels::bf16_from_f32(urand());
        std::memcpy(w.data(), h.data(), total);
        return;
    }
    for (auto& v : w) v = (uint8_t) (g_rng() & 0xFF);
    const std::size_t stride = weight_bytes(type, n_in, 1);
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    const uint16_t one = 0x3C00;  // fp16 1.0
    for (int64_t o = 0; o < n_out; ++o) {
        uint8_t* row = w.data() + (size_t) o * stride;
        for (int64_t k = 0; k < n_in; k += be) {
            uint8_t* blk = row + (k / be) * (std::size_t) bb;
            blk[0] = (uint8_t) (one & 0xFF);
            blk[1] = (uint8_t) (one >> 8);
            if (type == 12 || type == 13) {  // Q4_K / Q5_K carry a second fp16 (dmin) at offset 2
                blk[2] = 0;
                blk[3] = 0;
            }
        }
    }
}

// The same for f32 activations: maya's decode against the plain input, in double.
static void ref_gemv(int type, const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out,
                       int64_t rows) {
    const std::size_t wr = weight_bytes(type, n_in, 1);
    std::vector<float> wrow((size_t) n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        ref_dequant_row(type, w + (size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k)
                s += (double) wrow[(size_t) k] * (double) x[(size_t) r * (size_t) n_in + (size_t) k];
            y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
        }
    }
}

static double rel_err(const float* got, const float* want, size_t n, size_t* bad_out,
                      double tol = 1e-9) {
    size_t bad = 0;
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const bool gf = std::isfinite(got[i]), wf = std::isfinite(want[i]);
        if (gf != wf) {
            ++bad;
            continue;
        }
        if (!gf) continue;
        const double e = std::fabs((double) got[i] - (double) want[i]);
        const double sc = std::fmax(1.0, std::fabs((double) want[i]));
        if (e / sc > tol) ++bad;
        worst = std::fmax(worst, e / sc);
    }
    *bad_out = bad;
    return worst;
}

// ---- 4. every accepted type through a synthetic tensor, both activation forms
static void test_gemv_types() {
    const int64_t n_in = 512, n_out = 5, rows = 3;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        std::vector<uint8_t> w;
        ref_weights(t, n_in, n_out, w);
        std::vector<float> x((size_t) rows * (size_t) n_in);
        for (auto& v : x) v = urand();
        std::vector<uint8_t> xq(q8_1_bytes(n_in, rows));
        quantize_q8_1(x.data(), xq.data(), n_in, rows, nullptr);

        std::vector<float> got((size_t) rows * (size_t) n_out), want((size_t) rows * (size_t) n_out);
        gemv_q(t, w.data(), xq.data(), got.data(), n_in, n_out, rows, nullptr);
        ref_gemv_q(t, w.data(), xq.data(), want.data(), n_in, n_out, rows);
        size_t bad = 0;
        const double e1 = rel_err(got.data(), want.data(), got.size(), &bad);
        CHECK(bad == 0, "%s gemv_q: %zu of %zu differ (worst rel %.3g)", type_name(t), bad, got.size(), e1);

        gemv(t, w.data(), x.data(), got.data(), n_in, n_out, rows, nullptr);
        ref_gemv(t, w.data(), x.data(), want.data(), n_in, n_out, rows);
        bad = 0;
        const double e2 = rel_err(got.data(), want.data(), got.size(), &bad);
        CHECK(bad == 0, "%s gemv: %zu of %zu differ (worst rel %.3g)", type_name(t), bad, got.size(), e2);
    }
}

// ---- 5. the rows dimension: a multi-row call must agree with one row at a time, row for row
static void test_rows() {
    const int64_t n_in = 256, n_out = 9, maxr = 16;
    std::vector<uint8_t> w;
    ref_weights(0, n_in, n_out, w);
    std::vector<float> x((size_t) 16 * (size_t) n_in);
    for (auto& v : x) v = urand();
    std::vector<uint8_t> xq(q8_1_bytes(n_in, 16));
    quantize_q8_1(x.data(), xq.data(), n_in, 16, nullptr);

    std::vector<float> one((size_t) n_out), many((size_t) 16 * (size_t) n_out);
    gemv(0, w.data(), x.data(), many.data(), n_in, n_out, maxr, nullptr);
    for (int64_t r = 0; r < maxr; ++r) {
        gemv(0, w.data(), x.data() + (size_t) r * (size_t) n_in, one.data(), n_in, n_out, 1, nullptr);
        for (int64_t o = 0; o < n_out; ++o)
            CHECK(one[(size_t) o] == many[(size_t) r * (size_t) n_out + (size_t) o], "gemv row %d col %d",
                  (int) r, (int) o);
    }

    // the same through the quantised path.  A q8_1 block never spans rows, so quantising one row on its
    // own has to give the same blocks as quantising all sixteen at once.
    std::vector<uint8_t> oneq(q8_1_bytes(n_in, 1));
    gemv_q(0, w.data(), xq.data(), many.data(), n_in, n_out, maxr, nullptr);
    for (int64_t r = 0; r < maxr; ++r) {
        quantize_q8_1(x.data() + (size_t) r * (size_t) n_in, oneq.data(), n_in, 1, nullptr);
        const uint8_t* col = xq.data() + (size_t) r * q8_1_row_bytes(n_in);
        CHECK(std::memcmp(oneq.data(), col, oneq.size()) == 0, "gemv_q row %d: quantised differently",
              (int) r);
        gemv_q(0, w.data(), oneq.data(), one.data(), n_in, n_out, 1, nullptr);
        for (int64_t o = 0; o < n_out; ++o)
            CHECK(one[(size_t) o] == many[(size_t) r * (size_t) n_out + (size_t) o], "gemv_q row %d col %d",
                  (int) r, (int) o);
    }
}

// ---- 5. the fused entries against the composition of the entries they fuse, bitwise
static void test_fused() {
    const int64_t n_in = 256, nq = 8, ng = 6, nk = 4, nv = 4, rows = 2;
    std::vector<uint8_t> wq, wg, wk, wv;
    ref_weights(0, n_in, nq, wq);
    ref_weights(0, n_in, ng, wg);
    ref_weights(0, n_in, nk, wk);
    ref_weights(0, n_in, nv, wv);
    std::vector<float> x((size_t) rows * (size_t) n_in);
    for (auto& v : x) v = urand();

    std::vector<uint8_t> xq(q8_1_bytes(n_in, rows)), xq2(q8_1_bytes(n_in, rows));
    std::vector<float> yq((size_t) rows * nq), yg((size_t) rows * ng), yk((size_t) rows * nk),
        yv((size_t) rows * nv), uq((size_t) rows * nq), ug((size_t) rows * ng), uk((size_t) rows * nk),
        uv((size_t) rows * nv);
    qkv_gate(0, wq.data(), wg.data(), wk.data(), wv.data(), x.data(), xq.data(), yq.data(), yg.data(),
             yk.data(), yv.data(), n_in, nq, ng, nk, nv, rows, nullptr);
    quantize_q8_1(x.data(), xq2.data(), n_in, rows, nullptr);
    CHECK(std::memcmp(xq.data(), xq2.data(), xq.size()) == 0, "qkv_gate quantised differently");
        gemv_q(0, wq.data(), xq2.data(), uq.data(), n_in, nq, rows, nullptr);
        gemv_q(0, wg.data(), xq2.data(), ug.data(), n_in, ng, rows, nullptr);
        gemv_q(0, wk.data(), xq2.data(), uk.data(), n_in, nk, rows, nullptr);
        gemv_q(0, wv.data(), xq2.data(), uv.data(), n_in, nv, rows, nullptr);
    CHECK(std::memcmp(yq.data(), uq.data(), yq.size() * 4) == 0, "qkv_gate's q differs");
    CHECK(std::memcmp(yg.data(), ug.data(), yg.size() * 4) == 0, "qkv_gate's gate differs");
    CHECK(std::memcmp(yk.data(), uk.data(), yk.size() * 4) == 0, "qkv_gate's k differs");
    CHECK(std::memcmp(yv.data(), uv.data(), yv.size() * 4) == 0, "qkv_gate's v differs");

    const int64_t nf = 64;
    std::vector<float> gate((size_t) rows * (size_t) nf), up((size_t) rows * nf), act((size_t) rows * nf),
        act_u((size_t) rows * nf);
    for (auto& v : gate) v = urand() * 3.0f;
    for (auto& v : up) v = urand() * 3.0f;
    std::vector<uint8_t> aq(q8_1_bytes(nf, rows)), aq_u(q8_1_bytes(nf, rows));
    swiglu(gate.data(), up.data(), act.data(), aq.data(), nf, rows, nullptr);
    silu_mul(gate.data(), up.data(), act_u.data(), rows * nf, nullptr);
    quantize_q8_1(act_u.data(), aq_u.data(), nf, rows, nullptr);
    CHECK(std::memcmp(act.data(), act_u.data(), act.size() * 4) == 0, "swiglu's act differs");
    CHECK(std::memcmp(aq.data(), aq_u.data(), aq.size()) == 0, "swiglu's quantised act differs");

    const int64_t m = 128;
    std::vector<float> yy((size_t) rows * (size_t) m), xin((size_t) rows * m), post_w((size_t) m),
        pre_w((size_t) m), res((size_t) rows * m), pre((size_t) rows * m), res_u((size_t) rows * m),
        pre_u((size_t) rows * m), pa((size_t) m);
    for (auto& v : yy) v = urand();
    for (auto& v : xin) v = urand();
    for (auto& v : post_w) v = 1.0f + urand() * 0.1f;
    for (auto& v : pre_w) v = 1.0f + urand() * 0.1f;
    std::vector<uint8_t> pq(q8_1_bytes(m, rows)), pq_u(q8_1_bytes(m, rows));
    sandwich(yy.data(), xin.data(), post_w.data(), pre_w.data(), 1e-8f, 1e-5f, res.data(), pre.data(),
             pq.data(), m, rows, nullptr);
    for (int64_t r = 0; r < rows; ++r) {
        rms_norm(yy.data() + (size_t) r * (size_t) m, post_w.data(), 1e-8f, m, 1, pa.data(), nullptr);
        for (int64_t i = 0; i < m; ++i)
            res_u[(size_t) r * (size_t) m + (size_t) i] =
                pa[(size_t) i] + xin[(size_t) r * (size_t) m + (size_t) i];
        rms_norm(res_u.data() + (size_t) r * (size_t) m, pre_w.data(), 1e-5f, m, 1,
                 pre_u.data() + (size_t) r * (size_t) m, nullptr);
    }
        quantize_q8_1(pre_u.data(), pq_u.data(), m, rows, nullptr);
    CHECK(std::memcmp(res.data(), res_u.data(), res.size() * 4) == 0, "sandwich's residual differs");
    CHECK(std::memcmp(pre.data(), pre_u.data(), pre.size() * 4) == 0, "sandwich's pre-norm differs");
    CHECK(std::memcmp(pq.data(), pq_u.data(), pq.size()) == 0, "sandwich's quantise differs");
}

// ---- 6. the embedding read: the row dequantized on the host, then the weightless RMS-norm
static void test_embd() {
    const float eps = 1e-5f;
    for (int ti = 0; ti < kNTypes; ++ti) {
        const int t = kTypes[ti];
        const int64_t n_embd = 256, vocab = 40;
        std::vector<uint8_t> w;
        ref_weights(t, n_embd, vocab, w);
        const std::int32_t toks[5] = {3, 1, 39, 0, 17};
        std::vector<float> out((size_t) 5 * (size_t) n_embd);
        embd_norm(t, w.data(), toks, eps, n_embd, 5, out.data(), nullptr);

        const std::size_t wr = weight_bytes(t, n_embd, 1);
        std::vector<float> row((size_t) n_embd), want((size_t) 5 * (size_t) n_embd);
        for (int64_t i = 0; i < 5; ++i) {
            ref_dequant_row(t, w.data() + (size_t) toks[i] * wr, row.data(), n_embd);
            double ss = 0.0;
            for (int64_t k = 0; k < n_embd; ++k) ss += (double) row[(size_t) k] * (double) row[(size_t) k];
            const float mean = (float) (ss / (double) n_embd);
            const float scale = 1.0f / std::sqrt((double) mean + (double) eps);
            for (int64_t k = 0; k < n_embd; ++k)
                want[(size_t) i * (size_t) n_embd + (size_t) k] = row[(size_t) k] * scale;
        }
        size_t bad = 0;
        const double e = rel_err(out.data(), want.data(), out.size(), &bad, 1e-5);
        CHECK(bad == 0, "%s embd_norm: %zu of %zu differ (worst rel %.3g)", type_name(t), bad, out.size(), e);
    }
}

int main() {
    test_types();
    test_dequant_parity();
    test_q81();
    test_gemv_types();
    test_rows();
    test_fused();
    test_embd();
    std::printf("glimmer_linear_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
