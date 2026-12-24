// The dense / residual / head kernel library's CPU-side tests (N0.9): the wide residual's read (fused
// RMSNorm + activation rounding) and write, the BF16 / Q8_0 / F32 matmuls with llama.cpp's activation
// rounding, the squared-ReLU tanh-clamp dense FFN and the FP32 head logits - each against an f64
// reference transcribed from tools/nemochonk/ref.py's read / write / mm / relu2_clamp, the rows
// dimension, the rounding's tie and idempotence rules, and the documented no-op contracts.
//
// The f32-vs-f64 bars are the plan's "FP32 tolerances for the exact parts"; the reference's op order
// is ref.py's, so a re-associated sum or a wrong rounding mode lands past the bar.
#include "nemochonk/kernels/hc.hpp"
#include "nemochonk/kernels/mm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nemochonk::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static double g_worst = 0;
static void worst(double& slot, double v) { if (v > slot) slot = v; }

static void fill(std::vector<float>& x, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    for (auto& v : x) v = u(rng);
}

// rel = max |got - want| / max |want| over want's entries (the goldens' rule)
static double rel(const float* got, const std::vector<double>& want) {
    double ma = 0, mw = 0;
    for (size_t k = 0; k < want.size(); ++k) {
        const double e = std::fabs((double) got[k] - want[k]);
        if (e > ma) ma = e;
        mw = std::fmax(mw, std::fabs(want[k]));
    }
    return mw > 0 ? ma / mw : ma;
}

// ---- the reference side: ggml's conversions transcribed (the same rules ref/fixture.hpp pins
// against llama.cpp), and ref.py's op orders

static float ref_bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t b;
    if ((u & 0x7fffffff) > 0x7f800000) b = (uint16_t) ((u >> 16) | 64);
    else b = (uint16_t) ((u + (0x7fff + ((u >> 16) & 1))) >> 16);
    uint32_t v = (uint32_t) b << 16;
    float r;
    std::memcpy(&r, &v, 4);
    return r;
}

static float ref_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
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

static uint16_t ref_f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t) (s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t) (s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000;
        uint32_t sh = (uint32_t) (14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t out = s | ((uint32_t) e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return (uint16_t) out;
}

// gguf.py's q8_0_act: the SIMD activation rounding, dequantised (id = 127/amax, ties to even, an
// f16 scale of 0 zeroes the block)
static void ref_q8_0_act(const float* x, std::vector<double>& y, size_t n) {
    y.resize(n);
    for (size_t b = 0; b < n; b += 32) {
        double amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs((double) x[b + j]));
        const float dh = ref_f16_to_f32(ref_f32_to_f16((float) (amax / 127.0)));
        const float id = amax != 0 ? (float) (127.0 / amax) : 0.0f;
        for (int j = 0; j < 32; ++j)
            y[b + j] = dh != 0 ? (double) std::nearbyint((double) (x[b + j] * id)) * (double) dh : 0.0;
    }
}

static void ref_round_act(const float* x, std::vector<double>& y, size_t n, MmAct act) {
    y.resize(n);
    if (act == MmAct::None) {
        for (size_t i = 0; i < n; ++i) y[i] = x[i];
        return;
    }
    if (act == MmAct::BF16) {
        for (size_t i = 0; i < n; ++i) y[i] = ref_bf16_round(x[i]);
        return;
    }
    ref_q8_0_act(x, y, n);
}

// gguf.py's q8_0_encode (the _ref weight quantizer): rows -> 34-byte blocks each
static std::vector<uint8_t> ref_q8_0_encode(const std::vector<float>& rows, size_t in) {
    std::vector<uint8_t> out;
    for (size_t o = 0; o < rows.size() / in; ++o) {
        const float* x = rows.data() + o * in;
        for (size_t b = 0; b < in / 32; ++b) {
            const float* blk = x + b * 32;
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(blk[j]));
            const float d = amax / 127.0f;
            const float id = d != 0 ? 1.0f / d : 0.0f;
            const uint16_t dh = ref_f32_to_f16(d);
            out.push_back((uint8_t) (dh & 0xff));
            out.push_back((uint8_t) (dh >> 8));
            for (int j = 0; j < 32; ++j) {
                const float v = blk[j] * id;
                const float t = std::trunc(v + std::copysign(0.5f, v));
                out.push_back((uint8_t) (int8_t) (int) t);
            }
        }
    }
    return out;
}

// the dequantised weights the kernel must see: the stored f16 scale times the int8 codes
static std::vector<double> ref_q8_0_deq(const std::vector<uint8_t>& blk, size_t n) {
    std::vector<double> out(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh;
        const uint8_t* p = blk.data() + b * 34;
        std::memcpy(&dh, p, 2);
        const double d = ref_f16_to_f32(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = (double) (int8_t) p[2 + j] * d;
    }
    return out;
}

// ---- f64 references of the kernels (ref.py's op orders)

// read: the f32 stream sum in stream order, then the RMSNorm (double sum, f32 mean / scale / weight),
// then the optional activation rounding of the normed output
static void ref_read_norm(const float* streams, const float* w, const float* nw, std::vector<double>& out,
                          size_t rows, size_t S, size_t E, double eps, MmAct act) {
    out.assign(rows * E, 0.0);
    const float epsf = (float) eps;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<float> s(E), normed(E);
        for (size_t e = 0; e < E; ++e) {
            float v = w[0] * streams[(r * S + 0) * E + e];
            for (size_t k = 1; k < S; ++k) v += w[k] * streams[(r * S + k) * E + e];
            s[e] = v;
        }
        double ss = 0;
        for (size_t e = 0; e < E; ++e) ss += (double) s[e] * (double) s[e];
        const float mean = (float) (ss / (double) E);
        const float inv = 1.0f / std::sqrt((double) (mean + epsf));
        for (size_t e = 0; e < E; ++e) normed[e] = (s[e] * inv) * nw[e];
        if (act == MmAct::Q8_0) {
            std::vector<double> q;
            ref_q8_0_act(normed.data(), q, E);
            for (size_t e = 0; e < E; ++e) out[r * E + e] = q[e];
        } else {
            for (size_t e = 0; e < E; ++e)
                out[r * E + e] = act == MmAct::BF16 ? ref_bf16_round(normed[e]) : (double) normed[e];
        }
    }
}

// write: the f32 mix products summed in double, f32 once, plus the f32 write term
static void ref_write(const float* streams, const float* mix, const float* w, const float* upd,
                      std::vector<double>& out, size_t rows, size_t S, size_t E) {
    out.assign(rows * S * E, 0.0);
    for (size_t r = 0; r < rows; ++r)
        for (size_t s = 0; s < S; ++s)
            for (size_t e = 0; e < E; ++e) {
                double acc = 0;
                for (size_t sp = 0; sp < S; ++sp)
                    acc += (double) (mix[s * S + sp] * streams[(r * S + sp) * E + e]);
                out[(r * S + s) * E + e] = (float) acc + w[s] * upd[r * E + e];
            }
}

// mm: the activations rounded per the weight's type, the weight dequantised exactly, f64 dot
static void ref_mm(const std::vector<double>& Wdeq, const float* x, std::vector<double>& out, size_t rows,
                   size_t out_dim, size_t in_dim, MmAct act) {
    std::vector<double> xr;
    ref_round_act(x, xr, rows * in_dim, act);
    out.assign(rows * out_dim, 0.0);
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < out_dim; ++o) {
            double acc = 0;
            for (size_t k = 0; k < in_dim; ++k)
                acc += Wdeq[o * in_dim + k] * xr[r * in_dim + k];
            out[r * out_dim + o] = acc;
        }
}

// relu2_clamp: ref.py's f32 op order
static float ref_relu2(float x) {
    const float limit = 16.0f;
    x = std::tanh(x * (1.0f / limit)) * limit;
    x = std::fmax(x, 0.0f);
    return x * x;
}

// ---- the checks

static void test_conversions() {
    std::mt19937 rng(7);
    // bf16: ties to even (the values ref_fixture_test pins against ggml)
    std::vector<float> x = {1.00390625f, 1.01171875f, -1.00390625f, 0.0f, 3.1400001f};
    std::vector<float> y(5);
    mm_round_act(x.data(), y.data(), 1, x.size(), MmAct::BF16, nullptr);
    for (size_t i = 0; i < x.size(); ++i) CHECK(y[i] == ref_bf16_round(x[i]), "bf16 round element %zu", i);
    CHECK(y[0] == 1.0f && y[1] == 1.015625f, "bf16 ties to even");

    // q8_0 act: the amax block's scale, the zero block, and the element-wise values
    std::vector<float> q(64);
    for (int i = 0; i < 32; ++i) q[i] = (float) (i - 16) * 0.37f;
    for (int i = 32; i < 64; ++i) q[i] = 0.0f;
    std::vector<float> qy(64);
    mm_round_act(q.data(), qy.data(), 1, 64, MmAct::Q8_0, nullptr);
    const float dh = ref_f16_to_f32(ref_f32_to_f16(5.92f / 127.0f));
    CHECK(qy[0] == -127 * dh && qy[16] == 0 && qy[32] == 0 && qy[63] == 0, "q8_0 block scale + zero block");
    std::vector<double> want;
    ref_q8_0_act(q.data(), want, 64);
    for (int i = 0; i < 64; ++i) CHECK(qy[i] == (float) want[i], "q8_0 element %d", i);

    // ties to even on the grid (amax 127: x * id = x, the .5 ties go to even; the block is zero-padded)
    std::vector<float> t(32, 0.0f);
    t[0] = 127.0f;
    t[1] = 14.5f;
    t[2] = -14.5f;
    t[3] = 15.5f;
    std::vector<float> ty(32, -1.0f);
    mm_round_act(t.data(), ty.data(), 1, 32, MmAct::Q8_0, nullptr);
    CHECK(ty[1] == 14 && ty[2] == -14 && ty[3] == 16 && ty[4] == 0, "q8_0 ties to even");

    // idempotence: rounding twice is rounding once (BF16 and Q8_0)
    std::vector<float> v(96), v1(96), v2(96);
    fill(v, rng, -3.0f, 3.0f);
    mm_round_act(v.data(), v1.data(), 1, 96, MmAct::Q8_0, nullptr);
    mm_round_act(v1.data(), v2.data(), 1, 96, MmAct::Q8_0, nullptr);
    CHECK(v1 == v2, "q8_0 idempotent");
    mm_round_act(v.data(), v1.data(), 1, 96, MmAct::BF16, nullptr);
    mm_round_act(v1.data(), v2.data(), 1, 96, MmAct::BF16, nullptr);
    CHECK(v1 == v2, "bf16 idempotent");

    // None copies (x != y)
    std::vector<float> nc(96, -1.0f);
    mm_round_act(v.data(), nc.data(), 1, 96, MmAct::None, nullptr);
    CHECK(nc == v, "none copies");

    // the no-op contract: Q8_0 with a row that is not a whole number of blocks
    std::vector<float> bad(33, 1.0f), by(33, -1.0f);
    mm_round_act(bad.data(), by.data(), 1, 33, MmAct::Q8_0, nullptr);
    CHECK(std::all_of(by.begin(), by.end(), [](float f) { return f == -1.0f; }), "q8_0 partial row no-op");
}

static void test_mm() {
    std::mt19937 rng(11);
    const size_t out_dim = 7, in_dim = 64, rows = 3;
    std::vector<float> Wf(out_dim * in_dim), x(rows * in_dim);
    fill(Wf, rng, -1.0f, 1.0f);
    fill(x, rng, -2.0f, 2.0f);

    for (MmWeight wt : {MmWeight::F32, MmWeight::BF16, MmWeight::Q8_0}) {
        // the reference's dequantised weights and the activation rounding the type implies
        std::vector<double> Wdeq(out_dim * in_dim);
        for (size_t i = 0; i < Wf.size(); ++i)
            Wdeq[i] = wt == MmWeight::BF16 ? ref_bf16_round(Wf[i]) : Wf[i];
        std::vector<uint8_t> Wq;
        if (wt == MmWeight::Q8_0) {
            Wq = ref_q8_0_encode(Wf, in_dim);
            Wdeq = ref_q8_0_deq(Wq, out_dim * in_dim);
        }
        std::vector<double> want;
        ref_mm(Wdeq, x.data(), want, rows, out_dim, in_dim, mm_act_of(wt));
        std::vector<float> got(rows * out_dim, 0.0f);
        const void* Wp = wt == MmWeight::Q8_0
                             ? (const void*) Wq.data()
                             : (wt == MmWeight::BF16 ? (const void*) Wdeq.data() : (const void*) Wf.data());
        // the BF16 path feeds the reference's rounded weights as raw f32 (the kernel widens BF16
        // storage exactly); encode them back to BF16 bits for the kernel
        std::vector<uint16_t> Wbf;
        if (wt == MmWeight::BF16) {
            Wbf.resize(Wdeq.size());
            for (size_t i = 0; i < Wdeq.size(); ++i) {
                uint32_t u;
                float f = (float) Wdeq[i];
                std::memcpy(&u, &f, 4);
                Wbf[i] = (uint16_t) (u >> 16);
            }
            Wp = (const void*) Wbf.data();
        }
        mm(Wp, wt, x.data(), got.data(), rows, out_dim, in_dim, nullptr);
        double r = rel(got.data(), want);
        worst(g_worst, r);
        CHECK(r <= 1e-6, "mm %d rel %.3g", (int) wt, r);
        // the rows dimension: one row alone gives the same numbers
        std::vector<float> got1(out_dim);
        mm(Wp, wt, x.data() + in_dim, got1.data(), 1, out_dim, in_dim, nullptr);
        for (size_t o = 0; o < out_dim; ++o)
            CHECK(got1[o] == got[out_dim + o], "mm rows %zu element %zu", (size_t) 1, o);
    }

    // the rounding follows the weight's type: a BF16-weight matmul rounds to BF16, not to Q8_0
    {
        // 0.01235: its bf16 rounding differs from its q8_0 rounding (the q8 probe needs a whole
        // 32-block, so the pair sits in a zero-padded one - the amax is unchanged)
        std::vector<float> xw(32, 0.0f);
        xw[0] = 0.01235f;
        xw[1] = -0.00987f;
        std::vector<uint16_t> Wbf = {0x3F80, 0x0000, 0x0000, 0x3F80};   // the identity, BF16 1.0
        std::vector<float> got(2, 0.0f);
        mm(Wbf.data(), MmWeight::BF16, xw.data(), got.data(), 1, 2, 2, nullptr);
        const float b = ref_bf16_round(0.01235f);
        std::vector<double> qv;
        ref_q8_0_act(xw.data(), qv, 32);
        CHECK(got[0] == b, "bf16 weights round activations to bf16");
        CHECK(qv[0] != b && std::fabs((double) got[0] - qv[0]) > 1e-9, "and not the q8_0 rounding");
    }

    // the no-op contract: Q8_0 weights with in_dim not a whole number of blocks
    {
        std::vector<float> got(2, -1.0f);
        mm(nullptr, MmWeight::Q8_0, x.data(), got.data(), 1, 2, 33, nullptr);
        CHECK(got[0] == -1.0f && got[1] == -1.0f, "q8_0 weights partial row no-op");
    }
}

static void test_hc() {
    std::mt19937 rng(23);
    const size_t rows = 2, S = 3, E = 32;
    std::vector<float> streams(rows * S * E), w(S), nw(E);
    fill(streams, rng, -1.5f, 1.5f);
    fill(w, rng, 0.0f, 1.0f);
    fill(nw, rng, 0.9f, 1.1f);
    const double eps = 1e-5;

    for (MmAct act : {MmAct::None, MmAct::BF16, MmAct::Q8_0}) {
        std::vector<double> want;
        ref_read_norm(streams.data(), w.data(), nw.data(), want, rows, S, E, eps, act);
        std::vector<float> got(rows * E, 0.0f);
        hc_read_norm(streams.data(), w.data(), nw.data(), got.data(), rows, S, E, eps, act, nullptr);
        double r = rel(got.data(), want);
        worst(g_worst, r);
        CHECK(r <= 1e-6, "hc_read_norm act %d rel %.3g", (int) act, r);
    }

    // the read is the stream sum then the norm: with equal streams it is w.sum() * stream, normed
    {
        std::vector<float> eq(E);
        for (size_t e = 0; e < E; ++e) eq[e] = (float) (e + 1) * 0.25f;
        std::vector<float> st(S * E);
        for (size_t k = 0; k < S; ++k)
            for (size_t e = 0; e < E; ++e) st[k * E + e] = eq[e];
        std::vector<float> got(E);
        hc_read_norm(st.data(), w.data(), nw.data(), got.data(), 1, S, E, eps, MmAct::None, nullptr);
        const float ws = w[0] + w[1] + w[2];
        double ss = 0;
        for (size_t e = 0; e < E; ++e) {
            const double v = (double) eq[e] * ws;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) E) + (float) eps);
        for (size_t e = 0; e < E; ++e) {
            const float want = ((float) ((double) eq[e] * ws) * inv) * nw[e];
            CHECK(std::fabs(got[e] - want) <= 1e-5 * std::fabs(want) + 1e-6, "equal-streams read element %zu",
                  e);
        }
    }

    // the write: a full (non-diagonal) mix pins the mix[s * S + sp] convention, and the input is
    // untouched (out of place)
    {
        std::vector<float> mix(S * S), ww(S), upd(rows * E);
        fill(mix, rng, -0.5f, 0.5f);
        fill(ww, rng, 0.0f, 2.0f);
        fill(upd, rng, -1.0f, 1.0f);
        std::vector<double> want;
        ref_write(streams.data(), mix.data(), ww.data(), upd.data(), want, rows, S, E);
        const std::vector<float> before = streams;
        std::vector<float> got(rows * S * E, 0.0f);
        hc_write(streams.data(), mix.data(), ww.data(), upd.data(), got.data(), rows, S, E, nullptr);
        double r = rel(got.data(), want);
        worst(g_worst, r);
        CHECK(r <= 1e-6, "hc_write full mix rel %.3g", r);
        CHECK(streams == before, "hc_write leaves its input alone");
    }

    // the write with the shipped diagonal retention: out[s] = mix[s,s] * streams[s] + w[s] * upd
    {
        std::vector<float> mix(S * S, 0.0f), ww(S), upd(rows * E);
        for (size_t s = 0; s < S; ++s) mix[s * S + s] = 0.9f + 0.02f * (float) s;
        fill(ww, rng, 0.0f, 2.0f);
        fill(upd, rng, -1.0f, 1.0f);
        std::vector<float> got(rows * S * E, 0.0f);
        hc_write(streams.data(), mix.data(), ww.data(), upd.data(), got.data(), rows, S, E, nullptr);
        for (size_t r = 0; r < rows; ++r)
            for (size_t s = 0; s < S; ++s)
                for (size_t e = 0; e < E; ++e) {
                    const float want = mix[s * S + s] * streams[(r * S + s) * E + e] + ww[s] * upd[r * E + e];
                    CHECK(std::fabs(got[(r * S + s) * E + e] - want) <= 1e-6, "diagonal write %zu/%zu/%zu", r, s,
                          e);
                }
    }

    // the no-op contract: Q8_0 with E not a whole number of blocks
    {
        std::vector<float> got(3, -1.0f);
        hc_read_norm(streams.data(), w.data(), nw.data(), got.data(), 1, S, 3, eps, MmAct::Q8_0, nullptr);
        CHECK(got[0] == -1.0f, "read q8_0 partial row no-op");
    }
}

static void test_ffn() {
    std::mt19937 rng(37);
    const size_t rows = 2, E = 64, H = 128;
    std::vector<float> x(rows * E), Wup(H * E), Wdown(E * H), scratch(rows * H), got(rows * E, 0.0f);
    fill(x, rng, -1.5f, 1.5f);
    fill(Wup, rng, -0.5f, 0.5f);
    fill(Wdown, rng, -0.5f, 0.5f);

    // relu2_clamp against ref.py's f32 order, at and past the clamp
    {
        std::vector<float> v = {-40.0f, -1.0f, 0.0f, 0.5f, 8.0f, 16.0f, 32.0f, 100.0f, 1e6f};
        std::vector<float> vv = v;
        ffn_relu2_clamp(vv.data(), vv.size(), 16.0f, nullptr);
        for (size_t i = 0; i < v.size(); ++i) {
            const float want = ref_relu2(v[i]);
            CHECK(std::fabs(vv[i] - want) <= 1e-6 * std::fabs(want) + 1e-6, "relu2 element %zu (%g)", i, v[i]);
        }
        CHECK(vv[1] == 0.0f && vv[2] == 0.0f, "relu2 zeroes the negatives");
        CHECK(vv[7] > 255.0f && vv[7] <= 256.0f, "relu2 clamps past the tanh scale");
    }

    // the dense FFN against the f64 composition (BF16 weights: the activations round to BF16 twice -
    // into up and into down)
    {
        std::vector<double> WupD(H * E), WdownD(E * H);
        for (size_t i = 0; i < H * E; ++i) WupD[i] = ref_bf16_round(Wup[i]);
        for (size_t i = 0; i < E * H; ++i) WdownD[i] = ref_bf16_round(Wdown[i]);
        std::vector<double> up, actr, down;
        ref_mm(WupD, x.data(), up, rows, H, E, MmAct::BF16);
        std::vector<float> actf(rows * H);
        for (size_t i = 0; i < rows * H; ++i) actf[i] = ref_relu2((float) up[i]);
        ref_round_act(actf.data(), actr, rows * H, MmAct::BF16);
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < E; ++o) {
                double acc = 0;
                for (size_t k = 0; k < H; ++k) acc += WdownD[o * H + k] * actr[r * H + k];
                down.push_back(acc);
            }
        // the kernel sees the same BF16 values as BF16 storage
        std::vector<uint16_t> WupB(H * E), WdownB(E * H);
        for (size_t i = 0; i < H * E; ++i) {
            uint32_t u;
            float f = (float) WupD[i];
            std::memcpy(&u, &f, 4);
            WupB[i] = (uint16_t) (u >> 16);
        }
        for (size_t i = 0; i < E * H; ++i) {
            uint32_t u;
            float f = (float) WdownD[i];
            std::memcpy(&u, &f, 4);
            WdownB[i] = (uint16_t) (u >> 16);
        }
        ffn_dense(WupB.data(), MmWeight::BF16, WdownB.data(), MmWeight::BF16, x.data(), scratch.data(),
                  got.data(), rows, E, H, nullptr);
        double r = rel(got.data(), down);
        worst(g_worst, r);
        CHECK(r <= 1e-6, "ffn_dense bf16 rel %.3g", r);
    }
}

int main() {
    try {
        test_conversions();
        test_mm();
        test_hc();
        test_ffn();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_dense_test: %d checks, %d failed, worst rel %.3g\n", g_checks, g_fail, g_worst);
    return g_fail ? 1 : 0;
}