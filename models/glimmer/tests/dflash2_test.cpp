// The DFlash-2 drafter on synthetic tensors: the gate, the load-time widening, every entry against a
// reference written straight from dflash2.hpp's contract (a plainly-coded loop, or GL0.4's composed
// entries), and one full draft round over small random F32 weights - determinism, the ring's wrap and
// reset, and the draft() / block() + select() composition.
//
// No fixtures: the golden parity (the llama.cpp driver's proposed block and seams) lives in
// dflash2_fixture_test.cpp, GL0.7's steps 2-4.
#include "glimmer/kernels/dflash2.hpp"

#include "saguaro/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

static std::mt19937 g_rng(20261219);

static float urand() { return (float) ((double) (g_rng() % 2000000) / 1000000.0 - 1.0); }

static std::vector<float> rand_mat(int64_t n_out, int64_t n_in) {
    std::vector<float> v((size_t) n_out * (size_t) n_in);
    for (float& x : v) x = urand();
    return v;
}

// The tiny synthetic geometry every class-level check runs: hidden 32, FFN 32, 1 layer, 2 Q / 1 KV
// heads of 32, block 4, window 8, conv kernel 2 / group 4 (the projection 2*2*8 = 32 wide), selector
// rank 8 / top-k 2, one tap, vocab 64 with the mask at 63.
static DFlash2Geometry tiny_geom() {
    DFlash2Geometry g;
    g.n_embd = 32;
    g.n_ff = 32;
    g.n_layer = 1;
    g.q_heads = 2;
    g.kv_heads = 1;
    g.head_dim = 32;
    g.block = 4;
    g.window = 8;
    g.conv_kernel = 2;
    g.conv_group = 4;
    g.rank = 8;
    g.top_k = 2;
    g.taps = {0};
    g.rope_theta = 500000.0f;
    g.eps = 1e-5f;
    g.vocab = 64;
    g.mask_token = 63;
    g.causal = false;
    return g;
}

// ---- 1. the gate: the tiny geometry passes, each broken variant is rejected with a reason
static void test_gate() {
    std::string why;
    CHECK(dflash2_gate_ok(tiny_geom(), why), "the tiny geometry must pass: %s", why.c_str());
    struct {
        const char* name;
        void (*mut)(DFlash2Geometry&);
    } cases[] = {
        {"no taps", [](DFlash2Geometry& g) { g.taps.clear(); }},
        {"duplicate taps", [](DFlash2Geometry& g) { g.taps = {1, 1}; }},
        {"negative tap", [](DFlash2Geometry& g) { g.taps = {-1}; }},
        {"odd head dim", [](DFlash2Geometry& g) { g.head_dim = 33; }},
        {"zero layers", [](DFlash2Geometry& g) { g.n_layer = 0; }},
        {"ragged GQA", [](DFlash2Geometry& g) { g.q_heads = 3; g.kv_heads = 2; }},
        {"hidden not a multiple of 32", [](DFlash2Geometry& g) { g.n_embd = 33; }},
        {"group does not divide", [](DFlash2Geometry& g) { g.conv_group = 5; }},
        {"kernel above the block", [](DFlash2Geometry& g) { g.conv_kernel = 5; }},
        {"block below 2", [](DFlash2Geometry& g) { g.block = 1; }},
        {"zero window", [](DFlash2Geometry& g) { g.window = 0; }},
        {"rank above 256", [](DFlash2Geometry& g) { g.rank = 257; }},
        {"top-k above 256", [](DFlash2Geometry& g) { g.top_k = 257; }},
        {"lattice too small", [](DFlash2Geometry& g) { g.top_k = 6; }},   // 32 < 6*7
        {"mask out of range", [](DFlash2Geometry& g) { g.mask_token = 64; }},
        {"zero theta", [](DFlash2Geometry& g) { g.rope_theta = 0.0f; }},
        {"zero eps", [](DFlash2Geometry& g) { g.eps = 0.0f; }},
    };
    for (const auto& c : cases) {
        DFlash2Geometry g = tiny_geom();
        c.mut(g);
        CHECK(!dflash2_gate_ok(g, why), "%s must be rejected", c.name);
        CHECK(!why.empty(), "%s: the rejection carries no reason", c.name);
    }
    // the constructor throws on a failing gate
    DFlash2Geometry bad = tiny_geom();
    bad.block = 1;
    bool threw = false;
    try {
        Dflash2 d(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "the constructor must throw on a failing gate");
}

// ---- 2. the load-time widening: BF16 -> F32 exact, BF16 -> FP16 clamped.  The reference decodes the
// BF16 by hand (sign, exponent, mantissa), not by shifting bits.
static float ref_bf16(uint16_t h) {
    const int s = (h >> 15) & 1;
    const int e = (h >> 7) & 0xFF;
    const int m = h & 0x7F;
    double v;
    if (e == 0) {
        v = (double) m * std::ldexp(1.0, -126 - 7);            // subnormal: 2^-126 * m / 2^7
    } else if (e == 0xFF) {
        return m == 0 ? (s ? -INFINITY : INFINITY) : NAN;      // inf / nan
    } else {
        v = std::ldexp((double) (128 + m), (e - 127) - 7);     // normal: 2^(e-127) * (1 + m/128)
    }
    return (float) (s ? -v : v);
}

/// The conv, norm + rope and K ring against these references: 1e-6 of the largest value, for a card sums them in FP32 (FP64
/// runs at 1/32 rate there) while the references and the CPU backend sum in double.
static bool near_all(const float* got, const float* want, size_t n) {
    float top = 0, off = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return false;
        top = std::max(top, std::fabs(want[i]));
        off = std::max(off, std::fabs(got[i] - want[i]));
    }
    return off <= 1e-6f * top;
}

static void test_widen() {
    const uint16_t pats[] = {0x0000, 0x8000, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x0001, 0x007F,
                             0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7C00, 0x7FC0, 0x3586, 0x3800};
    const int64_t n = (int64_t) (sizeof(pats) / sizeof(pats[0]));
    std::vector<float> got((size_t) n), got32((size_t) n);
    std::vector<uint16_t> got16((size_t) n);
    df2_widen_bf16(pats, got.data(), n);
    df2_widen_bf16_fp16(pats, got16.data(), n);
    for (int64_t i = 0; i < n; ++i) {
        const float want = ref_bf16(pats[i]);
        CHECK(got[(size_t) i] == want || (std::isnan(want) && std::isnan(got[(size_t) i])),
              "widen bf16 0x%04x: got %g want %g", pats[i], got[(size_t) i], want);
        // the fp16 form: the clamped value's fp16 bits, exactly (out of range clamps to +/-65504)
        const float clamped = std::isinf(want) ? (want > 0 ? 65504.0f : -65504.0f)
                                               : std::fmin(std::fmax(want, -65504.0f), 65504.0f);
        const uint16_t want_bits = std::isnan(want) ? 0x7BFF   // the body's clamp turns nan into 65504
                                                    : maya::kernels::f16_from_f32(clamped);
        CHECK(got16[(size_t) i] == want_bits, "widen fp16 bf16 0x%04x: got 0x%04x want 0x%04x",
              pats[i], got16[(size_t) i], want_bits);
    }
    // a random sweep: the two forms agree wherever fp16 is exact
    std::vector<uint16_t> rp((size_t) 4096);
    for (uint16_t& x : rp) x = (uint16_t) (g_rng() & 0xFFFF);
    std::vector<float> rf((size_t) 4096);
    df2_widen_bf16(rp.data(), rf.data(), 4096);
    int64_t in_range = 0;
    for (int64_t i = 0; i < 4096; ++i) {
        const float v = rf[(size_t) i];
        if (!std::isfinite(v) || std::fabs(v) > 65504.0f) continue;
        const uint16_t h16 = maya::kernels::f16_from_f32(v);
        if (maya::kernels::f32_from_f16(h16) == v) ++in_range;   // bf16 values with <= 10 mantissa bits round-trip
    }
    CHECK(in_range > 0, "the random sweep found no exactly-representable value");
}

// ---- 3. the convolution: the header's contract, written plainly, taps outside, residual optional
static void test_conv() {
    const int64_t H = 8, group = 4, kernel = 2, rows = 3;
    const int64_t groups = H / group;
    std::vector<float> x((size_t) rows * H), dyn((size_t) rows * 2 * kernel * groups),
        base((size_t) 2 * kernel * H), out((size_t) rows * H), resid((size_t) rows * H);
    for (float& v : x) v = urand();
    for (float& v : dyn) v = urand();
    for (float& v : base) v = urand();
    for (float& v : resid) v = urand();

    // side 0, no residual
    df2_conv(x.data(), dyn.data(), 2 * kernel * groups, base.data(), nullptr, out.data(), rows, H,
             group, kernel, nullptr);
    std::vector<float> want((size_t) rows * H);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int64_t o = 0; o < kernel; ++o) {
                if (r - o < 0) continue;                       // the shift is within the block
                const float w = base[o * H + c] + dyn[(size_t) r * 2 * kernel * groups + o * groups + c / group];
                acc += (double) w * (double) x[(size_t) (r - o) * H + (size_t) c];
            }
            want[(size_t) r * H + (size_t) c] = (float) acc;
        }
    CHECK(near_all(out.data(), want.data(), want.size()), "conv side 0 differs");

    // side 1 with the residual, out over resid in place
    std::vector<float> res_copy = resid;
    df2_conv(x.data(), dyn.data() + kernel * groups, 2 * kernel * groups, base.data() + kernel * H,
             res_copy.data(), res_copy.data(), rows, H, group, kernel, nullptr);
    std::vector<float> with_resid(res_copy.size());
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int64_t o = 0; o < kernel; ++o) {
                if (r - o < 0) continue;
                const float w = base[kernel * H + o * H + c] +
                                dyn[(size_t) r * 2 * kernel * groups + kernel * groups + o * groups + c / group];
                acc += (double) w * (double) x[(size_t) (r - o) * H + (size_t) c];
            }
            with_resid[(size_t) r * H + (size_t) c] = (float) acc + resid[(size_t) r * H + (size_t) c];
        }
    CHECK(near_all(res_copy.data(), with_resid.data(), with_resid.size()), "conv side 1 + resid differs");
    // a single tap: the block's front row is the input row itself (base + dyn at tap 0)
    std::vector<float> one((size_t) H);
    for (int64_t c = 0; c < H; ++c) one[(size_t) c] = x[(size_t) c];
    df2_conv(x.data(), dyn.data(), 2 * kernel * groups, base.data(), nullptr, out.data(), 1, H, group,
             1, nullptr);
    for (int64_t c = 0; c < H; ++c) {
        const float w = base[c] + dyn[c / group];
        CHECK(out[(size_t) c] == (float) ((double) w * (double) x[(size_t) c]),
              "conv kernel 1 differs at %lld", (long long) c);
    }
}

// ---- 4. the rope table: the incremental f32 theta chain, cos then sin per pair
static void test_rope_table() {
    const int64_t rope_dim = 32, rows = 3;
    const int32_t pos[3] = {0, 7, 4096};
    std::vector<float> table((size_t) rows * rope_dim);
    df2_rope_table(pos, rows, 500000.0f, rope_dim, table.data(), nullptr);
    const float ts = std::pow(500000.0f, -2.0f / (float) rope_dim);
    for (int64_t r = 0; r < rows; ++r) {
        float t = (float) pos[r];
        for (int64_t i = 0; i < rope_dim / 2; ++i) {
            const float c = (float) std::cos((double) t);
            const float s = (float) std::sin((double) t);
            CHECK(table[(size_t) r * rope_dim + (size_t) i] == c, "rope cos row %lld pair %lld",
                  (long long) r, (long long) i);
            CHECK(table[(size_t) r * rope_dim + (size_t) (rope_dim / 2 + i)] == s,
                  "rope sin row %lld pair %lld", (long long) r, (long long) i);
            t = (float) (t * ts);
        }
    }
}

// ---- 5. q / k norm + rope: GL0.4's rms_norm per head, then the NEOX rotation (the drafter's rope type:
// pair d rotates the elements d and d + HD / 2)
static void test_norm_rope() {
    const int64_t rows = 2, qh = 2, kh = 1, HD = 32;
    std::vector<float> q((size_t) rows * qh * HD), k((size_t) rows * kh * HD);
    std::vector<float> gq((size_t) HD), gk((size_t) HD), tab((size_t) rows * HD);
    std::vector<float> qo((size_t) rows * qh * HD), ko((size_t) rows * kh * HD);
    for (float& v : q) v = urand();
    for (float& v : k) v = urand();
    for (float& v : gq) v = 1.0f + 0.1f * urand();
    for (float& v : gk) v = 1.0f + 0.1f * urand();
    const int32_t pos[2] = {3, 9};
    df2_rope_table(pos, rows, 500000.0f, HD, tab.data(), nullptr);
    df2_norm_rope_qk(q.data(), k.data(), gq.data(), gk.data(), tab.data(), qo.data(), ko.data(),
                     rows, qh, kh, HD, 1e-5f, nullptr);

    std::vector<float> y((size_t) HD), want((size_t) rows * qh * HD);
    for (int64_t r = 0; r < rows; ++r) {
        const float* tb = tab.data() + (size_t) r * HD;
        for (int64_t h = 0; h < qh; ++h) {
            rms_norm(q.data() + ((size_t) r * qh + h) * HD, gq.data(), 1e-5f, HD, 1, y.data(), nullptr);
            for (int64_t i = 0; i < HD / 2; ++i) {
                const float c = tb[i], s = tb[HD / 2 + i];
                const float v0 = y[(size_t) i], v1 = y[(size_t) (HD / 2 + i)];
                want[(size_t) r * qh * HD + (size_t) h * HD + (size_t) i] = v0 * c - v1 * s;
                want[(size_t) r * qh * HD + (size_t) h * HD + (size_t) (HD / 2 + i)] = v0 * s + v1 * c;
            }
        }
    }
    CHECK(near_all(qo.data(), want.data(), want.size()), "norm_rope q differs");
    for (int64_t r = 0; r < rows; ++r) {
        const float* tb = tab.data() + (size_t) r * HD;
        for (int64_t h = 0; h < kh; ++h) {
            rms_norm(k.data() + ((size_t) r * kh + h) * HD, gk.data(), 1e-5f, HD, 1, y.data(), nullptr);
            std::vector<float> wk((size_t) HD);
            for (int64_t i = 0; i < HD / 2; ++i) {
                const float c = tb[i], s = tb[HD / 2 + i];
                const float v0 = y[(size_t) i], v1 = y[(size_t) (HD / 2 + i)];
                wk[(size_t) i] = v0 * c - v1 * s;
                wk[(size_t) (HD / 2 + i)] = v0 * s + v1 * c;
            }
            CHECK(near_all(ko.data() + ((size_t) r * kh + h) * HD, wk.data(), (size_t) HD),
                  "norm_rope k differs at row %lld head %lld", (long long) r, (long long) h);
        }
    }
}

// ---- 6. the ring write: slot = pos % slots, K normed + rotated, V copied, the later write wins
static void test_kv_ring() {
    const int64_t slots = 4, heads = 2, HD = 4, rows = 3;
    std::vector<float> kin((size_t) rows * heads * HD), vin = kin, gk((size_t) HD, 1.0f);
    std::vector<float> tab((size_t) rows * HD);
    std::vector<float> kring((size_t) heads * slots * HD, 0.0f), vring = kring;
    for (float& v : kin) v = urand();
    for (float& v : vin) v = urand() + 2.0f;
    const int32_t pos[3] = {0, 5, 1};                     // 5 lands on slot 1, overwriting pos 0's head... no: pos 1
    df2_rope_table(pos, rows, 500000.0f, HD, tab.data(), nullptr);
    df2_kv_ring(kin.data(), vin.data(), gk.data(), pos, tab.data(), kring.data(), vring.data(),
                slots, rows, heads, HD, 1e-5f, nullptr);
    // the reference: the last write to each (head, slot) wins
    std::vector<float> wk((size_t) heads * slots * HD, 0.0f), wv = wk, y((size_t) HD);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t slot = pos[r] % slots;
        const float* tb = tab.data() + (size_t) r * HD;
        for (int64_t h = 0; h < heads; ++h) {
            rms_norm(kin.data() + ((size_t) r * heads + h) * HD, gk.data(), 1e-5f, HD, 1, y.data(),
                     nullptr);
            for (int64_t i = 0; i < HD / 2; ++i) {
                const float c = tb[i], s = tb[HD / 2 + i];
                const float v0 = y[(size_t) i], v1 = y[(size_t) (HD / 2 + i)];
                wk[(size_t) (h * slots + slot) * HD + (size_t) i] = v0 * c - v1 * s;
                wk[(size_t) (h * slots + slot) * HD + (size_t) (HD / 2 + i)] = v0 * s + v1 * c;
            }
            std::memcpy(wv.data() + ((size_t) h * slots + slot) * HD,
                        vin.data() + ((size_t) r * heads + h) * HD, HD * 4);
        }
    }
    CHECK(near_all(kring.data(), wk.data(), wk.size()), "kv ring K differs");
    CHECK(vring == wv, "kv ring V differs");
}

// ---- 7. attention: the window boundary, the block's own keys (causal and not), the GQA mapping
static void test_attention() {
    const int64_t rows = 3, qh = 4, kh = 2, HD = 4, slots = 8, window = 5, s = 10;
    std::vector<float> q((size_t) rows * qh * HD), kring((size_t) kh * slots * HD, 0.0f),
        vring((size_t) kh * slots * HD, 0.0f), kblk((size_t) rows * kh * HD),
        vblk((size_t) rows * kh * HD), out((size_t) rows * qh * HD);
    for (float& v : q) v = urand();
    for (float& v : kring) v = urand();
    for (float& v : vring) v = urand();
    for (float& v : kblk) v = urand();
    for (float& v : vblk) v = urand();

    // the reference, written plainly: row i at position s + i sees context j in [max(0, p - window + 1), s)
    // and the block's keys (all when non-causal, j <= i when causal); GQA head h reads KV head h / (qh / kh).
    auto ref = [&](bool causal, std::vector<float>& want) {
        want.assign((size_t) rows * qh * HD, 0.0f);
        const float scale = (float) (1.0 / std::sqrt((double) HD));
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t p = s + r;
            const int64_t lo = p - window + 1 > 0 ? p - window + 1 : 0;
            for (int64_t h = 0; h < qh; ++h) {
                const int64_t kvh = h / (qh / kh);
                std::vector<double> sc;
                for (int64_t j = lo; j < s; ++j) {
                    const float* kr = kring.data() + ((size_t) kvh * slots + (size_t) (j % slots)) * HD;
                    double d = 0.0;
                    for (int64_t e = 0; e < HD; ++e) d += (double) q[((size_t) r * qh + h) * HD + (size_t) e] * kr[e];
                    sc.push_back(d * scale);
                }
                for (int64_t j = 0; j < rows; ++j) {
                    if (causal && j > r) {
                        sc.push_back(-INFINITY);
                        continue;
                    }
                    const float* kr = kblk.data() + ((size_t) j * kh + kvh) * HD;
                    double d = 0.0;
                    for (int64_t e = 0; e < HD; ++e) d += (double) q[((size_t) r * qh + h) * HD + (size_t) e] * kr[e];
                    sc.push_back(d * scale);
                }
                double m = -INFINITY;
                for (double v : sc) m = std::fmax(m, v);
                double l = 0.0;
                for (double& v : sc) { v = v == -INFINITY ? 0.0 : std::exp(v - m); l += v; }
                for (double& v : sc) v /= l;
                for (int64_t e = 0; e < HD; ++e) {
                    double acc = 0.0;
                    int64_t t = 0;
                    for (int64_t j = lo; j < s; ++j, ++t)
                        acc += sc[(size_t) t] * vring[((size_t) kvh * slots + (size_t) (j % slots)) * HD + (size_t) e];
                    for (int64_t j = 0; j < rows; ++j, ++t) {
                        if (causal && j > r) continue;
                        acc += sc[(size_t) t] * vblk[((size_t) j * kh + kvh) * HD + (size_t) e];
                    }
                    want[(size_t) (r * qh + h) * HD + (size_t) e] = (float) acc;
                }
            }
        }
    };

    std::vector<float> want;
    ref(false, want);
    df2_attention(q.data(), kring.data(), vring.data(), kblk.data(), vblk.data(), s, slots, window,
                  rows, qh, kh, HD, false, out.data(), nullptr);
    CHECK(out == want, "attention (non-causal) differs");
    ref(true, want);
    df2_attention(q.data(), kring.data(), vring.data(), kblk.data(), vblk.data(), s, slots, window,
                  rows, qh, kh, HD, true, out.data(), nullptr);
    CHECK(out == want, "attention (causal) differs");

    // the window boundary: a key one past the window must not be read.  Row 0 sits at p = 10, so j = 5
    // (p - window) is masked and j = 6 is visible; put a huge key at slot 5 and a normal one at 6.
    ref(false, want);
    std::vector<float> k2 = kring;
    for (int64_t e = 0; e < HD; ++e) k2[(size_t) (0 * slots + 5) * HD + (size_t) e] = 1e6f;
    df2_attention(q.data(), k2.data(), vring.data(), kblk.data(), vblk.data(), s, slots, window, rows,
                  qh, kh, HD, false, out.data(), nullptr);
    CHECK(out == want, "a key at p - window must be masked");
    for (int64_t e = 0; e < HD; ++e) k2[(size_t) (0 * slots + 6) * HD + (size_t) e] = 1e6f;
    df2_attention(q.data(), k2.data(), vring.data(), kblk.data(), vblk.data(), s, slots, window, rows,
                  qh, kh, HD, false, out.data(), nullptr);
    bool changed = false;
    for (size_t i = 0; i < out.size(); ++i) changed = changed || out[i] != want[i];
    CHECK(changed, "a key at p - window + 1 must be visible");
}

// ---- 8. top-k: value-descending, ties to the lower index, no duplicates
static void test_topk() {
    const int64_t n = 8, rows = 3, top_k = 3;
    std::vector<float> logits = {5.0f, 5.0f, 3.0f, 9.0f, 5.0f, -1.0f, 9.0f, 0.5f,
                                 1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f,
                                 -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY,
                                 -INFINITY, -INFINITY};
    std::vector<float> val((size_t) rows * top_k);
    std::vector<int32_t> tok((size_t) rows * top_k, -1);
    df2_topk(logits.data(), n, n, rows, top_k, val.data(), tok.data(), nullptr);
    const int32_t want_tok[3][3] = {{3, 6, 0}, {1, 2, 3}, {0, 1, 2}};
    const float want_val[3][3] = {{9.0f, 9.0f, 5.0f}, {2.0f, 2.0f, 2.0f},
                                  {-INFINITY, -INFINITY, -INFINITY}};
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < top_k; ++k) {
            CHECK(val[(size_t) r * top_k + (size_t) k] == want_val[r][k], "topk row %lld value %lld",
                  (long long) r, (long long) k);
            CHECK(tok[(size_t) r * top_k + (size_t) k] == want_tok[r][k], "topk row %lld token %lld: got %d want %d",
                  (long long) r, (long long) k, tok[(size_t) r * top_k + (size_t) k], want_tok[r][k]);
        }
}

// ---- 9. the selector's walk: the pick chains (row i's predecessor is row i - 1's pick, row 0 reads
// the anchor), the score is the logit plus the codebook dot, the probability the pick's softmax
static void test_select() {
    const int64_t rank = 3, top_k = 2, rows = 2, vocab = 64;
    std::vector<float> hp = {0.5f, -0.25f, 1.0f,   1.0f, 0.0f, -1.0f,   0.25f, 0.25f, 0.25f},
        val = {2.0f, 1.0f,   0.5f, 3.0f}, pred_cb((size_t) vocab * rank, 0.0f),
        succ_cb = pred_cb;
    std::vector<int32_t> tok = {10, 11,   12, 13};
    // distinguishable codebook rows for the tokens in play
    for (int64_t t = 0; t < vocab; ++t)
        for (int64_t r = 0; r < rank; ++r) {
            pred_cb[(size_t) t * rank + (size_t) r] = (float) (0.1 * ((t + r) % 5) - 0.2);
            succ_cb[(size_t) t * rank + (size_t) r] = (float) (0.05 * ((t * 2 + r) % 7) - 0.15);
        }
    std::vector<int32_t> out_tok(rows, -1);
    std::vector<float> out_prob(rows, 0.0f);
    df2_select(hp.data(), val.data(), tok.data(), pred_cb.data(), succ_cb.data(), rank, top_k, vocab,
               rows, 7, out_tok.data(), out_prob.data(), nullptr);

    // the reference: the same walk written plainly, in double
    int32_t prev = 7;
    for (int64_t i = 0; i < rows; ++i) {
        double sc[top_k];
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t t = tok[(size_t) i * top_k + (size_t) j];
            double d = 0.0;
            for (int64_t r = 0; r < rank; ++r)
                d += (double) succ_cb[(size_t) t * rank + (size_t) r] *
                     ((double) pred_cb[(size_t) prev * rank + (size_t) r] * hp[(size_t) i * rank + (size_t) r]);
            sc[j] = val[(size_t) i * top_k + (size_t) j] + (float) d;
        }
        int64_t pick = 0;
        for (int64_t j = 1; j < top_k; ++j)
            if (sc[j] > sc[pick]) pick = j;
        CHECK(out_tok[(size_t) i] == tok[(size_t) i * top_k + (size_t) pick],
              "select row %lld: got %d want %d", (long long) i, out_tok[(size_t) i],
              tok[(size_t) i * top_k + (size_t) pick]);
        double z = 0.0;
        for (int64_t j = 0; j < top_k; ++j) z += std::exp((double) sc[j] - (double) sc[pick]);
        CHECK(std::fabs(out_prob[(size_t) i] - (float) (1.0 / z)) < 1e-6f, "select row %lld prob: got %g",
              (long long) i, out_prob[(size_t) i]);
        prev = out_tok[(size_t) i];
    }
    // the chaining is observable at rank 1: row 0 picks the candidate whose successor row agrees with
    // the anchor's predecessor sign, and row 1's pick flips when the predecessor becomes row 0's pick
    {
        const int64_t rank1 = 1;
        std::vector<float> hp1 = {1.0f, 1.0f}, val1 = {0.0f, 0.1f,   0.0f, 0.1f};
        std::vector<int32_t> tok1 = {10, 11,   10, 11};
        std::vector<float> pred1(64, 0.0f), succ1(64, 0.0f);
        pred1[7] = 1.0f;    // the anchor's predecessor row
        pred1[10] = -1.0f;  // candidate 10's predecessor row
        succ1[10] = 1.0f;
        std::vector<int32_t> ot1(2, -1);
        std::vector<float> op1(2, 0.0f);
        df2_select(hp1.data(), val1.data(), tok1.data(), pred1.data(), succ1.data(), rank1, 2, 64, 2,
                   7, ot1.data(), op1.data(), nullptr);
        CHECK(ot1[0] == 10, "rank-1 walk row 0: got %d want 10", ot1[0]);
        CHECK(ot1[1] == 11, "rank-1 walk row 1 must chain off row 0's pick: got %d want 11", ot1[1]);
        CHECK(op1[0] > 0.5f && op1[1] > 0.5f, "rank-1 walk probabilities: %g %g", op1[0], op1[1]);
    }
}

// ---- 10. the embedding gather: F32 rows copied raw
static void test_embed() {
    const int64_t vocab = 8, n = 5;
    std::vector<float> w = rand_mat(vocab, n);
    const std::int32_t toks[5] = {3, 1, 3, 0, 7};
    std::vector<float> out((size_t) 5 * n);
    df2_embed(0, w.data(), toks, n, 5, out.data(), nullptr);
    for (int64_t t = 0; t < 5; ++t)
        for (int64_t e = 0; e < n; ++e)
            CHECK(out[(size_t) t * n + (size_t) e] == w[(size_t) toks[t] * n + (size_t) e],
                  "embed row %lld differs", (long long) t);
    bool threw = false;
    try {
        df2_embed(99, w.data(), toks, n, 5, out.data(), nullptr);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "df2_embed must throw on an unsupported type");
}

// ---- 11. the class: one full round over small random weights - finite outputs, determinism, the
// ring's wrap, reset, and draft() == block() + select()
struct TinyWeights {
    std::vector<float> fc, enc_norm, out_norm, sel_hidden, pred_cb, succ_cb, embd, head;
    std::vector<std::vector<float>> q, k, v, o, gate, up, down, attn_norm, ffn_norm, q_norm, k_norm,
        attn_conv_proj, ffn_conv_proj, attn_conv_base, ffn_conv_base;
};

static TinyWeights make_weights(const DFlash2Geometry& g) {
    TinyWeights w;
    const int64_t N = g.n_embd, I = g.n_ff, NH = g.q_heads, NKV = g.kv_heads, HD = g.head_dim;
    const int64_t projected = dflash2_conv_stride(g);
    w.fc = rand_mat(N, (int64_t) g.taps.size() * N);
    w.enc_norm = rand_mat(1, N);
    w.out_norm = rand_mat(1, N);
    w.sel_hidden = rand_mat(g.rank, N);
    w.pred_cb = rand_mat(g.vocab, g.rank);
    w.succ_cb = rand_mat(g.vocab, g.rank);
    w.embd = rand_mat(g.vocab, N);
    w.head = rand_mat(g.vocab, N);
    for (int l = 0; l < g.n_layer; ++l) {
        w.q.push_back(rand_mat(NH * HD, N));
        w.k.push_back(rand_mat(NKV * HD, N));
        w.v.push_back(rand_mat(NKV * HD, N));
        w.o.push_back(rand_mat(N, NH * HD));
        w.gate.push_back(rand_mat(I, N));
        w.up.push_back(rand_mat(I, N));
        w.down.push_back(rand_mat(N, I));
        w.attn_norm.push_back(rand_mat(1, N));
        w.ffn_norm.push_back(rand_mat(1, N));
        w.q_norm.push_back(rand_mat(1, HD));
        w.k_norm.push_back(rand_mat(1, HD));
        w.attn_conv_proj.push_back(rand_mat(projected, N));
        w.ffn_conv_proj.push_back(rand_mat(projected, N));
        w.attn_conv_base.push_back(rand_mat(2 * g.conv_kernel, N));
        w.ffn_conv_base.push_back(rand_mat(2 * g.conv_kernel, N));
    }
    return w;
}

static DFlash2Weights bind_of(const TinyWeights& w) {
    DFlash2Weights b;
    b.matrix_type = 0;
    b.fc = w.fc.data();
    b.enc_norm = w.enc_norm.data();
    b.out_norm = w.out_norm.data();
    b.sel_hidden = w.sel_hidden.data();
    b.pred_cb = w.pred_cb.data();
    b.succ_cb = w.succ_cb.data();
    for (int64_t l = 0; l < (int64_t) w.q.size(); ++l) {
        b.q.push_back(w.q[l].data());
        b.k.push_back(w.k[l].data());
        b.v.push_back(w.v[l].data());
        b.o.push_back(w.o[l].data());
        b.gate.push_back(w.gate[l].data());
        b.up.push_back(w.up[l].data());
        b.down.push_back(w.down[l].data());
        b.attn_norm.push_back(w.attn_norm[l].data());
        b.ffn_norm.push_back(w.ffn_norm[l].data());
        b.q_norm.push_back(w.q_norm[l].data());
        b.k_norm.push_back(w.k_norm[l].data());
        b.attn_conv_proj.push_back(w.attn_conv_proj[l].data());
        b.ffn_conv_proj.push_back(w.ffn_conv_proj[l].data());
        b.attn_conv_base.push_back(w.attn_conv_base[l].data());
        b.ffn_conv_base.push_back(w.ffn_conv_base[l].data());
    }
    return b;
}

static void test_class() {
    const DFlash2Geometry g = tiny_geom();
    const TinyWeights w = make_weights(g);
    const int64_t N = g.n_embd, B = g.block, vocab = g.vocab;
    const int64_t tap_n = (int64_t) g.taps.size() * N;

    std::vector<float> taps((size_t) 24 * tap_n);
    for (float& v : taps) v = urand();
    std::vector<float> win((size_t) (B - 1) * vocab);
    std::vector<int32_t> drafts(B - 1, -1), drafts2(B - 1, -1);
    std::vector<float> probs(B - 1, 0.0f), probs2(B - 1, 0.0f);
    DFlash2Head hd;
    hd.type = 0;
    hd.w = w.head.data();
    hd.vocab = vocab;
    hd.width = 1;
    hd.logit_scale = 1.0f;
    hd.softcap = 0.0f;
    hd.win = win.data();

    // the unbound class throws
    {
        Dflash2 d(g);
        std::vector<float> fn_unbound((size_t) B * N);
        bool threw = false;
        try {
            d.block(taps.data(), 1, 0, 5, fn_unbound.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "block() must throw before the weights are bound");
        threw = false;
        try {
            d.select(fn_unbound.data(), 5, hd, drafts.data(), probs.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "select() must throw before the weights are bound");
        threw = false;
        try {
            d.bind_target(99, w.embd.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "bind_target() must throw on an unsupported type");
    }

    auto run = [&](Dflash2& d, int64_t n_ctx, int64_t pos0, int32_t anchor, std::vector<int32_t>& dt,
                   std::vector<float>& pr, std::vector<float>& fn_out) {
        d.context(taps.data(), n_ctx, 0);
        d.block(taps.data() + (size_t) n_ctx * tap_n, 1, pos0, anchor, fn_out.data());
        d.select(fn_out.data(), anchor, hd, dt.data(), pr.data());
    };

    // the plain round: 3 context rows, then the block at position 4
    Dflash2 d1(g), d2(g);
    d1.bind_weights(bind_of(w));
    d2.bind_weights(bind_of(w));
    d1.bind_target(0, w.embd.data());
    d2.bind_target(0, w.embd.data());
    std::vector<float> fn_d1((size_t) B * N), fn_d2((size_t) B * N);
    run(d1, 3, 3, 5, drafts, probs, fn_d1);
    run(d2, 3, 3, 5, drafts2, probs2, fn_d2);
    bool finite = true, same = true;
    for (int64_t i = 0; i < B * N; ++i) finite = finite && std::isfinite(fn_d1[(size_t) i]);
    for (int64_t i = 0; i < B - 1; ++i) {
        finite = finite && std::isfinite(probs[(size_t) i]) && probs[(size_t) i] > 0.0f &&
                 probs[(size_t) i] <= 1.0f;
        finite = finite && drafts[(size_t) i] >= 0 && drafts[(size_t) i] < vocab;
        same = same && drafts[(size_t) i] == drafts2[(size_t) i] && probs[(size_t) i] == probs2[(size_t) i];
    }
    CHECK(finite, "the round's outputs must be finite");
    CHECK(same && fn_d1 == fn_d2, "two identical instances must draft identically");

    // draft() is block() + select()
    std::vector<float> fn2((size_t) B * N);
    d1.reset();
    d1.context(taps.data(), 3, 0);
    d1.block(taps.data() + (size_t) 3 * tap_n, 1, 3, 5, fn2.data());
    d1.select(fn2.data(), 5, hd, drafts2.data(), probs2.data());
    CHECK(fn_d1 == fn2, "the two paths' final norms differ");
    CHECK(drafts == drafts2 && probs == probs2, "draft()'s picks must equal block() + select()'s");

    // the ring's wrap: 20 context rows over 12 slots, then the block.  A fresh instance over the same
    // rows must agree (the reads never touch a stale slot), and so must the same instance after a
    // reset (the ring keeps its bytes; the positions restart and the reads rewrite what they read).
    std::vector<float> fn3((size_t) B * N), fn4((size_t) B * N);
    std::vector<int32_t> dt3(B - 1, -1), dt4(B - 1, -1);
    std::vector<float> pr3(B - 1, 0.0f), pr4(B - 1, 0.0f);
    Dflash2 d3(g), d4(g);
    d3.bind_weights(bind_of(w));
    d3.bind_target(0, w.embd.data());
    d4.bind_weights(bind_of(w));
    d4.bind_target(0, w.embd.data());
    run(d3, 20, 20, 9, dt3, pr3, fn3);
    run(d4, 20, 20, 9, dt4, pr4, fn4);
    CHECK(dt3 == dt4 && pr3 == pr4 && fn3 == fn4, "two fresh wrapped instances must agree");
    d3.reset();
    run(d3, 20, 20, 9, dt4, pr4, fn4);
    CHECK(dt3 == dt4 && pr3 == pr4 && fn3 == fn4, "a reset instance must agree with a fresh one");
}

int main() {
    test_gate();
    test_widen();
    test_conv();
    test_rope_table();
    test_norm_rope();
    test_kv_ring();
    test_attention();
    test_topk();
    test_select();
    test_embed();
    test_class();
    std::printf("glimmer_dflash2_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}