// GL0.8's CPU slice tests, CPU-only.  Three things the plan names, plus the q8_1 half of the API:
//
//   1. the tiers (scalar / AVX1 / AVX2 / AVX-512) bitwise equal on every weight type - the dot's order
//      is fixed, so the tier a CPU runs never changes an answer (DS4's rule);
//   2. card share + cpu share = the unsplit FFN within E1 on the CPU, at 5 / 10 / 25 / 30 % - the split
//      is exact up to the one extra rounding the join adds;
//   3. the tiny and slice goldens - the FFN share against llama.cpp's committed seams;
//   4. ffn_share_q, the q8_1 form the real run carries: the actq tiles the unsplit's quantised act byte
//      for byte, the down is held against maya's decode of the slice against the actq's own expansion,
//      the tiers are bitwise equal on the _q path, and a share that is not a multiple of 32 is refused
//      when actq is asked for (the review's F1).
//
// The synthetic halves (1, 2, 4) need no fixtures.  The golden half (3) reads the tiny GGUF and the GLD1
// goldens the glimmer_fixtures ctest test writes; it is skipped when they are not there (a build without
// python3, or before the fixtures run).
#include "glimmer/kernels/cpu_slice.hpp"

#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
#include "glimmer/ref/fixture.hpp"
#endif

#include "saguaro/artifact/dequant.hpp"
#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
static double g_worst_split = 0.0;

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

// ---- a deterministic RNG (the tree has no shared one; this is the tests' own)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float f32() { return (float) ((double) (next() >> 11) / 9007199254740992.0) * 2.0f - 1.0f; }
    int below(int n) { return (int) (next() % (uint64_t) n); }
};

static void put16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) (v >> 8);
}

// ---- synthetic weights.  Each generator fills `n_rows` rows of `n_cols` elements of `type`, the rows
// contiguous (the layout ffn_share and gl0-4's gemv both read).  The quantised blocks get valid, in-range
// scales and mins so the dequant stays finite; the codes are random.

static void fill_f32(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    float* f = (float*) buf;
    for (int64_t i = 0, n = n_rows * n_cols; i < n; ++i) f[i] = r.f32();
}

static void fill_q4_0(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 18;
        for (int64_t b = 0; b < nb; ++b, p += 18) {
            put16(p, maya::kernels::f16_from_f32(0.02f + 0.05f * r.f32()));
            for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t) r.below(256);
        }
    }
}

static void fill_q8_0(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 34;
        for (int64_t b = 0; b < nb; ++b, p += 34) {
            put16(p, maya::kernels::f16_from_f32(0.02f + 0.05f * r.f32()));
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) r.below(255) - 127 + 1;
        }
    }
}

// Q4_K's 12 scale/min bytes pack eight 6-bit scales and eight 6-bit mins the way ggml's scale_min_k4
// unpacks them (linear_body.inc): the low four subblocks keep their six bits in bytes 0..7, the high
// four borrow their top two bits from bytes 0..7 and their low four share bytes 8..11 with the mins.
static void pack_q4_k_scales(uint8_t* h, const int scale[8], const int minn[8]) {
    for (int j = 0; j < 4; ++j) {
        h[j] = (uint8_t) ((scale[j] & 0x3F) | ((scale[j + 4] >> 4) << 6));
        h[4 + j] = (uint8_t) ((minn[j] & 0x3F) | ((minn[j + 4] >> 4) << 6));
    }
    for (int j = 4; j < 8; ++j)
        h[8 + (j - 4)] = (uint8_t) ((scale[j] & 0x0F) | ((minn[j] & 0x0F) << 4));
}

static void fill_q4_k(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 256;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 144;
        for (int64_t b = 0; b < nb; ++b, p += 144) {
            put16(p, maya::kernels::f16_from_f32(0.01f + 0.02f * r.f32()));       // d
            put16(p + 2, maya::kernels::f16_from_f32(0.005f + 0.01f * r.f32()));  // dmin
            int scale[8], minn[8];
            for (int j = 0; j < 8; ++j) {
                scale[j] = 1 + r.below(62);  // nonzero so no subblock collapses to zero
                minn[j] = r.below(63);
            }
            pack_q4_k_scales(p + 4, scale, minn);
            for (int j = 0; j < 128; ++j) p[16 + j] = (uint8_t) r.below(256);
        }
    }
}

static void fill_f16(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    uint16_t* h = (uint16_t*) buf;
    for (int64_t i = 0, n = n_rows * n_cols; i < n; ++i) h[i] = maya::kernels::f16_from_f32(r.f32());
}

// The remaining types share one generator: random payload with each block's fp16 scale pinned to 1.0
// (and Q4_K / Q5_K's dmin zeroed), so every decoded block is finite and non-degenerate - the trick
// gl0-4's linear_test's ref_weights uses, with each type's own d offset (Q3_K's d sits at 108, Q6_K's
// at 208).  The dequant itself is linear_body.inc's, which gl0-4's linear_test holds against maya's on
// random blocks of every type; this generator only has to make the parity comparison non-vacuous.
static void fill_generic(uint8_t* buf, int type, int64_t n_rows, int64_t n_cols, Rng& r) {
    int64_t be = 0, bb = 0, d_off = 0;
    bool dmin = false;
    switch (type) {
        case kQ5_0: be = 32; bb = 22; break;
        case kIQ4_NL: be = 32; bb = 18; break;
        case kQ2_0: be = 64; bb = 18; break;
        case kQ3_K: be = 256; bb = 110; d_off = 108; break;
        case kIQ4_XS: be = 256; bb = 136; break;
        case kQ5_K: be = 256; bb = 176; dmin = true; break;
        case kQ6_K: be = 256; bb = 210; d_off = 208; break;
        default: throw std::runtime_error("test: no generic generator for type " + std::to_string(type));
    }
    const int64_t nb = n_cols / be;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * (size_t) bb;
        for (int64_t b = 0; b < nb; ++b, p += bb) {
            for (int64_t j = 0; j < bb; ++j) p[j] = (uint8_t) r.below(256);
            put16(p + d_off, maya::kernels::f16_from_f32(1.0f));
            if (dmin) {
                p[2] = 0;
                p[3] = 0;
            }
        }
    }
}

static std::vector<uint8_t> gen_weights(int type, int64_t n_rows, int64_t n_cols, uint64_t seed) {
    std::vector<uint8_t> buf(weight_bytes(type, n_cols, n_rows));
    Rng r(seed);
    switch (type) {
        case kF32: fill_f32(buf.data(), n_rows, n_cols, r); break;
        case kF16: fill_f16(buf.data(), n_rows, n_cols, r); break;
        case kQ4_0: fill_q4_0(buf.data(), n_rows, n_cols, r); break;
        case kQ8_0: fill_q8_0(buf.data(), n_rows, n_cols, r); break;
        case kQ4_K: fill_q4_k(buf.data(), n_rows, n_cols, r); break;
        case kQ5_0: case kQ3_K: case kQ5_K: case kQ6_K: case kIQ4_NL: case kIQ4_XS: case kQ2_0:
            fill_generic(buf.data(), type, n_rows, n_cols, r); break;
        default: throw std::runtime_error("test: no generator for type " + std::to_string(type));
    }
    return buf;
}

// ---- the tiers this CPU runs, scalar first (the order every tier reproduces)
static std::vector<int> tiers_ok() {
    std::vector<int> t;
    for (int tier = kCpuSliceScalar; tier <= kCpuSliceAvx512; ++tier)
        if (ffn_share_tier_ok(tier)) t.push_back(tier);
    return t;
}

static const char* tier_name(int t) {
    switch (t) {
        case kCpuSliceScalar: return "scalar";
        case kCpuSliceAvx1: return "avx1";
        case kCpuSliceAvx2: return "avx2";
        case kCpuSliceAvx512: return "avx512";
        default: return "?";
    }
}

// ---- 1. the tiers bitwise equal, on every type the library supports.  One share, one run a tier, the
// act and the down compared byte for byte against the scalar tier's.
static void test_tier_parity() {
    const int64_t E = 256, FF = 512, rows = 2;
    const int j0 = 64, j1 = 64 + 200;  // a share that is not block-aligned on the down's slice
    const int types[] = {kF32, kF16, kQ4_0, kQ5_0, kQ8_0, kQ3_K, kQ4_K, kQ5_K, kQ6_K, kIQ4_NL, kIQ4_XS,
                         kQ2_0};
    const std::vector<int> tiers = tiers_ok();
    CHECK(tiers.size() >= 1, "no tier runs");

    for (int type : types) {
        const auto gate = gen_weights(type, FF, E, 0xC0FFEEu + type);
        const auto up = gen_weights(type, FF, E, 0xBEEFu + type);
        const auto down = gen_weights(type, E, FF, 0xFEEDu + type);
        std::vector<float> x((size_t) rows * (size_t) E);
        Rng r(0xA5 + type);
        for (auto& v : x) v = r.f32();

        std::vector<float> act0((size_t) rows * (size_t) (j1 - j0)), dn0((size_t) rows * (size_t) E);
        ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act0.data(), dn0.data(), E, FF, j0,
                  j1, rows, 1, nullptr, tiers.front());

        for (int t : tiers) {
            std::vector<float> act((size_t) rows * (size_t) (j1 - j0)), dn((size_t) rows * (size_t) E);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act.data(), dn.data(), E, FF,
                      j0, j1, rows, 1, nullptr, t);
            const bool act_same = std::memcmp(act0.data(), act.data(), act0.size() * sizeof(float)) == 0;
            const bool dn_same = std::memcmp(dn0.data(), dn.data(), dn0.size() * sizeof(float)) == 0;
            CHECK(act_same && dn_same, "type %d tier %s differs from %s", type, tier_name(t),
                  tier_name(tiers.front()));
        }
    }
    std::printf("glimmer_cpu_slice_test: tier parity over %zu tiers x %d types\n", tiers.size(),
                (int) (sizeof(types) / sizeof(types[0])));
}

// ---- 2. card share + cpu share = the unsplit FFN.  The unsplit is the same kernel over the whole
// n_ff; the split is two shares whose partial downs the runtime would sum.  The only difference is the
// join's one extra rounding, so this is tight - reported against E1's bar below.
static void test_split() {
    const int64_t E = 256, FF = 512, rows = 2;
    const int types[] = {kF32, kQ4_K};
    const int percents[] = {5, 10, 25, 30};
    const std::vector<int> tiers = tiers_ok();
    const int tier = tiers.front();

    for (int type : types) {
        const auto gate = gen_weights(type, FF, E, 0x510EEDu + type);
        const auto up = gen_weights(type, FF, E, 0x510EF0u + type);
        const auto down = gen_weights(type, E, FF, 0x510EF3u + type);
        std::vector<float> x((size_t) rows * (size_t) E);
        Rng r(0x51 + type);
        for (auto& v : x) v = r.f32();

        std::vector<float> unsplit((size_t) rows * (size_t) E);
        ffn_share(type, gate.data(), up.data(), down.data(), x.data(), nullptr, unsplit.data(), E, FF, 0,
                  FF, rows, 1, nullptr, tier);

        for (int pct : percents) {
            const int64_t cut = (FF * pct + 50) / 100;  // the card's share [0, cut), the cpu's [cut, FF)
            if (cut <= 0 || cut >= FF) continue;
            std::vector<float> dcard((size_t) rows * (size_t) E), dcpu((size_t) rows * (size_t) E);
            std::vector<float> acard((size_t) rows * (size_t) cut), acpu((size_t) rows * (size_t) (FF - cut));
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), acard.data(), dcard.data(), E,
                      FF, 0, cut, rows, 1, nullptr, tier);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), acpu.data(), dcpu.data(), E,
                      FF, cut, FF, rows, 1, nullptr, tier);

            double max_abs = 0, max_want = 0;
            for (size_t i = 0; i < unsplit.size(); ++i) {
                const double sum = (double) dcard[i] + (double) dcpu[i];
                const double e = std::fabs(sum - (double) unsplit[i]);
                if (e > max_abs) max_abs = e;
                max_want = std::fmax(max_want, std::fabs((double) unsplit[i]));
            }
            const double rel = max_want > 0 ? max_abs / max_want : max_abs;
            g_worst_split = std::fmax(g_worst_split, rel);
            CHECK(rel <= 1e-4, "type %d split %d%%: rel %.3g > 1e-4", type, pct, rel);

            // the act halves must tile the unsplit's intermediate: the gate/up are per-column, so each
            // share's act is the unsplit's act over its own columns
            std::vector<float> act_full((size_t) rows * (size_t) FF), dn_full((size_t) rows * (size_t) E);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act_full.data(), dn_full.data(),
                      E, FF, 0, FF, rows, 1, nullptr, tier);
            double act_abs = 0, act_want = 0;
            for (int64_t i = 0; i < rows; ++i) {
                for (int64_t j = 0; j < cut; ++j) {
                    const double e = std::fabs((double) acard[(size_t) i * cut + j] -
                                               (double) act_full[(size_t) i * FF + j]);
                    act_abs = std::fmax(act_abs, e);
                    act_want = std::fmax(act_want, std::fabs((double) act_full[(size_t) i * FF + j]));
                }
                for (int64_t j = cut; j < FF; ++j) {
                    const double e = std::fabs((double) acpu[(size_t) i * (FF - cut) + (j - cut)] -
                                               (double) act_full[(size_t) i * FF + j]);
                    act_abs = std::fmax(act_abs, e);
                    act_want = std::fmax(act_want, std::fabs((double) act_full[(size_t) i * FF + j]));
                }
            }
            const double act_rel = act_want > 0 ? act_abs / act_want : act_abs;
            CHECK(act_rel <= 1e-5, "type %d split %d%% act: rel %.3g > 1e-5", type, pct, act_rel);
        }
    }
    std::printf("glimmer_cpu_slice_test: split vs unsplit, worst rel %.3g (bar 1e-4)\n", g_worst_split);
}

// ---- 4. the q8_1 share (ffn_share_q), the form the real run carries.  The input x is built with an
// exact q8_1 form (fill_exact_xq), so the _q path's gate/up reads the very same bits the f32 path's
// does - which is what lets actq be held bit for bit against a quantise of the f32 path's own act, and
// the down against a reference that is not the slice's arithmetic.
static void fill_exact_xq(int64_t n_embd, int64_t rows, Rng& r, std::vector<float>& x,
                          std::vector<uint8_t>& xq) {
    x.assign((size_t) rows * (size_t) n_embd, 0.0f);
    xq.assign(q8_1_bytes(n_embd, rows), 0);
    const float ds[] = {0.0625f, 0.03125f, 0.015625f};  // 2^-4, 2^-5, 2^-6: fp16-exact scales
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t b = 0; b < n_embd / 32; ++b) {
            const float d = ds[r.below(3)];
            uint8_t* blk = xq.data() + (size_t) i * q8_1_row_bytes(n_embd) + (size_t) b * 36;
            float sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                // one element at +-127 pins the block's amax at exactly 127 * d, so the kernel's
                // scale min(amax / 127, 65504) is d exactly and every code round(v / d) is exact
                const int c = j == 0 ? (r.below(2) ? 127 : -127) : r.below(255) - 127;
                const float v = (float) c * d;
                x[(size_t) i * (size_t) n_embd + (size_t) b * 32 + (size_t) j] = v;
                blk[4 + j] = (uint8_t) (int8_t) c;
                sum += v;
            }
            put16(blk, maya::kernels::f16_from_f32(d));
            put16(blk + 2, maya::kernels::f16_from_f32(sum));  // the sum field; the CPU's down never reads it
        }
    }
}

// maya's scalar decode of one block - the reference gl0-4's linear_test holds the library's own decode
// against - and a whole row through it, so the down below is held against a decode that is not the
// slice's own.
static void ref_block(int t, const uint8_t* blk, float* out) {
    switch (t) {
        case kQ8_0: maya::dequantize_q8_0(blk, out); break;
        case kQ4_K: maya::dequantize_q4_K(blk, out); break;
        default: throw std::runtime_error("test: no maya reference for type " + std::to_string(t));
    }
}

static void ref_dequant_row(int type, const uint8_t* w, float* out, int64_t n) {
    if (type == kF32) {
        std::memcpy(out, w, (size_t) n * 4);
        return;
    }
    if (type == kF16) {
        maya::dequantize_f16(w, out, (int) n);
        return;
    }
    int64_t be = 0, bb = 0;
    switch (type) {
        case kQ8_0: be = 32; bb = 34; break;
        case kQ4_K: be = 256; bb = 144; break;
        default: throw std::runtime_error("test: no reference decode for type " + std::to_string(type));
    }
    for (int64_t k = 0; k < n; k += be) ref_block(type, w + (k / be) * bb, out + k);
}

static void test_ffn_share_q() {
    const int64_t E = 256, FF = 512, rows = 2;
    const int types[] = {kQ4_K, kQ8_0};
    const int j0 = 64, j1 = 256;  // share 192 = 6 * 32
    const int64_t share = j1 - j0;
    const std::vector<int> tiers = tiers_ok();
    double worst_dn = 0.0, worst_split = 0.0;

    for (int type : types) {
        const auto gate = gen_weights(type, FF, E, 0x0AA001u + type);
        const auto up = gen_weights(type, FF, E, 0x0AA002u + type);
        const auto down = gen_weights(type, E, FF, 0x0AA003u + type);
        std::vector<float> x;
        std::vector<uint8_t> xq;
        Rng xr(0x0AA004u + type);
        fill_exact_xq(E, rows, xr, x, xq);

        // the f32 path's act over the share: with x's q8_1 form exact, the _q path's act is this, bitwise
        std::vector<float> act((size_t) rows * (size_t) share), dn32((size_t) rows * E);
        ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act.data(), dn32.data(), E, FF, j0,
                  j1, rows, 1, nullptr, tiers.front());

        // the tiers bitwise equal on the _q path, actq and the down both
        std::vector<uint8_t> actq0(q8_1_bytes(share, rows), 0xCD);
        std::vector<float> dn0((size_t) rows * E);
        ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), actq0.data(), dn0.data(), E, FF,
                    j0, j1, rows, 1, nullptr, tiers.front());
        for (int t : tiers) {
            std::vector<uint8_t> actq(q8_1_bytes(share, rows));
            std::vector<float> dn((size_t) rows * E);
            ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), actq.data(), dn.data(), E,
                        FF, j0, j1, rows, 1, nullptr, t);
            const bool aq_same = std::memcmp(actq.data(), actq0.data(), actq.size()) == 0;
            const bool dn_same = std::memcmp(dn.data(), dn0.data(), dn.size() * sizeof(float)) == 0;
            CHECK(aq_same && dn_same, "type %d tier %s _q path differs from %s", type, tier_name(t),
                  tier_name(tiers.front()));
        }

        // actq is the q8_1 form of the f32 path's act, bit for bit: the scale is min(amax / 127, 65504)
        // in fp16, the codes are round(x / scale) clamped to +-127 against the PRE-fp16 scale -
        // llama.cpp's quantize_q8_1.  The stored sum is the block's butterfly sum of the original
        // floats; the CPU's down never reads it, so it is not re-derived here.
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t b = 0; b < share / 32; ++b) {
                const float* a = act.data() + (size_t) i * (size_t) share + (size_t) b * 32;
                const uint8_t* blk = actq0.data() + (size_t) i * q8_1_row_bytes(share) + (size_t) b * 36;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(a[j]));
                const float d = std::fmin(amax / 127.0f, 65504.0f);
                const uint16_t got_d = (uint16_t) ((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
                const uint16_t want_d = maya::kernels::f16_from_f32(d);
                CHECK(got_d == want_d, "type %d actq block scale %04x vs %04x", type, got_d, want_d);
                for (int j = 0; j < 32; ++j) {
                    const int want = amax == 0.0f
                                         ? 0
                                         : (int) std::fmin(127.0f, std::fmax(-127.0f, std::roundf(a[j] / d)));
                    CHECK((int) (int8_t) blk[4 + j] == want, "type %d actq block %lld code %d: %d vs %d",
                          type, (long long) b, j, (int) (int8_t) blk[4 + j], want);
                }
            }
        }

        // the down against an independent reference: maya's decode of each down row, dotted in double
        // over [j0, j1) against the actq's own expansion (code * scale) - the same numbers the runtime
        // would sum, only without the kernel's accumulator order.
        std::vector<float> wrow((size_t) FF), exp_act((size_t) rows * (size_t) share);
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t b = 0; b < share / 32; ++b) {
                const uint8_t* blk = actq0.data() + (size_t) i * q8_1_row_bytes(share) + (size_t) b * 36;
                const float d = maya::kernels::f32_from_f16((uint16_t) ((uint16_t) blk[0] |
                                                                        ((uint16_t) blk[1] << 8)));
                for (int j = 0; j < 32; ++j)
                    exp_act[(size_t) i * (size_t) share + (size_t) b * 32 + (size_t) j] =
                        (float) (int8_t) blk[4 + j] * d;
            }
        }
        for (int64_t k = 0; k < E; ++k) {
            ref_dequant_row(type, down.data() + (size_t) k * weight_bytes(type, FF, 1), wrow.data(), FF);
            for (int64_t i = 0; i < rows; ++i) {
                double s = 0.0;
                for (int64_t j = j0; j < j1; ++j)
                    s += (double) wrow[(size_t) j] *
                         (double) exp_act[(size_t) i * (size_t) share + (size_t) (j - j0)];
                const double got = (double) dn0[(size_t) i * E + (size_t) k];
                const double e = std::fabs(s - got);
                worst_dn = std::fmax(worst_dn, e / std::fmax(1.0, std::fabs(s)));
                CHECK(e <= 1e-5 * std::fmax(1.0, std::fabs(s)), "type %d down[%lld, %lld]: %.9g vs reference %.9g",
                      type, (long long) i, (long long) k, got, s);
            }
        }

        // the actq halves tile the unsplit's quantised act byte for byte - a q8_1 block never spans the
        // cut, which is a multiple of 32 - and the two partial downs sum to the unsplit's down to
        // within the join's rounding, the same the f32 split above is held to.
        const int64_t cut = 256;
        std::vector<uint8_t> aqf(q8_1_bytes(FF, rows), 0xCD), aq1(q8_1_bytes(cut, rows)),
            aq2(q8_1_bytes(FF - cut, rows));
        std::vector<float> dnf((size_t) rows * E), d1((size_t) rows * E), d2((size_t) rows * E);
        ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), aqf.data(), dnf.data(), E, FF, 0,
                    FF, rows, 1, nullptr, tiers.front());
        ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), aq1.data(), d1.data(), E, FF, 0,
                    cut, rows, 1, nullptr, tiers.front());
        ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), aq2.data(), d2.data(), E, FF,
                    cut, FF, rows, 1, nullptr, tiers.front());
        for (int64_t i = 0; i < rows; ++i) {
            const uint8_t* af = aqf.data() + (size_t) i * q8_1_row_bytes(FF);
            CHECK(std::memcmp(af, aq1.data() + (size_t) i * q8_1_row_bytes(cut), q8_1_row_bytes(cut)) == 0,
                  "type %d actq first half differs from the unsplit's", type);
            CHECK(std::memcmp(af + q8_1_row_bytes(cut),
                              aq2.data() + (size_t) i * q8_1_row_bytes(FF - cut), q8_1_row_bytes(FF - cut)) ==
                      0,
                  "type %d actq second half differs from the unsplit's", type);
        }
        double max_abs = 0, max_want = 0;
        for (size_t i = 0; i < dnf.size(); ++i) {
            const double sum = (double) d1[i] + (double) d2[i];
            max_abs = std::fmax(max_abs, std::fabs(sum - (double) dnf[i]));
            max_want = std::fmax(max_want, std::fabs((double) dnf[i]));
        }
        const double split_rel = max_want > 0 ? max_abs / max_want : max_abs;
        worst_split = std::fmax(worst_split, split_rel);
        CHECK(split_rel <= 1e-5, "type %d q8_1 split: rel %.3g > 1e-5", type, split_rel);

        // the share-%32 contract (the review's F1): actq's blocks are 32 values, so a share that is
        // not a multiple of 32 is refused when actq is asked for - it used to quantise nothing and read
        // the untouched buffer.  Without actq the down reads the f32 act, so any share works - and
        // bitwise the f32 path's own down.
        bool threw = false;
        try {
            std::vector<uint8_t> bad(q8_1_bytes(200, rows), 0);
            std::vector<float> bd((size_t) rows * E);
            ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), bad.data(), bd.data(), E, FF,
                        64, 264, rows, 1, nullptr, tiers.front());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "type %d: share 200 with actq not refused", type);

        threw = false;
        std::vector<float> dnA((size_t) rows * E), dnB((size_t) rows * E);
        try {
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), nullptr, dnA.data(), E, FF, 64,
                      264, rows, 1, nullptr, tiers.front());
            ffn_share_q(type, gate.data(), up.data(), down.data(), xq.data(), nullptr, dnB.data(), E, FF,
                        64, 264, rows, 1, nullptr, tiers.front());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(!threw, "type %d: share 200 without actq refused", type);
        CHECK(std::memcmp(dnA.data(), dnB.data(), dnA.size() * sizeof(float)) == 0,
              "type %d: share 200 without actq differs from the f32 path's", type);
    }
    std::printf("glimmer_cpu_slice_test: ffn_share_q, down vs reference worst rel %.3g, q8_1 split worst rel %.3g (bar 1e-5)\n",
                worst_dn, worst_split);
}

#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
// ---- 3. the tiny and slice goldens: the FFN share against llama.cpp's committed ffn_out.  The FFN's
// input is the golden's own ffn_norm seam, so this tests the slice's arithmetic alone.
static bool file_exists(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return in.good();
}

static void test_golden() {
    if (glimmer::ref::fixture_dir().empty()) {
        std::printf("glimmer_cpu_slice_test: no GLIMMER_FIXTURE_DIR - golden half skipped\n");
        return;
    }
    const std::string model_path = glimmer::ref::fixture("tiny-glimmer.gguf");
    const std::string gold_path = glimmer::ref::fixture("tiny-glimmer.full.gld");
    if (!file_exists(model_path) || !file_exists(gold_path)) {
        std::printf("glimmer_cpu_slice_test: fixtures not present - golden half skipped\n");
        return;
    }
    using namespace glimmer::ref;
    const Golden g(gold_path);
    const Model m(model_path);
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t FF = (int64_t) m.u("muse-glimmer.feed_forward_length");
    const int64_t nb = (int64_t) m.u("muse-glimmer.block_count");
    const int64_t T = (int64_t) g.tokens().size();
    const std::vector<int> tiers = tiers_ok();
    const int tier = tiers.front();
    double worst = 0;

    for (int64_t il = 0; il < nb; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        const std::string sfx = "-" + std::to_string(il);
        if (!g.has("llama.ffn_norm" + sfx) || !g.has("llama.ffn_out" + sfx)) continue;
        const int type = (int) m.type(pre + "ffn_gate.weight");
        const float* x = g.at("llama.ffn_norm" + sfx).f.data();
        std::vector<float> down((size_t) T * (size_t) E);
        ffn_share(type, m.raw(pre + "ffn_gate.weight"), m.raw(pre + "ffn_up.weight"),
                  m.raw(pre + "ffn_down.weight"), x, nullptr, down.data(), E, FF, 0, FF, T, 1, nullptr,
                  tier);
        const Diff d = diff(down, g.at("llama.ffn_out" + sfx));
        worst = std::fmax(worst, d.rel());
        CHECK(d.rel() <= 1e-5, "ffn_out%s: rel %.3g > 1e-5", sfx.c_str(), d.rel());
    }
    std::printf("glimmer_cpu_slice_test: tiny goldens, worst rel %.3g (bar 1e-5)\n", worst);

    // the committed 2-block slice, if it is there
    const std::string slice_path = glimmer::ref::fixture("tiny-glimmer.slice.gguf");
    if (file_exists(slice_path)) {
        const Model cut(slice_path);
        const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
        double cw = 0;
        for (int64_t il = 0; il < cnb; ++il) {
            const std::string pre = "blk." + std::to_string(il) + ".";
            const std::string sfx = "-" + std::to_string(il);
            if (!g.has("llama.ffn_norm" + sfx) || !g.has("llama.ffn_out" + sfx)) continue;
            const int type = (int) cut.type(pre + "ffn_gate.weight");
            const float* x = g.at("llama.ffn_norm" + sfx).f.data();
            std::vector<float> down((size_t) T * (size_t) E);
            ffn_share(type, cut.raw(pre + "ffn_gate.weight"), cut.raw(pre + "ffn_up.weight"),
                      cut.raw(pre + "ffn_down.weight"), x, nullptr, down.data(), E, FF, 0, FF, T, 1,
                      nullptr, tier);
            const Diff d = diff(down, g.at("llama.ffn_out" + sfx));
            cw = std::fmax(cw, d.rel());
            CHECK(d.rel() <= 1e-5, "slice ffn_out%s: rel %.3g > 1e-5", sfx.c_str(), d.rel());
        }
        std::printf("glimmer_cpu_slice_test: slice goldens (%lld layers), worst rel %.3g\n",
                    (long long) cnb, cw);
    }
}
#endif

int main() {
    try {
        test_tier_parity();
        test_split();
        test_ffn_share_q();
#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
        test_golden();
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_cpu_slice_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}