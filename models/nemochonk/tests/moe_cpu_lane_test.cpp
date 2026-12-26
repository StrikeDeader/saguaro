// The N0.8 CPU lane against the CPU core (ctest `nemochonk_moe_cpu_lane_test`): every tier this CPU
// runs bit for bit against the scalar one and against the core's expert rows - MXFP4 / Q2_K / IQ3_S,
// 1..8 activations, row windows, the relu^2 clamp at two scales, zeroed and small activations - plus a
// known-answer MXFP4 row (the decode's orientation, the E8M0 scale, the f32 step, the clamp), the
// guards, and the tiny-mx fixture's experts through moe_forward's own picks (acc bit-exact, expert 0's
// rows core vs lane).  No GPU.
#include "nemochonk/moe/moe_cpu_lane.hpp"

#include "nemochonk/moe/moe.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nemochonk::moe;
using namespace nemochonk::moe::lane;
using namespace nemochonk::ref;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

static uint32_t g_st = 20261219;
static uint8_t rbyte() {
    g_st = g_st * 1664525u + 1013904223u;
    return (uint8_t)(g_st >> 24);
}
static float rndf() {
    g_st = g_st * 1664525u + 1013904223u;
    return (float)((int)(g_st >> 8) % 20001) / 10000.0f - 1.0f;
}

// ---- weight rows of the three expert types (random codes / scales; the sane E8M0 / f16 ranges keep
// the values finite like the published files' are)
static std::vector<uint8_t> mx_weights(size_t rows, size_t in) {
    const size_t w = rows * (in / 32) * 17;
    std::vector<uint8_t> v(w);
    for (auto& b : v) b = rbyte();
    for (size_t i = 0; i < w; i += 17) v[i] = (uint8_t)(118 + rbyte() % 4);   // E8M0 ~2^-10..2^-7
    return v;
}
static std::vector<uint8_t> q2k_weights(size_t rows, size_t in) {
    const size_t w = rows * (in / 256) * 84;
    std::vector<uint8_t> v(w);
    for (auto& b : v) b = rbyte();
    for (size_t i = 0; i < w; i += 84) {
        const uint16_t d = nemochonk::moe::f32_to_f16(0.25f * rndf()), dm = nemochonk::moe::f32_to_f16(0.125f * rndf());
        v[i + 80] = (uint8_t)(d & 0xff);
        v[i + 81] = (uint8_t)(d >> 8);
        v[i + 82] = (uint8_t)(dm & 0xff);
        v[i + 83] = (uint8_t)(dm >> 8);
    }
    return v;
}
static std::vector<uint8_t> iq3s_weights(size_t rows, size_t in) {
    const size_t w = rows * (in / 256) * 110;
    std::vector<uint8_t> v(w);
    for (auto& b : v) b = rbyte();
    for (size_t i = 0; i < w; i += 110) {
        const uint16_t d = nemochonk::moe::f32_to_f16(0.05f * rndf());
        v[i] = (uint8_t)(d & 0xff);
        v[i + 1] = (uint8_t)(d >> 8);
    }
    return v;
}
// the K-quant / IQ super-blocks of the UD packs (N1.3): random codes, the block's f16 scale(s) at their offsets
// set small and finite (Q6_K keeps d last)
static std::vector<uint8_t> kq_weights(uint32_t wt, size_t rows, size_t in) {
    size_t bb = 0;
    std::vector<size_t> at;
    switch (wt) {
        case kTypeQ4_K: bb = 144, at = {0, 2}; break;
        case kTypeQ5_K: bb = 176, at = {0, 2}; break;
        case kTypeQ6_K: bb = 210, at = {208}; break;
        case kTypeQ3_K: bb = 110, at = {108}; break;
        case kTypeIQ4_XS: bb = 136, at = {0}; break;
        case kTypeIQ2_XXS: bb = 66, at = {0}; break;
        case kTypeIQ2_XS: bb = 74, at = {0}; break;
        case kTypeIQ2_S: bb = 82, at = {0}; break;
        case kTypeIQ3_XXS: bb = 98, at = {0}; break;
        case kTypeIQ1_S: bb = 50, at = {0}; break;
        default: throw std::runtime_error("kq_weights: type");
    }
    if (bb * (in / 256) != nemochonk::moe::row_bytes(wt, in)) throw std::runtime_error("kq_weights: block bytes");
    const size_t w = rows * (in / 256) * bb;
    std::vector<uint8_t> v(w);
    for (auto& b : v) b = rbyte();
    for (size_t i = 0; i < w; i += bb)
        for (size_t o : at) {
            const uint16_t d = nemochonk::moe::f32_to_f16(0.02f * rndf());
            v[i + o] = (uint8_t)(d & 0xff);
            v[i + o + 1] = (uint8_t)(d >> 8);
        }
    return v;
}
static std::vector<uint8_t> weights(uint32_t wt, size_t rows, size_t in) {
    if (wt == kTypeMXFP4) return mx_weights(rows, in);
    if (wt == kTypeQ2_K) return q2k_weights(rows, in);
    if (wt == kTypeIQ3_S) return iq3s_weights(rows, in);
    return kq_weights(wt, rows, in);
}

// ---- the tiers
static void tiers() {
    CHECK(tier_ok(kScalar), "scalar always runs");
    for (int t = 0; t < kTiers; ++t) CHECK(std::string(tier_name(t)) != "?", "tier %d named", t);
    CHECK(tier() >= 0 && tier() < kTiers && tier_ok(tier()), "the default tier runs");
    std::string ok;
    for (int t = 0; t < kTiers; ++t)
        if (tier_ok(t)) ok += std::string(" ") + tier_name(t);
    std::printf("this CPU's lane tiers:%s (default %s)\n", ok.c_str(), tier_name(tier()));
}

// ---- a known-answer MXFP4 row: e8m0 127 (2^-1) with the codes -12 (lo nibbles) / +12 (hi nibbles),
// then e8m0 130 (2^2) with code 0; the activation 1 / -1 / 0 against it.  D = -384, the block's
// contribution -384 * (2.0 * 0.5) = -384 exactly; down gives -384, up's relu of it gives 0.  The
// flipped activation: D = +384, past the clamp - up saturates at tanh(384/16)^2 * 256, down +384.
static void known_answer() {
    std::vector<uint8_t> row(34, 0);
    row[0] = 127;
    for (int j = 1; j <= 16; ++j) row[j] = 0x7f;   // lo 15 -> -12, hi 7 -> +12
    row[17] = 130;                                 // (block 2: codes 0, contribution 0)
    std::vector<int8_t> ac(64, 0);
    for (int j = 0; j < 16; ++j) ac[j] = 1;
    for (int j = 16; j < 32; ++j) ac[j] = -1;
    std::vector<float> ad(2, 0);
    ad[0] = 2.0f;
    ad[1] = 1.0f;
    const int8_t* ap[1] = {ac.data()};
    const float* dp[1] = {ad.data()};
    float y = 0.0f;
    float* yp[1] = {&y};
    for (int t = 0; t < kTiers; ++t) {
        if (!tier_ok(t)) continue;
        y = 0.0f;
        down_tier(t, kTypeMXFP4, row.data(), 64, 1, ap, dp, 1, yp, 0, 1);
        CHECK(y == -384.0f, "known answer down, tier %s: %a", tier_name(t), (double) y);
        y = 1.0f;
        up_tier(t, kTypeMXFP4, row.data(), 64, 1, ap, dp, 1, yp, 16.0f, 0, 1);
        CHECK(y == 0.0f, "known answer up (relu of a negative), tier %s: %a", tier_name(t), (double) y);
    }
    for (int j = 0; j < 16; ++j) ac[j] = -1;
    for (int j = 16; j < 32; ++j) ac[j] = 1;
    down_tier(kScalar, kTypeMXFP4, row.data(), 64, 1, ap, dp, 1, yp, 0, 1);
    CHECK(y == 384.0f, "known answer down flipped: %a", (double) y);
    up_tier(kScalar, kTypeMXFP4, row.data(), 64, 1, ap, dp, 1, yp, 16.0f, 0, 1);
    const float t16 = std::tanh(384.0f * (1.0f / 16.0f)) * 16.0f;
    CHECK(y == t16 * t16 && y <= 256.0f, "known answer up flipped: %a vs %a", (double) y, (double)(t16 * t16));
}

// The Q8_K vector rows (nc-lane-vector-142) keep the integer sums exact but accumulate in the vector
// kernel's float order (ggml's AVX / AVX-512 order), not the generic scalar row's, so a vector row is
// within this bound of the scalar row / the core, not bit for bit - measured on this PC (AVX1 tier)
// against the scalar row over in 256..2048, nt 1..8, full and sub windows: max |diff| 0.0097 at in 2048
// (rel <= 1.1e-3 there), <= 0.0015 at in 512; Q3_K (no vector kernel) and the scalar tier stay bit for
// bit.  The bound is 2e-3 relative to max(1, |want|), which is only ~1.8x the measured worst relative
// diff at in 2048 and ~1.3x the absolute floor at in 512 - tight on AVX1, and unmeasured for the
// AVX2 / AVX-512 kernels, so re-measure there before trusting it (a failure there is as likely the
// bound as the kernel).  Tight enough to catch a wrong scale / sign / block.  MXFP4 stays bit for bit
// on every tier (its exact int32 dots).
static bool q8k_close(float got, float want) {
    return std::fabs(got - want) <= 2e-3f * std::max(1.0f, std::fabs(want));
}

// ---- the lane against the core, bit for bit (MXFP4, and the Q8_K types where no vector row runs -
// the scalar tier, Q3_K, any fall-through), and within q8k_close where a vector row runs: one
// geometry, 1..8 activations, row windows, up and the down over the up's own outputs (the chain's
// real input: the down is square, `out` rows of `out`
// values, so its contraction is the up's output).  The core quantises each input itself; the lane
// consumes act_quant's codes and scales - the same function, so the same numbers.
static void vs_core(uint32_t wt, const char* name, size_t in, size_t out) {
    const std::vector<uint8_t> wu = weights(wt, out, in), wd = weights(wt, out, out);
    const size_t nab = act_blocks(wt, in), nab2 = act_blocks(wt, out);
    for (int trial = 0; trial < 3; ++trial) {
        const float clamp = trial == 2 ? 4.0f : 16.0f;
        std::vector<std::vector<float>> xs(kMaxN, std::vector<float>(in));
        for (auto& x : xs)
            for (auto& v : x) v = trial == 1 ? 1e-3f * rndf() : 3.0f * rndf();
        if (trial == 2 && in >= 32) {   // a zeroed block (amax 0 -> d 0, codes 0); Q8_K: a negative first max
            for (size_t j = 0; j < 32; ++j) xs[0][j] = 0.0f;
            if (act_q8_K(wt)) xs[0][3] = -127.0f;
        }
        std::vector<int8_t> ac(kMaxN * in);
        std::vector<float> ad(kMaxN * nab);
        for (int i = 0; i < kMaxN; ++i) act_quant(wt, xs[i].data(), in, ac.data() + i * in, ad.data() + i * nab);
        const int8_t* ap[8];
        const float* dp[8];
        for (int i = 0; i < kMaxN; ++i) {
            ap[i] = ac.data() + i * in;
            dp[i] = ad.data() + i * nab;
        }
        const int wins[3][2] = {{0, (int) out}, {2, (int) out - 2}, {(int) out - 1, (int) out}};
        for (int win = 0; win < 3; ++win) {
            const int r0 = wins[win][0], r1 = wins[win][1];
            if (r0 >= r1) continue;
            for (int nt = 1; nt <= kMaxN; ++nt) {
        std::vector<std::vector<float>> au(nt, std::vector<float>(out));   // the core's up outputs
        std::vector<std::vector<float>> sd(nt, std::vector<float>(out));   // the core's down slots
        for (int i = 0; i < nt; ++i) {
            expert_up(wt, wu.data(), in, out, xs[i].data(), au[i].data(), clamp);
            expert_down(wt, wd.data(), out, out, au[i].data(), sd[i].data());
        }
        // the down's activation: the core's up outputs, quantised as the chain quantises them
        std::vector<int8_t> acd(kMaxN * out);
        std::vector<float> add(kMaxN * nab2);
        for (int i = 0; i < nt; ++i) act_quant(wt, au[i].data(), out, acd.data() + i * out, add.data() + i * nab2);
        const int8_t* apd[8];
        const float* dpd[8];
        for (int i = 0; i < kMaxN; ++i) {
            apd[i] = acd.data() + i * out;
            dpd[i] = add.data() + i * nab2;
        }
        std::vector<std::vector<float>> yu(nt, std::vector<float>(r1 - r0)), yd(nt, std::vector<float>(r1 - r0));
        float* yup[8];
        float* ydp[8];
        for (int i = 0; i < nt; ++i) {
            yup[i] = yu[i].data();
            ydp[i] = yd[i].data();
        }
        up_tier(tier(), wt, wu.data(), in, out, ap, dp, nt, yup, clamp, r0, r1);
        down_tier(tier(), wt, wd.data(), out, out, apd, dpd, nt, ydp, r0, r1);
                // q8k_close only where a vector row actually runs: the tier selected for the
                // type at this contraction (up: in, down: out) - Q3_K and any fall-through to
                // the scalar row stay bit-for-bit, even on a non-scalar default tier
                const bool vec_up = vector_tier_for(tier(), wt, in) != kScalar;
                const bool vec_down = vector_tier_for(tier(), wt, out) != kScalar;
                int bad = 0, badd = 0;
                for (int i = 0; i < nt; ++i)
                    for (int r = r0; r < r1; ++r) {
                        bad += vec_up ? !q8k_close(yup[i][r - r0], au[i][r])
                                      : std::memcmp(&yup[i][r - r0], &au[i][r], 4) != 0;
                        badd += vec_down ? !q8k_close(ydp[i][r - r0], sd[i][r])
                                         : std::memcmp(&ydp[i][r - r0], &sd[i][r], 4) != 0;
                    }
                CHECK(bad == 0, "%s in %zu out %zu trial %d nt %d win [%d,%d): %d up values != the core's rows",
                      name, in, out, trial, nt, r0, r1, bad);
                CHECK(badd == 0, "%s in %zu out %zu trial %d nt %d win [%d,%d): %d down values != the core's slots",
                      name, in, out, trial, nt, r0, r1, badd);
            }
        }
    }
}

// ---- every tier the CPU runs gives the scalar tier's bits (DS4's rule) for MXFP4, and the Q8_K types
// within q8k_close (see above), and the default up()/down() equal the scalar ones
static void tier_identity(uint32_t wt, const char* name, size_t in, size_t out) {
    const std::vector<uint8_t> w = weights(wt, out + 2, in);
    std::vector<float> x(in);
    for (auto& v : x) v = 2.0f * rndf();
    std::vector<int8_t> ac(in);
    std::vector<float> ad(act_blocks(wt, in));
    act_quant(wt, x.data(), in, ac.data(), ad.data());
    const int8_t* ap[1] = {ac.data()};
    const float* dp[1] = {ad.data()};
    std::vector<float> ys(out + 2), yd(out + 2);
    float* ysp[1] = {ys.data()};
    float* ydp0[1] = {yd.data()};
    down_tier(kScalar, wt, w.data(), in, out + 2, ap, dp, 1, ysp, 0, (int) out + 2);
    up_tier(kScalar, wt, w.data(), in, out + 2, ap, dp, 1, ydp0, 16.0f, 0, (int) out + 2);
    for (int t = 0; t < kTiers; ++t) {
        if (!tier_ok(t)) continue;
        std::vector<float> yt(out + 2), yu(out + 2);
        float* ytp[1] = {yt.data()};
        float* yup[1] = {yu.data()};
        down_tier(t, wt, w.data(), in, out + 2, ap, dp, 1, ytp, 0, (int) out + 2);
        up_tier(t, wt, w.data(), in, out + 2, ap, dp, 1, yup, 16.0f, 0, (int) out + 2);
        if (vector_tier_for(t, wt, in) != kScalar) {   // a vector row runs for this tier/type: q8k_close
            int bd = 0, bu = 0;
            for (size_t r = 0; r < out + 2; ++r) {
                bd += !q8k_close(yt[r], ys[r]);
                bu += !q8k_close(yu[r], yd[r]);
            }
            CHECK(bd == 0, "%s: tier %s down within q8k_close of scalar (%d bad)", name, tier_name(t), bd);
            CHECK(bu == 0, "%s: tier %s up within q8k_close of scalar (%d bad)", name, tier_name(t), bu);
        } else {
            CHECK(std::memcmp(yt.data(), ys.data(), (out + 2) * 4) == 0, "%s: tier %s down == scalar", name,
                  tier_name(t));
            CHECK(std::memcmp(yu.data(), yd.data(), (out + 2) * 4) == 0, "%s: tier %s up == scalar", name, tier_name(t));
        }
    }
    std::vector<float> ydef(out + 2);
    float* ydefp[1] = {ydef.data()};
    down(wt, w.data(), in, out + 2, ap, dp, 1, ydefp, 0, (int) out + 2);
    if (vector_tier_for(tier(), wt, in) != kScalar) {
        int bd = 0;
        for (size_t r = 0; r < out + 2; ++r) bd += !q8k_close(ydef[r], ys[r]);
        CHECK(bd == 0, "%s: the default tier's down within q8k_close of scalar's (%d bad)", name, bd);
    } else
        CHECK(std::memcmp(ydef.data(), ys.data(), (out + 2) * 4) == 0, "%s: the default tier's down == scalar's", name);
}

// ---- unaligned weights / outputs and an odd window, every Q8_K type: the weight rows sit one byte
// into a padded buffer, the outputs one float into theirs, rows [1, 127) of 128; the scalar row is the
// reference on every tier this CPU runs
static void unaligned(uint32_t wt, const char* name) {
    const size_t in = 512, out = 128;
    std::vector<uint8_t> padw(1);
    std::vector<uint8_t> w = weights(wt, out, in);
    padw.insert(padw.end(), w.begin(), w.end());
    const uint8_t* wu = padw.data() + 1;
    std::vector<float> x(in);
    for (auto& v : x) v = 2.0f * rndf();
    std::vector<int8_t> ac(in);
    std::vector<float> ad(act_blocks(wt, in));
    act_quant(wt, x.data(), in, ac.data(), ad.data());
    const int8_t* ap[1] = {ac.data()};
    const float* dp[1] = {ad.data()};
    for (int t = 0; t < kTiers; ++t) {
        if (!tier_ok(t)) continue;
        std::vector<float> yv(out - 1 + 1), y0(out - 1 + 1);   // one leading float: the outputs are misaligned
        float* yvp[1] = {yv.data() + 1};
        float* y0p[1] = {y0.data() + 1};
        down_tier(t, wt, wu, in, out, ap, dp, 1, yvp, 1, (int) out - 1);
        down_tier(kScalar, wt, wu, in, out, ap, dp, 1, y0p, 1, (int) out - 1);
        const bool vec = vector_tier_for(t, wt, in) != kScalar;   // scalar fall-throughs stay bit-for-bit
        int bad = 0;
        for (size_t r = 0; r < out - 2; ++r)
            bad += vec ? !q8k_close(yv[1 + r], y0[1 + r]) : std::memcmp(&yv[1 + r], &y0[1 + r], 4) != 0;
        CHECK(bad == 0, "%s: unaligned tier %s vs scalar (%d bad)", name, tier_name(t), bad);
    }
}

// ---- the double sum (nc-lane-fix-142 step 1): the same integer dots as the scalar row, the
// scales and the accumulation in double.  A row's terms are its per-256-block contributions
// (wblock256_double), its per-block, per-lane contributions plus the mins term
// (kquant_double, the K-quant lanes), or its per-32-sub-block contributions (iq4xs_double);
// double_ref sums them in the scalar row's order and returns the sum of their absolute
// values, so a float row's deviation from the double sum is measured against sum |terms| -
// not against the result, which cancellation can make small while the terms stay large.
// Measured on this PC (AVX1, five seeds, up 768->4096, down 4096->768, in 1024, every Q8_K
// type, down_tier): the scalar row is nearer the double sum than the vector row for the
// wblock256 types at in <= 1024 (worst 3.2e-7 vs 4.1e-6 of sum |terms|), the two are
// comparable at in 4096 (both <= 3.8e-7), and no lane-level sum-order fix is available for
// the vector row: the QFN kernels already accumulate in eight float lanes with an hsum,
// and their row stride is tied to the contraction, so a two-halves call would need the
// weight rows repacked.  The bound below is 2e-5 of sum |terms| - 5x the worst measured
// vector deviation on AVX1, and still ~100x tighter than the old 2e-3-of-result bound
// whenever the result is not cancelled away; AVX2 / AVX-512 kernels are unmeasured here,
// so re-measure there (the ctest runs this with NEMOCHONK_LANE_VECTOR=1, see CMakeLists.txt).
static double wblock256_double(uint32_t wt, const uint8_t* row, size_t b, const int8_t* ac, float ad) {
    if (wt == kTypeQ2_K) {
        const uint8_t* blk = row + b * 84;
        const uint8_t* sc = blk;
        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += ac[16 * j + l];
            summs += bs * (sc[j] >> 4);
        }
        const double dall = ad * f16_at(blk + 80), dmin = ad * f16_at(blk + 82);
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
        return dall * (double)isum - dmin * (double)summs;
    }
    if (wt == kTypeIQ2_XXS) {
        const uint8_t* blk = row + b * 66;
        const double d = f16_at(blk) * ad;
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
        return d * (double)bsum;
    }
    if (wt == kTypeIQ2_XS) {
        const uint8_t* blk = row + b * 74;
        const double d = f16_at(blk) * ad;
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
        return d * (double)bsum;
    }
    if (wt == kTypeIQ2_S) {
        const uint8_t* blk = row + b * 82;
        const double d = f16_at(blk) * ad;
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
        return d * (double)bsum;
    }
    if (wt == kTypeIQ3_XXS) {
        const uint8_t* blk = row + b * 98;
        const double d = f16_at(blk) * ad;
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
        return d * (double)bsum;
    }
    if (wt == kTypeIQ1_S) {
        const uint8_t* blk = row + b * 50;
        const double d = f16_at(blk) * ad;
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
        return d * ((double)sumi + (double)IQ1S_DELTA * (double)sumi1);
    }
    const uint8_t* blk = row + b * 110;   // IQ3_S
    const double d = f16_at(blk) * ad;
    int32_t bsum = 0;
    for (int ib = 0; ib < 8; ++ib) {
        int8_t wc[32];
        iq3s_sub_codes(blk, ib, wc);
        int32_t sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += (int)wc[j] * (int)ac[32 * ib + j];
        bsum += sumi * (int32_t)(2 * ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15) + 1);
    }
    return d * (double)bsum;
}

static void kquant_double(uint32_t wt, const uint8_t* row, size_t in, const int8_t* ac, const float* ad,
                          double& ref, double& sum_abs) {
    double sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double sumf = 0;
    sum_abs = 0;
    int8_t aux8[256];
    for (size_t i = 0; i < in / 256; ++i) {
        const int8_t* q8 = ac + 256 * i;
        int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (wt == kTypeQ6_K) {
            const uint8_t* blk = row + 210 * i;
            const uint8_t* ql = blk, *qh = blk + 128;
            int8_t* a = aux8;
            for (int j = 0; j < 256; j += 128, a += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; ++l) {
                    a[l] = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    a[l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    a[l + 64] = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    a[l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                }
            const int8_t* sc = (const int8_t*)(blk + 192);
            const int8_t* aa = aux8, *qq = q8;
            for (int j = 0; j < 16; ++j) {
                const int scale = sc[j];
                for (int h = 0; h < 2; ++h, qq += 8, aa += 8)
                    for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
            }
            const double d = (double)f16_at(blk + 208) * (double)ad[i];
            for (int l = 0; l < 8; ++l) {
                sums[l] += d * (double)aux32[l];
                sum_abs += std::fabs(d * (double)aux32[l]);
            }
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
                    for (int l = 0; l < 32; ++l) a[l] = (int8_t)((q3[l] >> shift) & 3) - (int8_t)((hm[l] & m) ? 0 : 4);
                    a += 32;
                    shift += 2;
                    m = (uint8_t)(m << 1);
                }
            }
            const int8_t* aa = aux8, *qq = q8;
            for (int v = 0; v < 256; ++v) aux32[v & 7] += (sc[v >> 4] - 32) * (int)(int16_t)((int)qq[v] * (int)aa[v]);
            const double d = (double)f16_at(blk + 108) * (double)ad[i];
            for (int l = 0; l < 8; ++l) {
                sums[l] += d * (double)aux32[l];
                sum_abs += std::fabs(d * (double)aux32[l]);
            }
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
        const int8_t* aa = aux8, *qq = q8;
        for (int j = 0; j < 8; ++j) {
            const int32_t scale = scales[j];
            for (int h = 0; h < 4; ++h, qq += 8, aa += 8)
                for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
        }
        const double d = (double)f16_at(blk) * (double)ad[i];
        for (int l = 0; l < 8; ++l) {
            sums[l] += d * (double)aux32[l];
            sum_abs += std::fabs(d * (double)aux32[l]);
        }
        const double dmin = (double)f16_at(blk + 2) * (double)ad[i];
        sumf -= dmin * (double)sumi;
        sum_abs += std::fabs(dmin * (double)sumi);
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    ref = sumf;
}

static void iq4xs_double(const uint8_t* row, size_t in, const int8_t* ac, const float* ad, double& ref,
                         double& sum_abs) {
    double sumf = 0;
    sum_abs = 0;
    for (size_t ibl = 0; ibl < in / 256; ++ibl) {
        const uint8_t* blk = row + ibl * 136;
        const double d4d8 = (double)f16_at(blk) * (double)ad[ibl];
        uint16_t h = (uint16_t)(blk[2] | (blk[3] << 8));
        const uint8_t* sl = blk + 4, *qs = blk + 8;
        const int8_t* q8 = ac + ibl * 256;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t ls1 = (sl[ib / 2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (sl[ib / 2] >> 4) | ((h << 2) & 0x30);
            h = (uint16_t)(h >> 4);
            const double d1 = d4d8 * (double)(ls1 - 32), d2 = d4d8 * (double)(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d1 * (double)(sumi1 + sumi2);
            sum_abs += std::fabs(d1 * (double)(sumi1 + sumi2));
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j + 16] * kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d2 * (double)(sumi1 + sumi2);
            sum_abs += std::fabs(d2 * (double)(sumi1 + sumi2));
            qs += 16;
            q8 += 32;
        }
    }
    ref = sumf;
}

static void double_ref(uint32_t wt, const uint8_t* row, size_t in, const int8_t* ac, const float* ad, double& ref,
                       double& sum_abs) {
    if (kquant_lanes(wt)) {
        kquant_double(wt, row, in, ac, ad, ref, sum_abs);
        return;
    }
    if (wt == kTypeIQ4_XS) {
        iq4xs_double(row, in, ac, ad, ref, sum_abs);
        return;
    }
    double s = 0, sa = 0;
    for (size_t b = 0; b < in / 256; ++b) {
        const double t = wblock256_double(wt, row, b, ac + 256 * b, ad[b]);
        s += t;
        sa += std::fabs(t);
    }
    const double tail = (double)qrow_tail(wt);
    ref = tail * s;
    sum_abs = tail * sa;
}

// ---- the production widths against the double sum: up 768 -> 4096, down 4096 -> 768
// (its input the chain's own relu^2-clamped up outputs, as expert_up makes them) and
// in 1024, every Q8_K type, five seeds, nt 2.  Raw dots (down_tier): the up's relu^2
// clamp is applied after the same raw dot on every tier, so the raw dot is the part
// whose float order differs.  Both the scalar row and the default (vector, where one
// runs) row are checked against the double sum.
static void vs_double(uint32_t wt, const char* name, size_t in, size_t out, bool chain) {
    const int nt = 2;
    for (int seed = 1; seed <= 5; ++seed) {
        g_st = 20261219u + (uint32_t)seed * 7919u + (uint32_t)(wt * 131u + in);
        const std::vector<uint8_t> w = weights(wt, out, in);
        std::vector<std::vector<float>> xs(nt, std::vector<float>(in));
        if (chain) {
            const std::vector<uint8_t> wu = weights(wt, in, 768);
            std::vector<std::vector<float>> lat(nt, std::vector<float>(768));
            for (auto& x : lat)
                for (auto& v : x) v = 3.0f * rndf();
            for (int i = 0; i < nt; ++i) expert_up(wt, wu.data(), 768, in, lat[i].data(), xs[i].data(), 16.0f);
        } else {
            for (auto& x : xs)
                for (auto& v : x) v = 3.0f * rndf();
        }
        const size_t nab = act_blocks(wt, in);
        std::vector<int8_t> ac((size_t)nt * in);
        std::vector<float> ad((size_t)nt * nab);
        for (int i = 0; i < nt; ++i) act_quant(wt, xs[i].data(), in, ac.data() + (size_t)i * in, ad.data() + (size_t)i * nab);
        const int8_t* ap[2];
        const float* dp[2];
        for (int i = 0; i < nt; ++i) {
            ap[i] = ac.data() + (size_t)i * in;
            dp[i] = ad.data() + (size_t)i * nab;
        }
        std::vector<std::vector<float>> y0(nt, std::vector<float>(out)), yv(nt, std::vector<float>(out));
        float* y0p[2], *yvp[2];
        for (int i = 0; i < nt; ++i) {
            y0p[i] = y0[i].data();
            yvp[i] = yv[i].data();
        }
        down_tier(kScalar, wt, w.data(), in, out, ap, dp, nt, y0p, 0, (int)out);
        down_tier(tier(), wt, w.data(), in, out, ap, dp, nt, yvp, 0, (int)out);
        int bad0 = 0, badv = 0;
        double worst0 = 0, worstv = 0;
        for (int i = 0; i < nt; ++i)
            for (size_t r = 0; r < out; ++r) {
                double ref, sa;
                double_ref(wt, w.data() + (size_t)r * nemochonk::moe::row_bytes(wt, in), in, ap[i], dp[i], ref, sa);
                auto within = [&](float got) {
                    if (sa == 0) return got == (float)ref;
                    const double ratio = std::fabs((double)got - ref) / sa;
                    if (ratio > 2e-5) return false;
                    return true;
                };
                // (within() reports the bound; the worst ratios are tracked below for the message)
                const double r0 = sa ? std::fabs((double)y0[i][r] - ref) / sa : 0;
                const double rv = sa ? std::fabs((double)yv[i][r] - ref) / sa : 0;
                if (r0 > worst0) worst0 = r0;
                if (rv > worstv) worstv = rv;
                bad0 += !within(y0[i][r]);
                badv += !within(yv[i][r]);
            }
        CHECK(bad0 == 0, "%s in %zu out %zu seed %d: %d scalar values past 2e-5 of sum |terms| (worst %.3e)",
              name, in, out, seed, bad0, worst0);
        CHECK(badv == 0, "%s in %zu out %zu seed %d: %d default-tier values past 2e-5 of sum |terms| (worst %.3e)",
              name, in, out, seed, badv, worstv);
    }
}

// ---- the guards
static void guards() {
    const int8_t* ap[1] = {nullptr};
    const float* dp[1] = {nullptr};
    float y[1];
    float* yp[1] = {y};
    auto throws = [&](auto fn) {
        bool t = false;
        try {
            fn();
        } catch (const std::runtime_error&) {
            t = true;
        }
        return t;
    };
    for (uint32_t wt : {kTypeF32, kTypeF16, kTypeBF16, kTypeQ8_0})
        CHECK(throws([&] { down_tier(kScalar, wt, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 1); }),
              "the core's own type %u is refused", wt);
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 100, 1, ap, dp, 1, yp, 0, 1); }),
          "MXFP4 with in %% 32 != 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeIQ3_S, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 1); }),
          "IQ3_S with in %% 256 != 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeQ2_K, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 1); }),
          "Q2_K with in %% 256 != 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeQ4_K, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 1); }),
          "Q4_K with in %% 256 != 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 32, 1, ap, dp, 0, yp, 0, 1); }),
          "nt 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 32, 1, ap, dp, kMaxN + 1, yp, 0, 1); }),
          "nt above kMaxN is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 2, 1); }),
          "r0 > r1 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 2); }),
          "r1 > out is refused");
    CHECK(throws([&] { down_tier(kTiers, kTypeMXFP4, (const uint8_t*) y, 32, 1, ap, dp, 1, yp, 0, 1); }),
          "a bad tier is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 0, 1, ap, dp, 1, yp, 0, 1); }),
          "in 0 is refused");
    CHECK(throws([&] { down_tier(kScalar, kTypeMXFP4, (const uint8_t*) y, 32, 0, ap, dp, 1, yp, 0, 0); }),
          "out 0 is refused");
}

// ---- the tiny-mx fixture: blk.2's experts through moe_forward's own picks - acc bit-exact against
// the lane's up -> down, and expert 0's rows core vs lane direct
static void fixture_experts() {
    const Golden g(fixture("tiny-mx.ncg"));
    const Model m(fixture("tiny-mx.blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();
    LayerParams p;
    p.dim = (uint32_t)m.u("nemochonk.embedding_length");
    p.experts = (uint32_t)m.u("nemochonk.expert_count");
    p.top_k = (uint32_t)m.u("nemochonk.expert_used_count");
    p.latent = (uint32_t)m.u("nemochonk.moe_latent_size");
    p.routed_scale = (float)m.f("nemochonk.expert_weights_scale");
    p.renorm = m.u("nemochonk.expert_weights_norm") != 0;
    p.eps = (float)m.f("nemochonk.attention.layer_norm_rms_epsilon");
    p.clamp = 16.0f;
    p.bias_in_score_space = true;
    maya::MetaValue v;
    CHECK(m.gguf().get_full("nemochonk.expert_feed_forward_length", v), "the ffn array reads");
    p.ffn = (uint32_t)v.items[2].u;
    CHECK(T == 40 && p.dim == 128 && p.experts == 16 && p.top_k == 4 && p.latent == 64 && p.ffn == 96,
          "tiny-mx geometry T=%zu dim=%zu experts=%zu top_k=%zu latent=%zu ffn=%zu", T, (size_t)p.dim,
          (size_t)p.experts, (size_t)p.top_k, (size_t)p.latent, (size_t)p.ffn);

    const std::string pre = "blk.2.";
    Layer L;
    L.p = p;
    auto set = [&](const char* n, uint32_t& t, const uint8_t*& ptr) {
        const std::string full = pre + n;
        t = m.type(full);
        ptr = m.raw(full);
    };
    set("ffn_gate_inp.weight", L.t_gate, L.gate);
    set("ffn_latent_down.weight", L.t_lat_down, L.lat_down);
    set("ffn_latent_up.weight", L.t_lat_up, L.lat_up);
    set("ffn_up_shexp.weight", L.t_sh_up, L.sh_up);
    set("ffn_down_shexp.weight", L.t_sh_down, L.sh_down);
    set("ffn_up_exps.weight", L.t_up, L.up);
    set("ffn_down_exps.weight", L.t_down, L.down);
    const std::vector<float> bias = m.f32(pre + "exp_probs_b.bias"), norm = m.f32(pre + "ffn_routed_norm.weight");
    L.bias = bias.data();
    L.routed_norm = norm.data();
    CHECK(L.t_up == kTypeMXFP4 && L.t_down == kTypeMXFP4, "tiny-mx blk.2's experts are MXFP4 (%u, %u)", L.t_up,
          L.t_down);

    const Array &xa = g.at("ref.ffn_inp-2"), &ra = g.at("ref.shortcut-2");
    MoeResult R;
    moe_forward(L, xa.f.data(), ra.f.data(), T, R);

    // acc recomputed with the lane over moe_forward's own picks, in the same (t, j) order
    const size_t lat = p.latent, fexp = p.ffn, k = p.top_k;
    std::vector<float> accw(T * lat, 0.0f), a(fexp), slot(lat);
    std::vector<int8_t> acu(lat), acd(fexp);
    std::vector<float> adu(lat / 32), add(fexp / 32);
    float* yap[1] = {a.data()};
    float* slp[1] = {slot.data()};
    for (size_t t = 0; t < T; ++t)
        for (size_t j = 0; j < k; ++j) {
            const size_t e = (size_t)R.ids[t * k + j];
            act_quant(L.t_up, R.latent.data() + t * lat, lat, acu.data(), adu.data());
            const int8_t* aup[1] = {acu.data()};
            const float* adup[1] = {adu.data()};
            up_tier(tier(), L.t_up, L.up + nemochonk::moe::row_bytes(L.t_up, fexp * lat) * e, lat, fexp, aup, adup, 1, yap,
                    p.clamp, 0, (int) fexp);
            act_quant(L.t_down, a.data(), fexp, acd.data(), add.data());
            const int8_t* adn[1] = {acd.data()};
            const float* adwn[1] = {add.data()};
            down_tier(tier(), L.t_down, L.down + nemochonk::moe::row_bytes(L.t_down, lat * fexp) * e, fexp, lat, adn, adwn, 1,
                      slp, 0, (int) lat);
            for (size_t i = 0; i < lat; ++i) accw[t * lat + i] += slot[i] * R.weights[t * k + j];
        }
    CHECK(R.acc == accw, "tiny-mx blk.2: acc == the lane's up -> down over the picks (bit-exact)");

    // expert 0's rows: core vs lane, direct (the golden's latent row 0 as the input)
    std::vector<float> acore(fexp), slate(lat), alane(fexp), slane(lat);
    float* alp[1] = {alane.data()};
    float* slnp[1] = {slane.data()};
    expert_up(L.t_up, L.up, lat, fexp, R.latent.data(), acore.data(), p.clamp);
    expert_down(L.t_down, L.down, fexp, lat, acore.data(), slate.data());
    act_quant(L.t_up, R.latent.data(), lat, acu.data(), adu.data());
    const int8_t* aup[1] = {acu.data()};
    const float* adup[1] = {adu.data()};
    up_tier(tier(), L.t_up, L.up, lat, fexp, aup, adup, 1, alp, p.clamp, 0, (int) fexp);
    CHECK(acore == alane, "tiny-mx blk.2 expert 0: up == the core's (bit-exact)");
    act_quant(L.t_down, acore.data(), fexp, acd.data(), add.data());
    const int8_t* adn[1] = {acd.data()};
    const float* adwn[1] = {add.data()};
    down_tier(tier(), L.t_down, L.down, fexp, lat, adn, adwn, 1, slnp, 0, (int) lat);
    CHECK(slate == slane, "tiny-mx blk.2 expert 0: down == the core's (bit-exact)");
    std::printf("tiny-mx blk.2: the lane reproduces moe_forward's acc and expert 0's rows bit for bit\n");
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        tiers();
        known_answer();
        vs_core(kTypeMXFP4, "MXFP4", 64, 96);
        vs_core(kTypeMXFP4, "MXFP4", 256, 64);
        vs_core(kTypeMXFP4, "MXFP4", 768, 32);
        vs_core(kTypeQ2_K, "Q2_K", 256, 256);
        vs_core(kTypeQ2_K, "Q2_K", 512, 256);
        vs_core(kTypeQ2_K, "Q2_K", 768, 256);   // odd multiple of 256 (not a power of two)
        vs_core(kTypeIQ3_S, "IQ3_S", 256, 256);
        vs_core(kTypeIQ3_S, "IQ3_S", 512, 256);
        vs_core(kTypeIQ3_S, "IQ3_S", 768, 256);   // odd multiple of 256 (not a power of two)
        tier_identity(kTypeMXFP4, "MXFP4", 256, 30);
        tier_identity(kTypeQ2_K, "Q2_K", 256, 30);
        tier_identity(kTypeIQ3_S, "IQ3_S", 256, 30);
        // N1.3: the UD packs' K-quant / IQ expert rows (UD-Q4_K_XL's Q4_K / Q5_K / Q6_K, the IQ2 / IQ3 / IQ1
        // quants of the small packs), bit for bit the core's; nc-gl-quant-types adds Q3_K and IQ4_XS
        const struct { uint32_t t; const char* n; } kq[] = {
            {kTypeQ4_K, "Q4_K"},       {kTypeQ5_K, "Q5_K"},       {kTypeQ6_K, "Q6_K"},       {kTypeQ3_K, "Q3_K"},
            {kTypeIQ4_XS, "IQ4_XS"},   {kTypeIQ2_XXS, "IQ2_XXS"},
            {kTypeIQ2_XS, "IQ2_XS"},   {kTypeIQ2_S, "IQ2_S"},     {kTypeIQ3_XXS, "IQ3_XXS"}, {kTypeIQ1_S, "IQ1_S"}};
        for (const auto& q : kq) {
            vs_core(q.t, q.n, 256, 256);
            vs_core(q.t, q.n, 512, 256);
            vs_core(q.t, q.n, 768, 256);   // odd multiple of 256 (not a power of two)
            tier_identity(q.t, q.n, 256, 30);
            // the production widths against the double sum (nc-lane-fix-142 step 1):
            // up 768 -> 4096, down 4096 -> 768 on the chain's up outputs, and in 1024
            vs_double(q.t, q.n, 768, 4096, false);
            vs_double(q.t, q.n, 4096, 768, true);
            vs_double(q.t, q.n, 1024, 1024, false);
        }
        vs_double(kTypeQ2_K, "Q2_K", 768, 4096, false);
        vs_double(kTypeQ2_K, "Q2_K", 4096, 768, true);
        vs_double(kTypeQ2_K, "Q2_K", 1024, 1024, false);
        vs_double(kTypeIQ3_S, "IQ3_S", 768, 4096, false);
        vs_double(kTypeIQ3_S, "IQ3_S", 4096, 768, true);
        vs_double(kTypeIQ3_S, "IQ3_S", 1024, 1024, false);
        // every Q8_K type, unaligned weights and outputs, an odd window [1, 127): the vector rows
        // against the scalar row on every tier this CPU runs (q8k_close where a vector row runs)
        for (const auto& q : kq) unaligned(q.t, q.n);
        unaligned(kTypeQ2_K, "Q2_K");
        unaligned(kTypeIQ3_S, "IQ3_S");
        guards();
        fixture_experts();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_moe_cpu_lane_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}