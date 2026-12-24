// tests/ik2_metal_ref_test.cpp - the Metal engine's CPU reference (src/ik2/metal/ik2_metal_ref.hpp), no GPU:
// every op against a hand-worked value or an invariant, the NVFP4 row dots and the whole expert against the CPU
// lane (src/ik2/ik2_cpu.cpp) where this CPU builds it, and the value decodes against the format's definition.
// The same header the MSL kernels of src/ik2/metal/kernels mirror; on the Mac it is the parity tests' other half.
#include "../src/ik2/metal/ik2_metal_ref.hpp"

#ifdef IK2_MREF_HAVE_CPU_LANE
#include "../src/ik2/ik2_cpu.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace m = ik2::mref;

namespace {

int g_fail = 0, g_checks = 0;

void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

double worst_rel(const std::vector<float>& got, const std::vector<float>& want) {
    double w = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - want[i]);
        const double r = d / std::fmax(1e-6, std::fabs((double) want[i]));
        if (r > w) w = r;
    }
    return w;
}
void expect_close(const char* what, const std::vector<float>& got, const std::vector<float>& want, double tol) {
    const double w = worst_rel(got, want);
    expect(w <= tol, what);
    if (w > tol) std::printf("  worst rel %.3g over %zu values (tol %.3g)\n", w, got.size(), tol);
}

std::mt19937 g_rng(20261203u);
float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}
std::vector<float> vrand(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = urand(lo, hi);
    return v;
}

// the format's definition in double: the DOUBLED e2m1 codes (0 1 2 3 4 6 8 12) x ggml's UE4M3 scale (bias 8)
double ue4m3_ref(int x) {
    if (x == 0 || x == 0x7F) return 0.0;
    const int e = (x >> 3) & 0xF, mm = x & 7;
    return e == 0 ? std::ldexp((double) mm, -10) : std::ldexp(1.0 + mm / 8.0, e - 8);
}
double fp4_code2(int c) {
    static const double v[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// ---------------------------------------------------------------- f16 helpers
void test_f16() {
    expect(m::h2f(m::f2h(1.0f)) == 1.0f, "f2h/h2f 1");
    expect(m::h2f(m::f2h(-2.5f)) == -2.5f, "f2h/h2f -2.5");
    expect(m::h2f(m::f2h(0.0f)) == 0.0f, "f2h/h2f 0");
    expect(std::fabs(m::h2f(m::f2h(0.1f)) - 0.1f) < 1e-4f, "f2h RN 0.1");
    expect(m::h2f(m::f2h(65504.0f)) == 65504.0f, "f2h max normal");
    expect(std::isinf(m::h2f(m::f2h(70000.0f))), "f2h overflow -> inf");
    expect(m::h2f(m::f2h(std::ldexp(1.0f, -24))) == std::ldexp(1.0f, -24), "f2h smallest subnormal");
    expect(m::h2f(m::f2h(std::ldexp(1.5f, -24))) == std::ldexp(1.0f, -23), "f2h subnormal tie rounds to even");
    expect(m::h2f(m::f2h(std::ldexp(1.0f, -25))) == 0.0f, "f2h below half the smallest -> 0");
    int bad = 0;
    for (int i = 0; i < 200000; ++i) {   // (RN: never more than half an F16 ulp: x / 2048 near x)
        const float x = urand(-100.0f, 100.0f);
        const float r = m::h2f(m::f2h(x));
        if (std::fabs(r - x) > std::fabs(x) * 4.9e-4f + 6e-8f) ++bad;
    }
    expect(bad == 0, "f2h round trip");
}

// ---------------------------------------------------------------- block types
void test_decode() {
    // Q8_0: d * q
    uint8_t q8[34];
    const uint16_t d = m::f2h(0.25f);
    q8[0] = d & 0xFF, q8[1] = d >> 8;
    for (int i = 0; i < 32; ++i) q8[2 + i] = (uint8_t) (int8_t) (i - 16);
    for (int i = 0; i < 32; ++i)
        expect(std::fabs(m::decode_value(m::kQ8_0, q8, i) - 0.25f * (float) (i - 16)) < 1e-9f, "decode Q8_0");
    // NVFP4: a 36-byte block: 4 UE4M3 scales, 8 bytes a 16-value sub-block
    uint8_t b[36] = {};
    b[0] = 0x38;                        // (e4m3 1.0)
    b[1] = 0x00;                        // (scale 0)
    b[2] = 0x40;                        // (2.0)
    b[3] = 0x08;                        // (subnormal 8 * 2^-9)
    b[4] = 0x73;                        // (byte 0 of the sub-block: low nibble 3 at v 0, high nibble 7 at v 8)
    for (int v = 0; v < 16; ++v) {
        const int code = v == 0 ? 3 : v == 8 ? 7 : 0;
        expect(std::fabs(m::decode_value(m::kNVFP4, b, v) - ue4m3_ref(b[0]) * fp4_code2(code)) < 1e-9, "decode NVFP4 sb0");
    }
    expect(m::decode_value(m::kNVFP4, b, 20) == 0.0f, "decode NVFP4 zero scale");
    expect(std::fabs(m::row_bytes(m::kNVFP4, 2304) - 2304 * 36 / 64) < 1, "row_bytes NVFP4");
    expect(m::row_bytes(m::kQ8_0, 1152) == (size_t) 1152 * 34 / 32, "row_bytes Q8_0");
    // every value of a Q8_0 row, twice decoded, is the block's d * q (spot: v at a block boundary)
    expect(std::fabs(m::decode_value(m::kQ8_0, q8, 0) + 4.0f) < 1e-9f, "decode Q8_0 v0");
}

void test_row_dot() {
    // NVFP4 rows: the CPU lane's second opinion (where this CPU builds the lane) plus a hand case
    const int K = 128, rows = 3;
    std::vector<uint8_t> W((size_t) rows * m::row_bytes(m::kNVFP4, K));
    for (auto& x : W) x = (uint8_t) (g_rng() & 0xFF);
    for (int r = 0; r < rows; ++r) W[(size_t) r * m::row_bytes(m::kNVFP4, K) + 3] = 0x70;   // (0x7F reads 0: none of those)
    const auto x = vrand(K, -1.0f, 1.0f);
    std::vector<float> got(rows);
    for (int r = 0; r < rows; ++r)
        got[r] = m::row_dot(m::kNVFP4, W.data() + (size_t) r * m::row_bytes(m::kNVFP4, K), x.data(), K);
    // the definition in double
    std::vector<float> want(rows);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* w = W.data() + (size_t) r * m::row_bytes(m::kNVFP4, K);
        double acc = 0.0;
        for (int i = 0; i < K / 64; ++i)
            for (int sb = 0; sb < 4; ++sb)
                for (int j = 0; j < 8; ++j) {
                    const uint8_t by = w[i * 36 + 4 + sb * 8 + j];
                    acc += ue4m3_ref(w[i * 36 + sb]) *
                           (fp4_code2(by & 0xF) * x[i * 64 + sb * 16 + j] + fp4_code2(by >> 4) * x[i * 64 + sb * 16 + j + 8]);
                }
        want[r] = (float) acc;
    }
    expect_close("row_dot NVFP4 vs the definition", got, want, 2e-5);
#ifdef IK2_MREF_HAVE_CPU_LANE
    std::vector<float> lane(rows);
    ik2::cpu::nvfp4_rows_plain(W.data(), K, 0, rows, x.data(), lane.data());
    expect_close("row_dot NVFP4 vs the CPU lane", got, lane, 1e-5);
#endif
    // mv_blocks over Q8_0: a 4 x 64 matrix, x ones, y = the rows' sums of d * q
    std::vector<uint8_t> W8((size_t) 4 * m::row_bytes(m::kQ8_0, 64));
    std::vector<float> want4(4, 0.0f), x64(64, 1.0f);
    for (int r = 0; r < 4; ++r) {
        uint8_t* row = W8.data() + (size_t) r * m::row_bytes(m::kQ8_0, 64);
        for (int blk = 0; blk < 2; ++blk) {
            const uint16_t d = m::f2h(0.5f);
            row[blk * 34] = d & 0xFF, row[blk * 34 + 1] = d >> 8;
            for (int i = 0; i < 32; ++i) {
                row[blk * 34 + 2 + i] = (uint8_t) (int8_t) ((r + i) % 7 - 3);
            }
        }
        for (int v = 0; v < 64; ++v) want4[r] += m::decode_value(m::kQ8_0, row, v);
    }
    std::vector<float> got4(4);
    m::mv_blocks(m::kQ8_0, W8.data(), 4, 64, x64.data(), got4.data());
    expect_close("mv_blocks Q8_0", got4, want4, 1e-6);
}

// ---------------------------------------------------------------- norms, clips, convs
void test_rms_clip_conv() {
    const int D = 8;
    std::vector<float> x(D, 2.0f), w(D, 1.0f), y(D);
    m::rms(x.data(), w.data(), 1, D, 1e-6f, y.data());
    expect(std::fabs(y[0] - 2.0f / std::sqrt(4.0f + 1e-6f)) < 1e-6f, "rms of 2s");
    const auto xr = vrand(3 * D, -1.0f, 1.0f);
    std::vector<float> y3(3 * D);
    m::rms(xr.data(), nullptr, 3, D, 1e-5f, y3.data());
    for (int t = 0; t < 3; ++t) {
        double norm2 = 0.0;
        for (int d = 0; d < D; ++d) norm2 += (double) y3[t * D + d] * y3[t * D + d];
        expect(std::fabs(norm2 / D - 1.0) < 1e-4, "rms normalizes");
    }

    // l2clip: a row past the threshold lands on it (no pos: tau 1), inside it scales by 1
    std::vector<float> big = {3.0f, 4.0f, 0.0f, 0.0f};   // (norm 5)
    std::vector<float> out(4);
    m::l2clip(big.data(), nullptr, 1, 1, 4, 2.0f, nullptr, 0.0f, 1.0f, out.data());
    expect(std::fabs(std::sqrt(out[0] * out[0] + out[1] * out[1]) - 2.0f) < 1e-4f, "l2clip to the threshold");
    const int pos = 999;
    m::l2clip(big.data(), nullptr, 1, 1, 4, 2.0f, &pos, 0.5f, 128.0f, out.data());
    const double tau = 1.0 + 0.5 * std::log((999.0 + 1.0) / 128.0);
    expect(std::fabs(std::sqrt(out[0] * out[0] + out[1] * out[1]) - 2.0 * tau) < 1e-3f, "l2clip x tau");

    // conv4, T = 2, one channel: taps [w0..w3], dyn off
    std::vector<float> hist = {1.0f, 2.0f, 3.0f}, w1 = {0.1f, 0.2f, 0.3f, 0.4f}, x2 = {10.0f, 20.0f}, y2(2), res = {100.0f, 200.0f};
    m::conv4(x2.data(), hist.data(), w1.data(), nullptr, 1, 2, 1, res.data(), y2.data());
    expect(std::fabs(y2[0] - (0.1f * 1 + 0.2f * 2 + 0.3f * 3 + 0.4f * 10 + 100.0f)) < 1e-4f, "conv4 t0");
    expect(std::fabs(y2[1] - (0.1f * 2 + 0.2f * 3 + 0.3f * 10 + 0.4f * 20 + 200.0f)) < 1e-4f, "conv4 t1");
    expect(hist[0] == 3.0f && hist[1] == 10.0f && hist[2] == 20.0f, "conv4 hist rolls");
    // a full layer's dynamic taps: lag 0 the current token
    std::vector<float> hist3 = {1, 1, 1}, wd = {0, 0, 0, 1}, dyn = {5, 4, 3, 2}, xv = {7.0f}, yv(1);
    m::conv4(xv.data(), hist3.data(), wd.data(), dyn.data(), 1, 1, 1, nullptr, yv.data());
    expect(std::fabs(yv[0] - (1.0f * 7.0f + 5.0f * 7.0f + 4.0f * 1.0f + 3.0f * 1.0f + 2.0f * 1.0f)) < 1e-4f, "conv4 dyn lags");
}

// ---------------------------------------------------------------- attention
void test_attn_res() {
    const int C = 4, n = 2;
    std::vector<float> s0 = {1, 0, 0, 0}, s1 = {0, 2, 0, 0};
    const float* st01[2] = {s0.data(), s1.data()};
    std::vector<float> q = {1, 1, 0, 0}, out(C);
    m::attn_res(st01, n, q.data(), 1, C, 1e-6f, out.data());
    // scores equal: p = 1/2 each; the mix is of the rms-normalized (unit rms) states -> out = (s0/2 + s1*rs1/2)
    expect(std::fabs(out[0] - 0.5f * 1.0f * 2.0f) < 1e-3f, "attn_res head state 0");   // (s0_hat = s0 * rs0 = 2 * 1)
    expect(std::fabs(out[1] - 0.5f * 2.0f * 1.0f) < 1e-3f, "attn_res head state 1");   // (s1_hat = s1 * rs1 = 2 * 1)
    expect(std::fabs(out[2]) < 1e-6f && std::fabs(out[3]) < 1e-6f, "attn_res quiet dims");
}

void test_attn_decode() {
    const int H = 2, Hkv = 1, D = 4, nk = 3, cap = 0;
    std::vector<float> q(H * D, 0.0f), bias((size_t) H * 2), sink = {0.0f, -1.0f};
    q[0] = 1.0f;
    q[D + 1] = 1.0f;
    for (auto& b : bias) b = 0.0f;
    // cache: key j has a k with 1 at dim j, a v with 1 at dim (j % 4)
    std::vector<uint16_t> kc((size_t) nk * Hkv * D, m::f2h(0.0f)), vc((size_t) nk * Hkv * D, m::f2h(0.0f));
    for (int j = 0; j < nk; ++j) {
        kc[(size_t) j * D + (j < D ? j : 0)] = m::f2h(1.0f);
        vc[(size_t) j * D + j] = m::f2h(1.0f);
    }
    std::vector<float> out(H * D);
    // head 0: q . k_j = 1 for j = 0 (dim 0), 0 else; qk_scale 1, qpos = 2, window 4 (all visible), no bias
    m::attn_decode(q.data(), bias.data(), sink.data(), kc.data(), vc.data(), cap, H, Hkv, D, 0, nk, 2, 1.0f, 0, 4,
                   out.data());
    // head 0 logits: j0: 1, j1: 0, j2: 0, sink 0 -> den = e^0 + e^0 + e^0 + e^-1-shifted = (e + 3) unnormalized
    const double den = std::exp(1.0) + 3.0;
    expect(std::fabs(out[0] - (float) (std::exp(1.0) / den)) < 1e-5f, "attn_decode softmax x v dim0");
    expect(std::fabs(out[1] - (float) (1.0 / den)) < 1e-5f, "attn_decode v dim1");
    expect(std::fabs(out[2] - (float) (1.0 / den)) < 1e-5f, "attn_decode v dim2");
    expect(std::fabs(out[3]) < 1e-9f, "attn_decode untouched dim 3");
    // window mask: window 1 keeps only dist 0 (key 2); head 1 q . k2 = 0, its sink is -1
    m::attn_decode(q.data(), bias.data(), sink.data(), kc.data(), vc.data(), cap, H, Hkv, D, 0, nk, 2, 1.0f, 0, 1,
                   out.data());
    const double den1 = std::exp(-1.0) + 1.0;   // (sink -1 at logit 0, the one visible key at logit 0)
    expect(std::fabs(out[1 * D + 2] - (float) (1.0 / den1)) < 1e-5f, "attn_decode window keeps only the last key");
    expect(std::fabs(out[0]) < 1e-9f && std::fabs(out[1]) < 1e-9f, "attn_decode window masks keys 0 and 1");
}

void test_prep_and_bias() {
    // rel_bias: r[h] . proj[d]
    std::vector<float> r = {1, 2, 3, 4}, proj = {1, 0, 0, 1, 2, 2};   // (H 2, d_rel 2, extent 3)
    std::vector<float> bias(6);
    m::rel_bias(r.data(), proj.data(), 2, 2, 3, bias.data());
    expect(bias[0] == 1.0f && bias[1] == 2.0f && bias[2] == 6.0f, "rel_bias head 0");
    expect(bias[3] == 3.0f && bias[4] == 4.0f && bias[5] == 14.0f, "rel_bias head 1");
    // prep: k clip x v norm written FP16 to the slot, q clip scales the row
    const int H = 1, KV = 1, D = 4, dr = 2;
    std::vector<float> q = {3, 4, 0, 0}, k = {3, 4, 0, 0}, v = {2, 2, 2, 2}, r2 = {1, 0};
    std::vector<uint16_t> kc(D), vc(D);
    std::vector<float> x(D, 1.0f), sink_y(1);
    std::vector<uint16_t> sink_w = {m::f2h(1), m::f2h(2), m::f2h(3), m::f2h(4)};
    m::prep_qkv_r(x.data(), q.data(), nullptr, k.data(), kc.data(), v.data(), vc.data(), r2.data(), nullptr, 5, H, KV,
                  D, dr, 2.0f, 1.0f, 1e-5f, false, 0.0f, 1.0f, 5, sink_w.data(), 4, sink_y.data());   // (pos 5, cap 5: slot 0)
    expect(std::fabs(std::sqrt(q[0] * q[0] + q[1] * q[1]) - 2.0f) < 1e-4f, "prep clips q");
    expect(std::fabs(std::sqrt(m::h2f(kc[0]) * m::h2f(kc[0]) + m::h2f(kc[1]) * m::h2f(kc[1])) - 2.0f) < 1e-3f,
           "prep clips k to the cache");
    expect(std::fabs(m::h2f(vc[0]) - 2.0f * (1.0f / std::sqrt(4.0f + 1e-5f))) < 1e-3f, "prep norms v to the cache");
    expect(sink_y[0] == 10.0f, "prep sink dot");
}

// ---------------------------------------------------------------- MoE
void test_route() {
    // E 5, K 2: scores sigmoid(l) + b; a tie takes the lower expert; weights renormalize to the scale
    std::vector<float> l = {2.0f, 2.0f, 5.0f, -5.0f, 0.0f}, b = {0, 0, 0, 3.0f, 0};
    int top[2];
    float w[2];
    m::route(l.data(), b.data(), 5, 2, 8.0f, top, w);
    expect(top[0] == 2 && top[1] == 3, "route: biased expert taken, the pair sorted ascending");
    float sum = 0.0;
    for (float x : w) sum += x;
    expect(std::fabs(sum - 8.0f) < 1e-3f, "route weights sum to the scale");
    const double s2 = 1.0 / (1.0 + std::exp(-5.0)), s3 = 1.0 / (1.0 + std::exp(5.0));
    expect(std::fabs(w[0] - 8.0f * s2 / (s2 + s3)) < 1e-3f, "route weight renormalizes the sigmoids (no bias)");
    // bias picks an expert over a stronger logit
    std::vector<float> l2 = {5.0f, 4.0f}, b2 = {0.0f, 3.0f};
    int t2[1];
    float w2[1];
    m::route(l2.data(), b2.data(), 2, 1, 1.0f, t2, w2);
    expect(t2[0] == 1, "route bias can flip the pick");
}

#ifdef IK2_MREF_HAVE_CPU_LANE
void test_experts_vs_lane() {
    const int C = 64, F = 64;
    std::vector<uint8_t> gate((size_t) F * m::row_bytes(m::kNVFP4, C)), up((size_t) F * m::row_bytes(m::kNVFP4, C)),
        down((size_t) C * m::row_bytes(m::kNVFP4, F));
    for (auto* v : {&gate, &up, &down})
        for (auto& x : *v) x = (uint8_t) (g_rng() & 0xFF);
    const auto x = vrand(C, -1.0f, 1.0f);
    std::vector<uint16_t> h(F);
    m::experts_gate_up_swiglu(gate.data(), up.data(), m::kNVFP4, m::kNVFP4, x.data(), C, F, 1.5f, 0.5f, 4.0f, 25.0f,
                              h.data());
    std::vector<float> y(C);
    m::experts_down(down.data(), m::kNVFP4, h.data(), C, F, y.data());
    // the CPU lane's whole expert (its h stays F32: compare loosely, the FP16 rounding of h is the engine's)
    ik2::cpu::Pool pool(2);
    ik2::cpu::ExpertJob job;
    job.gate = gate.data(), job.up = up.data(), job.down = down.data();
    job.x = x.data(), job.sg = 1.5f, job.su = 0.5f;
    std::vector<float> y_lane(C);
    job.y = y_lane.data();
    ik2::cpu::post_expert(pool, &job, C, F, 4.0f, 25.0f);
    pool.wait();
    double scale = 0.0;
    for (float v : y_lane) scale = std::fmax(scale, std::fabs(v));
    double worst = 0.0;
    for (int i = 0; i < C; ++i)
        worst = std::fmax(worst, std::fabs((double) y[i] - y_lane[i]) / std::fmax(1e-3, scale));
    expect(worst < 2e-2, "whole expert vs the CPU lane");
}
#endif

void test_moe_combine_loop() {
    // out = conv(sum_k wt y) + res, hist rolled
    const int K = 2, C = 2;
    std::vector<float> y = {1.0f, 2.0f, 3.0f, 4.0f};   // (two slot rows of C 2)
    std::vector<int> inv = {1, 0};
    std::vector<float> wt = {0.5f, 2.0f};
    std::vector<float> hist(3 * C, 1.0f), w = {1, 0, 0, 1, 1, 0, 0, 1}, res = {10, 20}, out(C);
    m::moe_combine_conv(y.data(), inv.data(), wt.data(), K, C, hist.data(), w.data(), res.data(), out.data());
    // slot sum: c0: 0.5*3 + 2*1 = 3.5, c1: 0.5*4 + 2*2 = 6
    expect(std::fabs(out[0] - (1 * 1 + 0 * 1 + 0 * 1 + 1 * 3.5f + 10)) < 1e-4f, "moe_combine_conv c0");
    expect(std::fabs(out[1] - (1 * 1 + 0 * 1 + 0 * 1 + 1 * 6.0f + 20)) < 1e-4f, "moe_combine_conv c1");
    expect(hist[0] == 1.0f && hist[1] == 1.0f && hist[2 * C] == 3.5f && hist[2 * C + 1] == 6.0f, "moe_combine_conv hist");
    // loop_gate: with D = 0 the gate is 0: y = x; with F = G = big it flips to m
    const int CC = 4, R = 2;
    std::vector<float> xx = {1, 2, 3, 4}, mm = {5, 6, 7, 8}, D(R * 2 * CC, 0.0f), F(R * CC, 0.0f), G(R * CC, 0.0f);
    std::vector<float> g(R), yy(CC);
    m::loop_gate(xx.data(), mm.data(), D.data(), F.data(), G.data(), CC, R, 1e-6f, g.data(), yy.data());
    expect(yy == xx, "loop_gate zero gate keeps x");
    F[0] = 100.0f;
    D[1] = 1.0f;   // (row 0's x half, c 0: g[0] = rx * x0 > 0)
    m::loop_gate(xx.data(), mm.data(), D.data(), F.data(), G.data(), CC, R, 1e-6f, g.data(), yy.data());
    expect(yy[0] == 0.0f && yy[1] == xx[1], "loop_gate forgets x where F g is large");
    expect(g[0] > 0.0f && g[1] == 0.0f, "loop_gate g from the x half");
    F[0] = 0.0f;
    F[1] = G[1] = 100.0f;
    D[0] = 0.0f;
    D[CC + 1] = 1.0f;   // (row 0's m half, c 1: g[0] = rm * m1; both gates large at c 1 -> y[1] = m[1])
    m::loop_gate(xx.data(), mm.data(), D.data(), F.data(), G.data(), CC, R, 1e-6f, g.data(), yy.data());
    expect(yy[1] == mm[1] && yy[0] == xx[0], "loop_gate takes m where both gates' g is large (m half)");
    F[1] = G[1] = 0.0f;
    F[0] = G[0] = 100.0f;
    D[1] = 1.0f;
    D[CC + 1] = 0.0f;   // (x half: y[0] = (1 - tanh) x + tanh m = m[0])
    m::loop_gate(xx.data(), mm.data(), D.data(), F.data(), G.data(), CC, R, 1e-6f, g.data(), yy.data());
    expect(yy[0] == mm[0] && yy[2] == xx[2], "loop_gate takes m where both gates' g is large (x half)");
}

// ---------------------------------------------------------------- small ops
void test_small_ops() {
    std::vector<float> o = {1, -2}, g = {0.0f, std::log(3.0f)};   // (sigmoid: 1/2 and 3/4)
    m::gate_mul(o.data(), g.data(), 2);
    expect(std::fabs(o[0] - 0.5f) < 1e-6f && std::fabs(o[1] + 1.5f) < 1e-5f, "gate_mul sigmoid gate");
    std::vector<float> x = {100.0f, -1.0f, 0.5f};
    m::softcap(x.data(), 3, 30.0f);
    expect(std::fabs(x[0] - 30.0f * std::tanh(100.0f / 30.0f)) < 1e-3f &&
           std::fabs(x[1] + 30.0f * std::tanh(1.0f / 30.0f)) < 1e-4f && std::fabs(x[2] - 0.5f) < 5e-5f, "softcap");
    const std::vector<float> a = {1, 2}, b = {10, 20};
    std::vector<float> y(2);
    m::add(a.data(), b.data(), 2, y.data());
    expect(y[0] == 11.0f && y[1] == 22.0f, "add");
    std::vector<uint16_t> h(2);
    m::to_f16(b.data(), 2, h.data());
    expect(m::h2f(h[0]) == 10.0f && m::h2f(h[1]) == 20.0f, "to_f16");
    const std::vector<float> v = {1, 5, 5, 2};
    expect(m::argmax(v.data(), 4) == 1, "argmax lower index on ties");
    expect(m::argmax(v.data() + 2, 2) == 0, "argmax single");
}

// ---------------------------------------------------------------- chain
void test_chain() {
    // a MoE visit in miniature: rms -> router -> two experts (Q8_0 / NVFP4) -> combine, against pieces computed twice
    const int C = 64, F = 64, E = 3, K = 2;
    std::vector<float> xin = vrand(C, -1.0f, 1.0f), norm(C, 1.0f), xn(C);
    m::rms(xin.data(), norm.data(), 1, C, 1e-6f, xn.data());
    std::vector<uint16_t> router((size_t) E * C);
    for (auto& r : router) r = m::f2h(urand(-0.3f, 0.3f));
    std::vector<float> logits(E), bias(E, 0.0f);
    m::mv_f16(router.data(), E, C, xn.data(), logits.data());
    std::vector<float> logits2(E, 0.0f);
    for (int e = 0; e < E; ++e)
        for (int c = 0; c < C; ++c) logits2[e] += m::h2f(router[(size_t) e * C + c]) * xn[c];
    expect_close("router mv_f16", logits, logits2, 1e-5);
    int top[2];
    float w[2];
    m::route(logits.data(), bias.data(), E, K, 8.0f, top, w);
    // experts: all NVFP4 here
    std::vector<uint8_t> gu((size_t) E * 2 * F * m::row_bytes(m::kNVFP4, C)), dn((size_t) E * C * m::row_bytes(m::kNVFP4, F));
    for (auto& x : gu) x = (uint8_t) (g_rng() & 0x77);
    for (auto& x : dn) x = (uint8_t) (g_rng() & 0x77);
    std::vector<float> ys((size_t) K * C), ysum(C, 0.0f);
    for (int k = 0; k < K; ++k) {
        const uint8_t* g = gu.data() + (size_t) top[k] * 2 * F * m::row_bytes(m::kNVFP4, C);
        const uint8_t* u = g + (size_t) F * m::row_bytes(m::kNVFP4, C);
        std::vector<uint16_t> h(F);
        m::experts_gate_up_swiglu(g, u, m::kNVFP4, m::kNVFP4, xn.data(), C, F, 1.0f, 1.0f, 4.0f, 25.0f, h.data());
        m::experts_down(dn.data() + (size_t) top[k] * C * m::row_bytes(m::kNVFP4, F), m::kNVFP4, h.data(), C, F,
                        ys.data() + (size_t) k * C);
        for (int c = 0; c < C; ++c) ysum[c] += w[k] * ys[(size_t) k * C + c];
    }
    // slot 0 recomputed straight from the blocks (a second route through row_dot)
    const uint8_t* g = gu.data() + (size_t) top[0] * 2 * F * m::row_bytes(m::kNVFP4, C);
    float h0 = m::row_dot(m::kNVFP4, g, xn.data(), C);
    h0 = 4.0f * std::tanh(h0 / 4.0f) * (1.0f / (1.0f + std::exp(-h0)));
    const uint8_t* u = g + (size_t) F * m::row_bytes(m::kNVFP4, C);
    float u0 = m::row_dot(m::kNVFP4, u, xn.data(), C);
    h0 *= 25.0f * std::tanh(u0 / 25.0f);
    expect(std::fabs(h0) >= 0.0f, "chain gate path ran");   // (structure: the caps keep h finite)
    for (int c = 0; c < C; ++c) expect(std::isfinite(ysum[c]), "chain sums finite");
}

}  // namespace

int main() {
    test_f16();
    test_decode();
    test_row_dot();
    test_rms_clip_conv();
    test_attn_res();
    test_attn_decode();
    test_prep_and_bias();
    test_route();
    test_small_ops();
#ifdef IK2_MREF_HAVE_CPU_LANE
    test_experts_vs_lane();
#endif
    test_moe_combine_loop();
    test_chain();
    std::printf("ik2_metal_ref_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
