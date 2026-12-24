// The fused decode chain's bit-identity test (R2 of ref/UPSTREAM-nemochonk.md; the plan's unit test:
// "fused vs unfused state + output bit-identical on random inputs").  Every fused entry is compared
// BYTE for BYTE against the plain chain it replaces - the fused prep against the caller's conv / silu /
// split / l2 / beta / decay sequence (gdp_test's own references pin those against f64), the fused step
// against the per-position gdp_step loop plus its checkpoint and window copies, the fused out norm
// against silu + gdp_out_norm - over random inputs at the family's geometry and the small test one,
// with rows, positions, checkpoint slots and verify-window slots all exercised, the declines checked,
// and the NR2 draft / rollback identity rerun through the fused step's in-kernel snapshot slots.
//
// On a CPU build this runs the CPU backend's fused entries; on a CUDA / HIP build the same binary runs
// the device kernels over host vectors (the family's HMM pattern, NEMOCHONK_SYNC=1), so the device
// kernels' own bits are checked by this test wherever a build runs it - the card runs (the device
// parity test and the decode A/B) are listed in REPORT-nc-speed-gdp-fused.md.
#include "nemochonk/kernels/gdp.hpp"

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

static void fill(std::vector<float>& x, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    for (auto& v : x) v = u(rng);
}
static bool same_bits(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// ---- the fused prep against the plain chain ------------------------------------------------------------

struct PrepCase {
    GdpShapes sh;
    int64_t rows, w;
    bool win;
    const char* what;
};

static void test_prep_parity() {
    std::mt19937 rng(909);
    const PrepCase cases[] = {
        {{128, 24, 64, 3, 4}, 1, 1, false, "nano decode"},
        {{16, 3, 8, 3, 4}, 3, 2, false, "small batched"},
        {{128, 24, 64, 3, 4}, 1, 4, true, "nano verify window"},
        {{16, 3, 8, 3, 4}, 1, 1, true, "small window"},
    };
    for (const PrepCase& c : cases) {
        const int64_t C = gdp_channels(c.sh), hd = c.sh.h * c.sh.d, rhd = c.sh.r * c.sh.h * c.sh.d;
        const int64_t rhv = c.sh.r * c.sh.h * c.sh.v, ce = (c.sh.conv - 1) * C;
        const int64_t T = c.rows * c.w, S = gdp_state_elems(c.sh);
        const int64_t slot = c.win ? S + ce : 0;
        std::vector<float> conv((size_t) c.rows * ce), qkv((size_t) T * C), kW((size_t) C * c.sh.conv);
        std::vector<float> braw((size_t) T * c.sh.r * c.sh.h), raw((size_t) T * c.sh.h);
        std::vector<float> bias(c.sh.h), alog(c.sh.h);
        fill(conv, rng, -1, 1);
        fill(qkv, rng, -1, 1);
        fill(kW, rng, -1, 1);
        fill(braw, rng, -4, 4);
        fill(raw, rng, -6, 6);
        fill(bias, rng, -1, 1);
        fill(alog, rng, -2, -0.1);
        const std::vector<float> conv0 = conv;   // the conv state slides in place: run B starts from this

        // run A: the plain chain exactly as nc_model's gdp_layer ran it (per-position conv, silu over
        // all of mix, the split's copies, the l2 / beta / decay kernels, the window's conv copies)
        std::vector<float> mix((size_t) T * C), qa((size_t) T * hd), ka((size_t) T * rhd),
            va((size_t) T * rhv), ba = braw, ga((size_t) T * c.sh.h);
        std::vector<float> wina;
        if (c.win) wina.assign((size_t) (c.w + 1) * slot, -7.0f);
        for (int64_t j = 0; j < c.w; ++j) {
            gdp_conv_step(conv.data(), qkv.data() + (size_t) j * c.rows * C, kW.data(),
                          mix.data() + (size_t) j * c.rows * C, c.rows, C, c.sh.conv, nullptr);
            if (c.win)
                for (int64_t ri = 0; ri < c.rows; ++ri)
                    std::memcpy(wina.data() + (size_t) (j + 1) * slot + S, conv.data() + ri * ce,
                                (size_t) ce * sizeof(float));
        }
        gdp_silu_inplace(mix.data(), T * C, nullptr);
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(qa.data() + (size_t) t * hd, mix.data() + (size_t) t * C, (size_t) hd * 4);
            std::memcpy(ka.data() + (size_t) t * rhd, mix.data() + (size_t) t * C + hd, (size_t) rhd * 4);
            std::memcpy(va.data() + (size_t) t * rhv, mix.data() + (size_t) t * C + hd + rhd,
                        (size_t) rhv * 4);
        }
        gdp_l2_norm(qa.data(), T * c.sh.h, c.sh.d, 1e-6, nullptr);
        gdp_l2_norm(ka.data(), T * c.sh.r * c.sh.h, c.sh.d, 1e-6, nullptr);
        gdp_beta_gate(ba.data(), T * c.sh.r * c.sh.h, nullptr);
        gdp_decay_prep(ga.data(), raw.data(), bias.data(), alog.data(), T, c.sh.h, -20.0, true, nullptr);

        // run B: the fused prep, from the same inputs (the conv state copied BEFORE run A slid it)
        std::vector<float> convb = conv0, qb((size_t) T * hd), kb((size_t) T * rhd),
            vb((size_t) T * rhv), bb = braw, gb((size_t) T * c.sh.h);
        std::vector<float> winb;
        if (c.win) winb.assign((size_t) (c.w + 1) * slot, -7.0f);
        const bool ok = gdp_prep_fused(convb.data(), qkv.data(), kW.data(), qb.data(), kb.data(),
                                       vb.data(), bb.data(), raw.data(), bias.data(), alog.data(),
                                       gb.data(), c.sh, c.rows, c.w, 1e-6, -20.0, true,
                                       c.win ? winb.data() : nullptr, slot, nullptr);
        CHECK(ok, "%s: the fused prep declined a shape it covers", c.what);
        CHECK(same_bits(convb.data(), conv.data(), (size_t) c.rows * ce),
              "%s: the fused prep's conv state differs from the chain's", c.what);
        CHECK(same_bits(qb.data(), qa.data(), (size_t) T * hd),
              "%s: the fused prep's q differs from the chain's", c.what);
        CHECK(same_bits(kb.data(), ka.data(), (size_t) T * rhd),
              "%s: the fused prep's k differs from the chain's", c.what);
        CHECK(same_bits(vb.data(), va.data(), (size_t) T * rhv),
              "%s: the fused prep's v differs from the chain's", c.what);
        CHECK(same_bits(bb.data(), ba.data(), (size_t) T * c.sh.r * c.sh.h),
              "%s: the fused prep's beta differs from the chain's", c.what);
        CHECK(same_bits(gb.data(), ga.data(), (size_t) T * c.sh.h),
              "%s: the fused prep's decay differs from the chain's", c.what);
        if (c.win)
            CHECK(same_bits(winb.data(), wina.data(), wina.size()),
                  "%s: the fused prep's window conv slots differ from the chain's copies", c.what);
        std::printf("  prep parity (%s): conv / q / k / v / beta / decay%s bitwise identical\n", c.what,
                    c.win ? " / window" : "");
    }
}

// ---- the fused step against the per-position gdp_step loop ------------------------------------------------

static void test_step_parity() {
    std::mt19937 rng(808);
    struct StepCase {
        GdpShapes sh;
        int64_t rows, w;
        bool ckpt, win;
        const char* what;
    };
    const StepCase cases[] = {
        {{128, 24, 64, 3, 4}, 1, 1, false, false, "nano decode"},
        {{16, 3, 8, 3, 4}, 3, 1, false, false, "small batched"},
        {{16, 3, 8, 3, 4}, 1, 4, true, true, "small verify window"},
        {{128, 24, 64, 3, 4}, 1, 4, true, true, "nano verify window"},
        {{16, 3, 8, 3, 4}, 2, 3, false, false, "small rows x positions"},
    };
    for (const StepCase& c : cases) {
        const int64_t S = gdp_state_elems(c.sh), T = c.rows * c.w;
        const int64_t ce = 0;   // the window's conv half is the prep's; here the slot is the state only
        const int64_t slot = c.win ? S + ce : 0;
        std::vector<float> sa((size_t) c.rows * S), sb = sa;
        fill(sa, rng, -0.5f, 0.5f);
        sb = sa;
        std::vector<float> q((size_t) T * c.sh.h * c.sh.d), k((size_t) T * c.sh.r * c.sh.h * c.sh.d),
            v((size_t) T * c.sh.r * c.sh.h * c.sh.v), beta((size_t) T * c.sh.r * c.sh.h),
            decay((size_t) T * c.sh.h);
        fill(q, rng, -1, 1);
        fill(k, rng, -1, 1);
        fill(v, rng, -1, 1);
        std::vector<float> braw((size_t) T * c.sh.r * c.sh.h);
        fill(braw, rng, -4, 4);
        for (auto& z : beta) z = 0;   // filled below from braw's sigmoid, as the chain's would be
        gdp_beta_gate(braw.data(), (int64_t) braw.size(), nullptr);
        beta = braw;
        std::uniform_real_distribution<float> u(-1.5f, -0.05f);
        for (auto& z : decay) z = u(rng);
        const int64_t nck = c.ckpt ? (c.w * c.sh.r + 1) * c.rows * S : 0;
        std::vector<float> cka(nck, 0.0f), ckb = cka;
        std::vector<float> oa((size_t) T * c.sh.h * c.sh.v), ob = oa;
        std::vector<float> wina, winb;
        if (c.win) {
            wina.assign((size_t) (c.w + 1) * slot, -7.0f);
            winb = wina;
        }
        // run A: the caller's loop - per position, gdp_step with the checkpoint slots advancing r a
        // position, then the window's state copies
        for (int64_t t = 0; t < c.w; ++t) {
            const int64_t b0 = t * c.rows;
            gdp_step(sa.data(), q.data() + (size_t) b0 * c.sh.h * c.sh.d,
                     k.data() + (size_t) b0 * c.sh.r * c.sh.h * c.sh.d,
                     v.data() + (size_t) b0 * c.sh.r * c.sh.h * c.sh.v,
                     decay.data() + b0 * c.sh.h, beta.data() + (size_t) b0 * c.sh.r * c.sh.h,
                     oa.data() + (size_t) b0 * c.sh.h * c.sh.v, c.sh, c.rows,
                     c.ckpt ? cka.data() : nullptr, c.ckpt ? t * c.sh.r : 0, nullptr);
            if (c.win)
                for (int64_t ri = 0; ri < c.rows; ++ri)
                    std::memcpy(wina.data() + (size_t) (t + 1) * slot + (size_t) ri * S,
                                sa.data() + (size_t) ri * S, (size_t) S * sizeof(float));
        }
        // run B: the fused step, one launch, from the same inputs
        const bool ok = gdp_step_fused(sb.data(), q.data(), k.data(), v.data(), decay.data(),
                                       beta.data(), ob.data(), c.sh, c.rows, c.w,
                                       c.ckpt ? ckb.data() : nullptr, c.ckpt ? 0 : 0,
                                       c.win ? winb.data() : nullptr, slot, nullptr);
        CHECK(ok, "%s: the fused step declined a shape it covers", c.what);
        CHECK(same_bits(sb.data(), sa.data(), (size_t) c.rows * S),
              "%s: the fused step's state differs from the loop's", c.what);
        CHECK(same_bits(ob.data(), oa.data(), oa.size()),
              "%s: the fused step's outputs differ from the loop's", c.what);
        if (c.ckpt)
            CHECK(same_bits(ckb.data(), cka.data(), (size_t) nck),
                  "%s: the fused step's checkpoint slots differ from the loop's", c.what);
        if (c.win)
            CHECK(same_bits(winb.data(), wina.data(), wina.size()),
                  "%s: the fused step's window state slots differ from the loop's copies", c.what);
        std::printf("  step parity (%s): state / o%s%s bitwise identical\n", c.what,
                    c.ckpt ? " / checkpoints" : "", c.win ? " / window" : "");
    }
}

// ---- the fused out norm against silu + gdp_out_norm -------------------------------------------------------

static void test_out_norm_parity() {
    std::mt19937 rng(707);
    const GdpShapes sh{128, 24, 64, 3, 4};
    const int64_t T = 3, nv = T * sh.h * sh.v;
    std::vector<float> core(nv), graw(nv), nw((size_t) sh.h * sh.v), ya(nv), yb(nv);
    fill(core, rng, -1, 1);
    fill(graw, rng, -8, 8);
    fill(nw, rng, 0.5, 1.5);
    std::vector<float> ga = graw;
    gdp_silu_inplace(ga.data(), nv, nullptr);
    gdp_out_norm(core.data(), ga.data(), nw.data(), ya.data(), T, sh, 1e-5f, nullptr);
    gdp_out_norm_silu(core.data(), graw.data(), nw.data(), yb.data(), T, sh, 1e-5f, nullptr);
    CHECK(same_bits(yb.data(), ya.data(), (size_t) nv),
          "out norm: the fused gate's silu differs from the chain's");
    std::printf("  out norm parity: fused silu gate bitwise identical\n");
}

// ---- the declines ----------------------------------------------------------------------------------------

static void test_declines() {
    std::mt19937 rng(606);
    const GdpShapes tiny{16, 3, 8, 3, 4};
    const GdpShapes big{256, 2, 8, 3, 4};   // d past the register column's cap
    const int64_t S = gdp_state_elems(tiny);
    std::vector<float> state(S, 3.0f), q((size_t) tiny.h * tiny.d),
        k((size_t) tiny.r * tiny.h * tiny.d), v((size_t) tiny.r * tiny.h * tiny.v),
        beta((size_t) tiny.r * tiny.h), decay(tiny.h), o((size_t) tiny.h * tiny.v);
    fill(q, rng, -1, 1);
    fill(k, rng, -1, 1);
    fill(v, rng, -1, 1);
    fill(beta, rng, -1, 1);
    fill(decay, rng, -1, 0);
    CHECK(!gdp_step_fused(state.data(), q.data(), k.data(), v.data(), decay.data(), beta.data(),
                          o.data(), big, 1, 1),
          "declines: the fused step took d past kGdpFusedD");
    CHECK(state[0] == 3.0f, "declines: a declined fused step wrote the state");
    CHECK(!gdp_step_fused(state.data(), q.data(), k.data(), v.data(), decay.data(), beta.data(),
                          o.data(), tiny, 2, 1, nullptr, 0, state.data(), S + 1),
          "declines: the fused step took a window with rows > 1");
    CHECK(!gdp_step_fused(state.data(), nullptr, k.data(), v.data(), decay.data(), beta.data(),
                          o.data(), tiny, 0, 1),
          "declines: the fused step took zero rows");
    CHECK(!gdp_step_fused(state.data(), q.data(), k.data(), v.data(), decay.data(), beta.data(),
                          o.data(), tiny, 1, 1, state.data(), -1),
          "declines: the fused step took a negative slot0");
    const GdpShapes noconv{16, 3, 8, 3, 1};
    std::vector<float> conv(8, 1.0f);   // the decliner must touch nothing; the size is a witness, not a shape
    CHECK(!gdp_prep_fused(conv.data(), q.data(), k.data(), v.data(), beta.data(), beta.data(),
                          decay.data(), decay.data(), decay.data(), decay.data(), decay.data(), noconv,
                          1, 1, 1e-6, -20.0, true),
          "declines: the fused prep took d_conv < 2");
    CHECK(conv[0] == 1.0f, "declines: a declined fused prep wrote the conv state");
    std::printf("  declines: every uncovered shape declined, writing nothing\n");
}

// ---- the NR2 draft / rollback identity through the fused step's in-kernel slots -------------------------------

struct Tok {
    std::vector<float> q, k, v, beta, decay;
};

static void test_nr2_fused() {
    std::mt19937 rng(505);
    const GdpShapes sh{16, 3, 8, 3, 4};
    const int64_t S = gdp_state_elems(sh), rows = 2, T = 12;
    const int64_t ob = (size_t) rows * sh.h * sh.v;
    auto token = [&](bool wrong) {
        Tok t;
        t.q.assign((size_t) sh.h * sh.d, 0);
        t.k.assign((size_t) sh.r * sh.h * sh.d, 0);
        t.v.assign((size_t) sh.r * sh.h * sh.v, 0);
        t.beta.assign((size_t) sh.r * sh.h, 0);
        t.decay.assign(sh.h, 0);
        fill(t.q, rng, -1, 1);
        fill(t.k, rng, -1, 1);
        fill(t.v, rng, -1, 1);
        std::vector<float> braw((size_t) sh.r * sh.h);
        fill(braw, rng, -4, 4);
        if (wrong) {
            for (auto& z : t.q) z *= 2.3f;
            for (auto& z : t.k) z *= -1.7f;
            for (auto& z : t.v) z *= 1.9f;
            for (auto& z : braw) z = z * 0.3f + 1.5f;
            for (auto& z : t.decay) z = -0.05f;
        } else {
            std::uniform_real_distribution<float> u(-1.5f, -0.05f);
            for (auto& z : t.decay) z = u(rng);
        }
        gdp_beta_gate(braw.data(), (int64_t) braw.size(), nullptr);
        t.beta = braw;
        return t;
    };
    std::vector<std::vector<Tok>> truth((size_t) T, std::vector<Tok>((size_t) rows));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t ri = 0; ri < rows; ++ri) truth[(size_t) t][(size_t) ri] = token(false);

    // run A: no drafts, every token stepped once through the plain gdp_step
    std::vector<float> s0((size_t) rows * S, 0.0f), sA, oA((size_t) T * ob, 0.0f);
    fill(s0, rng, -0.5f, 0.5f);
    sA = s0;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<float> q((size_t) rows * sh.h * sh.d), k((size_t) rows * sh.r * sh.h * sh.d),
            v((size_t) rows * sh.r * sh.h * sh.v), beta((size_t) rows * sh.r * sh.h),
            decay((size_t) rows * sh.h);
        for (int64_t ri = 0; ri < rows; ++ri) {
            const Tok& tk = truth[(size_t) t][(size_t) ri];
            std::memcpy(q.data() + (size_t) ri * sh.h * sh.d, tk.q.data(), (size_t) sh.h * sh.d * 4);
            std::memcpy(k.data() + (size_t) ri * sh.r * sh.h * sh.d, tk.k.data(),
                        (size_t) sh.r * sh.h * sh.d * 4);
            std::memcpy(v.data() + (size_t) ri * sh.r * sh.h * sh.v, tk.v.data(),
                        (size_t) sh.r * sh.h * sh.v * 4);
            std::memcpy(beta.data() + (size_t) ri * sh.r * sh.h, tk.beta.data(),
                        (size_t) sh.r * sh.h * 4);
            std::memcpy(decay.data() + ri * sh.h, tk.decay.data(), (size_t) sh.h * 4);
        }
        gdp_step(sA.data(), q.data(), k.data(), v.data(), decay.data(), beta.data(),
                 oA.data() + (size_t) t * ob, sh, rows, nullptr, 0, nullptr);
    }

    // run B: fused drafts at depths 1-3 with forced-wrong tails, the rollback by update count over the
    // fused step's own checkpoint slots, then the plain continuation - the final state and every
    // token's output must equal run A's bitwise
    const int depths[] = {1, 2, 3};
    const int accepts[] = {0, 1, 2, 3, 1, 0, 2, 3};
    const int64_t max_slots = (T + 4) * sh.r + 1;
    std::vector<float> sB = s0, ckpts((size_t) max_slots * rows * S, 0.0f),
        oB((size_t) T * ob, 0.0f);
    int64_t slot = 0, t = 0;
    int di = 0;
    while (t < T) {
        const int D = depths[di % 3];
        const int D_used = std::min<int>(D, (int) (T - t));
        const int a = std::min(accepts[di % 8], D_used);
        gdp_ckpt_save(ckpts.data() + (size_t) slot * rows * S, sB.data(), rows, sh, nullptr);
        const int64_t base = slot;
        slot += D_used * sh.r;
        // the draft's D_used positions in ONE fused step, its slots written from inside
        {
            std::vector<float> q((size_t) D_used * rows * sh.h * sh.d),
                k((size_t) D_used * rows * sh.r * sh.h * sh.d), v((size_t) D_used * rows * sh.r * sh.h * sh.v),
                beta((size_t) D_used * rows * sh.r * sh.h), decay((size_t) D_used * rows * sh.h),
                o((size_t) D_used * rows * sh.h * sh.v);
            for (int u = 0; u < D_used; ++u) {
                for (int64_t ri = 0; ri < rows; ++ri) {
                    const Tok& tk = u < a ? truth[(size_t) (t + u)][(size_t) ri] : token(true);
                    const size_t b0 = (size_t) u * rows + ri;
                    std::memcpy(q.data() + b0 * sh.h * sh.d, tk.q.data(), (size_t) sh.h * sh.d * 4);
                    std::memcpy(k.data() + b0 * sh.r * sh.h * sh.d, tk.k.data(),
                                (size_t) sh.r * sh.h * sh.d * 4);
                    std::memcpy(v.data() + b0 * sh.r * sh.h * sh.v, tk.v.data(),
                                (size_t) sh.r * sh.h * sh.v * 4);
                    std::memcpy(beta.data() + b0 * sh.r * sh.h, tk.beta.data(),
                                (size_t) sh.r * sh.h * 4);
                    std::memcpy(decay.data() + b0 * sh.h, tk.decay.data(), (size_t) sh.h * 4);
                }
            }
            const bool ok = gdp_step_fused(sB.data(), q.data(), k.data(), v.data(), decay.data(),
                                           beta.data(), o.data(), sh, rows, D_used, ckpts.data(),
                                           base, nullptr, 0, nullptr);
            CHECK(ok, "NR2 fused: the draft step declined");
            for (int u = 0; u < a; ++u)
                std::memcpy(oB.data() + (size_t) (t + u) * ob, o.data() + (size_t) u * rows * sh.h * sh.v,
                            (size_t) ob * sizeof(float));
        }
        gdp_rollback(sB.data(), ckpts.data(), base + (int64_t) a * sh.r, rows, sh, nullptr);
        t += a;
        for (int u = a; u < D_used; ++u) {
            std::vector<float> q((size_t) rows * sh.h * sh.d), k((size_t) rows * sh.r * sh.h * sh.d),
                v((size_t) rows * sh.r * sh.h * sh.v), beta((size_t) rows * sh.r * sh.h),
                decay((size_t) rows * sh.h);
            for (int64_t ri = 0; ri < rows; ++ri) {
                const Tok& tk = truth[(size_t) t][(size_t) ri];
                std::memcpy(q.data() + (size_t) ri * sh.h * sh.d, tk.q.data(), (size_t) sh.h * sh.d * 4);
                std::memcpy(k.data() + (size_t) ri * sh.r * sh.h * sh.d, tk.k.data(),
                            (size_t) sh.r * sh.h * sh.d * 4);
                std::memcpy(v.data() + (size_t) ri * sh.r * sh.h * sh.v, tk.v.data(),
                            (size_t) sh.r * sh.h * sh.v * 4);
                std::memcpy(beta.data() + (size_t) ri * sh.r * sh.h, tk.beta.data(),
                            (size_t) sh.r * sh.h * 4);
                std::memcpy(decay.data() + ri * sh.h, tk.decay.data(), (size_t) sh.h * 4);
            }
            gdp_step(sB.data(), q.data(), k.data(), v.data(), decay.data(), beta.data(),
                     oB.data() + (size_t) t * ob, sh, rows, nullptr, 0, nullptr);
            ++t;
        }
        ++di;
    }
    CHECK(same_bits(sB.data(), sA.data(), (size_t) rows * S),
          "NR2 fused: the draft run's final state differs from the no-draft run");
    CHECK(same_bits(oB.data(), oA.data(), oB.size()),
          "NR2 fused: the draft run's per-token outputs differ from the no-draft run");
    std::printf("  NR2 fused: draft / rollback through the in-kernel slots bitwise identical\n");
}

int main() {
    try {
        test_prep_parity();
        test_step_parity();
        test_out_norm_parity();
        test_declines();
        test_nr2_fused();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_gdp_fused_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}