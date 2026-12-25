// The GDP kernel library's CPU-side tests (N0.3): the element ops and the recurrence against f64
// references transcribed from tools/nemochonk/ref.py's gdp(), the rows dimension, and the MTP rollback
// by update count - the NR2 risk's guard: drafts vs no drafts identical at depths 1-3 with forced-wrong
// drafts and partial accepts, and every checkpoint slot equal to the state after exactly that many
// rank-1 updates (llama.cpp #35025's bug class is counting tokens where updates belong).
//
// F3 (PLAN-nemochonk-flash 4F row N0.3) adds test_flash_shape(): the same library at Flash's shape off
// the config - 40 heads, the 28,160 q + k + v conv channels, the decay clamped at the file's
// ssm.decay_min = -20 while Nano's files clamp nothing.
//
// The f32-vs-f64 bars are the plan's "FP32 tolerances for the exact parts"; the rollback identity checks
// are bitwise (a rollback restores a checkpoint and the continued steps replay the same inputs).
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
static bool same_bits(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// ---- f64 references (ref.py's gdp(), column by column)

static double ref_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double ref_softplus(double x) { return x > 20.0 ? x : log1p(exp(std::min(x, 20.0))); }

// out[c] = sum_i inp[i][c] * kW[c*dc + i] over inp = [state rows | x], f64, taps ascending; the state
// slides (drops the oldest row, appends x).
static void ref_conv_row(const std::vector<double>& st, int64_t C, const float* x, const float* kW,
                         int64_t dc, std::vector<double>& out, std::vector<double>& st_new) {
    out.assign(C, 0.0);
    for (int64_t c = 0; c < C; ++c) {
        double acc = 0.0;
        for (int64_t i = 0; i < dc - 1; ++i) acc += st[i * C + c] * (double) kW[c * dc + i];
        acc += (double) x[c] * (double) kW[c * dc + dc - 1];
        out[c] = acc;
    }
    st_new.assign(st.begin() + C, st.end());
    st_new.insert(st_new.end(), x, x + C);
}

// one token of the recurrence, ref.py's order: decay once (f64 exp), r sequential rank-1 updates,
// readout / sqrt(d).  S is (h, v, d): S[(hh * v + j) * d + i].
static void ref_step_token(const std::vector<double>& S, int64_t h, int64_t v, int64_t d, int64_t r,
                           const float* q, const float* k, const float* vv, const float* beta,
                           const float* decay, std::vector<double>& So, std::vector<float>& o) {
    So = S;
    o.assign(h * v, 0.0f);
    for (int64_t hh = 0; hh < h; ++hh) {
        const double dec = exp((double) decay[hh]);
        for (int64_t j = 0; j < v; ++j) {
            double* s = &So[(hh * v + j) * d];
            for (int64_t i = 0; i < d; ++i) s[i] *= dec;
            for (int64_t u = 0; u < r; ++u) {
                const float* kk = k + u * h * d + hh * d;
                double sk = 0.0;
                for (int64_t i = 0; i < d; ++i) sk += s[i] * (double) kk[i];
                const double dlt = ((double) vv[u * h * v + hh * v + j] - sk) * (double) beta[u * h + hh];
                for (int64_t i = 0; i < d; ++i) s[i] += (double) kk[i] * dlt;
            }
            double dot = 0.0;
            for (int64_t i = 0; i < d; ++i) dot += s[i] * (double) q[hh * d + i];
            o[hh * v + j] = (float) (dot / sqrt((double) d));
        }
    }
}

// ---- one row's inputs for a token position: q/k L2-normalised, beta a fraction, decay <= 0
struct TokenIn {
    std::vector<float> q, k, v, beta, decay;
};

static TokenIn make_token(const GdpShapes& sh, std::mt19937& rng, bool wrong) {
    TokenIn t;
    t.q.assign((size_t) sh.h * sh.d, 0);
    t.k.assign((size_t) sh.r * sh.h * sh.d, 0);
    t.v.assign((size_t) sh.r * sh.h * sh.v, 0);
    t.beta.assign((size_t) sh.r * sh.h, 0);
    t.decay.assign((size_t) sh.h, 0);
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
    }
    std::uniform_real_distribution<float> u(-1.5f, -0.05f);
    for (auto& z : t.decay) z = wrong ? -0.05f : u(rng);
    gdp_l2_norm(t.q.data(), sh.h, sh.d, 1e-6, nullptr);
    gdp_l2_norm(t.k.data(), sh.r * sh.h, sh.d, 1e-6, nullptr);
    for (size_t i = 0; i < t.beta.size(); ++i) t.beta[i] = (float) ref_sigmoid((double) braw[i]);
    return t;
}

// flatten per-row tokens into the (rows, ...) buffers gdp_step reads
struct StepBufs {
    std::vector<float> q, k, v, beta, decay, o;
    void resize(const GdpShapes& sh, int64_t rows) {
        q.assign((size_t) rows * sh.h * sh.d, 0);
        k.assign((size_t) rows * sh.r * sh.h * sh.d, 0);
        v.assign((size_t) rows * sh.r * sh.h * sh.v, 0);
        beta.assign((size_t) rows * sh.r * sh.h, 0);
        decay.assign((size_t) rows * sh.h, 0);
        o.assign((size_t) rows * sh.h * sh.v, 0);
    }
    void set(const GdpShapes& sh, int64_t rows, const std::vector<TokenIn>& toks) {
        for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(q.data() + (size_t) r * sh.h * sh.d, toks[r].q.data(), toks[r].q.size() * 4);
            std::memcpy(k.data() + (size_t) r * sh.r * sh.h * sh.d, toks[r].k.data(), toks[r].k.size() * 4);
            std::memcpy(v.data() + (size_t) r * sh.r * sh.h * sh.v, toks[r].v.data(), toks[r].v.size() * 4);
            std::memcpy(beta.data() + (size_t) r * sh.r * sh.h, toks[r].beta.data(),
                        toks[r].beta.size() * 4);
            std::memcpy(decay.data() + (size_t) r * sh.h, toks[r].decay.data(), toks[r].decay.size() * 4);
        }
    }
};

// ---- the tests

static void test_conv() {
    std::mt19937 rng(101);
    const int64_t C = 64, dc = 4, rows = 2, T = 6;
    std::vector<float> cs((size_t) rows * (dc - 1) * C), x((size_t) rows * C),
        kW((size_t) C * dc), out((size_t) rows * C);
    fill(cs, rng, -1, 1);
    fill(kW, rng, -1, 1);
    double w = 0;
    bool slide_ok = true;
    for (int64_t t = 0; t < T; ++t) {
        fill(x, rng, -1, 1);
        std::vector<std::vector<double>> o64s(rows), st_news(rows);
        for (int64_t row = 0; row < rows; ++row) {
            std::vector<double> st((size_t) (dc - 1) * C);
            for (int64_t i = 0; i < dc - 1; ++i)
                for (int64_t c = 0; c < C; ++c)
                    st[i * C + c] = cs[((size_t) row * (dc - 1) + i) * C + c];
            ref_conv_row(st, C, x.data() + row * C, kW.data(), dc, o64s[row], st_news[row]);
        }
        gdp_conv_step(cs.data(), x.data(), kW.data(), out.data(), rows, C, dc, nullptr);
        for (int64_t row = 0; row < rows; ++row) {
            worst(w, rel(out.data() + row * C, o64s[row]));
            for (int64_t i = 0; i < dc - 1; ++i)
                for (int64_t c = 0; c < C; ++c)
                    if (cs[((size_t) row * (dc - 1) + i) * C + c] != (float) st_news[row][i * C + c])
                        slide_ok = false;
        }
    }
    CHECK(slide_ok, "conv: the state slide differs from the reference");
    worst(g_worst, w);
    std::printf("  conv: worst rel %.3g over %lld tokens, slide exact: %s\n", w, (long long) T,
                slide_ok ? "yes" : "NO");
}

static void test_element_ops() {
    std::mt19937 rng(202);
    double ws = 0, wl = 0, wd = 0;

    // silu and sigmoid, in place
    const int64_t n = 4096;
    std::vector<float> x(n), x0, b(n), b0;
    fill(x, rng, -8, 8);
    fill(b, rng, -8, 8);
    x0 = x;
    b0 = b;
    gdp_silu_inplace(x.data(), n, nullptr);
    gdp_beta_gate(b.data(), n, nullptr);
    for (int64_t i = 0; i < n; ++i) {
        const double want = x0[i] / (1.0 + exp(-(double) x0[i]));
        if (std::fabs(want) > 1e-30) worst(ws, std::fabs((double) x[i] - want) / std::fabs(want));
        worst(ws, std::fabs((double) b[i] - ref_sigmoid((double) b0[i])));
    }

    // l2 norm: rows of 128, eps 1e-6 as ref.py's
    const int64_t lr = 5, lc = 128;
    std::vector<float> lx((size_t) lr * lc);
    fill(lx, rng, -1, 1);
    const std::vector<float> lx0 = lx;
    gdp_l2_norm(lx.data(), lr, lc, 1e-6, nullptr);
    for (int64_t r = 0; r < lr; ++r) {
        double ss = 0;
        for (int64_t i = 0; i < lc; ++i) ss += (double) lx0[r * lc + i] * lx0[r * lc + i];
        const double den = std::sqrt(ss + 1e-6);
        for (int64_t i = 0; i < lc; ++i) {
            const double want = (double) lx0[r * lc + i] / den;
            worst(wl, std::fabs((double) lx[r * lc + i] - want) / std::fmax(std::fabs(want), 1e-3));
        }
    }

    // decay prep: softplus(raw + bias) * a, clipped when floored, unclipped when not
    const int64_t dr = 4, dh = 3;
    std::vector<float> raw((size_t) dr * dh), bias(dh), alog(dh), gg((size_t) dr * dh);
    fill(raw, rng, -6, 6);
    fill(bias, rng, -1, 1);
    fill(alog, rng, -2, -0.1);
    gdp_decay_prep(gg.data(), raw.data(), bias.data(), alog.data(), dr, dh, -20.0, true, nullptr);
    for (int64_t r = 0; r < dr; ++r)
        for (int64_t hh = 0; hh < dh; ++hh) {
            double g = ref_softplus((double) raw[r * dh + hh] + (double) bias[hh]) * (double) alog[hh];
            g = std::fmin(std::fmax(g, -20.0), 0.0);
            worst(wd, std::fabs((double) gg[r * dh + hh] - g) / std::fmax(std::fabs(g), 1e-3));
        }
    const std::vector<float> raw0 = raw;
    gdp_decay_prep(gg.data(), raw.data(), bias.data(), alog.data(), dr, dh, 0.0, false, nullptr);
    for (int64_t r = 0; r < dr; ++r)
        for (int64_t hh = 0; hh < dh; ++hh) {
            const double g = ref_softplus((double) raw0[r * dh + hh] + (double) bias[hh]) *
                             (double) alog[hh];
            worst(wd, std::fabs((double) gg[r * dh + hh] - g) / std::fmax(std::fabs(g), 1e-3));
        }

    // gated norm: the CPU backend's double sum is sequential like the reference's, so this is bitwise
    const GdpShapes sh{128, 2, 64, 3, 4};
    const int64_t nr = 2, nv = sh.h * sh.v;
    std::vector<float> core((size_t) nr * nv), gate((size_t) nr * nv), nw(nv), yo((size_t) nr * nv);
    fill(core, rng, -1, 1);
    fill(gate, rng, -1, 1);
    fill(nw, rng, 0.5, 1.5);
    gdp_out_norm(core.data(), gate.data(), nw.data(), yo.data(), nr, sh, 1e-5f, nullptr);
    int64_t norm_bad = 0;
    for (int64_t r = 0; r < nr; ++r)
        for (int64_t hh = 0; hh < sh.h; ++hh) {
            double ss = 0;
            for (int64_t j = 0; j < sh.v; ++j) {
                const double z = (double) (core[(r * sh.h + hh) * sh.v + j] *
                                           gate[(r * sh.h + hh) * sh.v + j]);
                ss += z * z;
            }
            const float mean = (float) (ss / (double) sh.v);
            const float inv = 1.0f / std::sqrt(mean + 1e-5f);
            for (int64_t j = 0; j < sh.v; ++j) {
                const float z = core[(r * sh.h + hh) * sh.v + j] * gate[(r * sh.h + hh) * sh.v + j];
                if (yo[(r * sh.h + hh) * sh.v + j] != (z * inv) * nw[hh * sh.v + j]) ++norm_bad;
            }
        }
    CHECK(norm_bad == 0, "out_norm: %lld elements differ from the f64-sum reference (bitwise check)",
          (long long) norm_bad);

    worst(g_worst, std::fmax(ws, std::fmax(wl, wd)));
    std::printf("  element ops: silu/sigmoid %.3g, l2 %.3g, decay %.3g, out_norm bitwise: %s\n", ws, wl,
                wd, norm_bad == 0 ? "yes" : "NO");
}

static void test_step_parity() {
    std::mt19937 rng(303);
    const GdpShapes sh{128, 2, 64, 3, 4};
    const int64_t T = 40;
    std::vector<TokenIn> toks;
    for (int64_t t = 0; t < T; ++t) toks.push_back(make_token(sh, rng, false));

    std::vector<float> state(gdp_state_elems(sh), 0.0f), o((size_t) sh.h * sh.v, 0.0f);
    fill(state, rng, -0.5f, 0.5f);
    std::vector<double> S((size_t) sh.h * sh.v * sh.d, 0.0), So;
    for (int64_t hh = 0; hh < sh.h; ++hh)
        for (int64_t j = 0; j < sh.v; ++j)
            for (int64_t i = 0; i < sh.d; ++i)
                S[(hh * sh.v + j) * sh.d + i] = state[(i * sh.h + hh) * sh.v + j];

    double wc = 0, ws = 0;
    std::vector<float> oref((size_t) sh.h * sh.v);
    for (int64_t t = 0; t < T; ++t) {
        gdp_step(state.data(), toks[t].q.data(), toks[t].k.data(), toks[t].v.data(),
                 toks[t].decay.data(), toks[t].beta.data(), o.data(), sh, 1, nullptr, 0, nullptr);
        ref_step_token(S, sh.h, sh.v, sh.d, sh.r, toks[t].q.data(), toks[t].k.data(), toks[t].v.data(),
                       toks[t].beta.data(), toks[t].decay.data(), So, oref);
        std::vector<double> o64(oref.begin(), oref.end());
        worst(wc, rel(o.data(), o64));
        S = So;
    }
    std::vector<double> Sflat(S.size());
    for (int64_t hh = 0; hh < sh.h; ++hh)
        for (int64_t j = 0; j < sh.v; ++j)
            for (int64_t i = 0; i < sh.d; ++i)
                Sflat[(i * sh.h + hh) * sh.v + j] = S[(hh * sh.v + j) * sh.d + i];
    ws = rel(state.data(), Sflat);
    worst(g_worst, std::fmax(wc, ws));
    CHECK(wc <= 1e-5 && ws <= 1e-5, "step parity past 1e-5: core %.3g state %.3g", wc, ws);
    std::printf("  step parity (T=%lld): core worst rel %.3g, state worst rel %.3g\n", (long long) T, wc,
                ws);
}

// F3 (PLAN-nemochonk-flash 4F row N0.3): the same library at Flash's shape, read off the config rather
// than from Nano's constants - 40 heads (ssm.group_count), d 128 / v 64 / r 3 / conv 4, so the conv runs
// over the 28,160 q + k + v channels, and the decay is clamped at the file's ssm.decay_min = -20 while
// Nano's files (no key) clamp nothing.  The references are the same f64 transcriptions the tiny tests use,
// so a shape that only works at 24 heads, or a clamp that leaks into Nano's no-floor path, fails here.
static void test_flash_shape() {
    const GdpShapes sh = kGdpFlash;
    CHECK(sh.d == 128 && sh.h == 40 && sh.v == 64 && sh.r == 3 && sh.conv == 4,
          "flash shapes %ld %ld %ld %ld %ld", (long)sh.d, (long)sh.h, (long)sh.v, (long)sh.r, (long)sh.conv);
    // the plan's number: conv channels = q + k + v widths, 40 * (128 + 3 * (128 + 64)) = 28,160
    CHECK(gdp_channels(sh) == 28160, "flash channels %ld", (long)gdp_channels(sh));
    CHECK(sh.h * sh.d == 5120 && sh.r * sh.h * sh.d == 15360 && sh.r * sh.h * sh.v == 7680,
          "flash q / k / v widths %ld %ld %ld", (long)(sh.h * sh.d), (long)(sh.r * sh.h * sh.d),
          (long)(sh.r * sh.h * sh.v));
    CHECK(gdp_state_elems(sh) == 40 * 128 * 64, "flash state elems %ld", (long)gdp_state_elems(sh));
    // Nano's own shape is untouched by the above
    CHECK(gdp_channels(kGdpNano) == 16896 && kGdpNano.h == 24, "nano channels %ld", (long)gdp_channels(kGdpNano));

    std::mt19937 rng(4040);
    // the conv front end at the real width: 28,160 channels over a few rows and tokens
    {
        const int64_t C = gdp_channels(sh), dc = sh.conv, rows = 2, T = 3;
        std::vector<float> cs((size_t) rows * (dc - 1) * C), kW((size_t) C * dc), x((size_t) rows * C),
            out((size_t) rows * C);
        fill(cs, rng, -0.5f, 0.5f);
        fill(kW, rng, -0.5f, 0.5f);
        double w = 0;
        bool slide_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            fill(x, rng, -1, 1);
            std::vector<std::vector<double>> st((size_t) rows), st_new((size_t) rows), o64s((size_t) rows);
            for (int64_t row = 0; row < rows; ++row) {
                st[row].assign(cs.begin() + (size_t) row * (dc - 1) * C,
                               cs.begin() + (size_t) (row + 1) * (dc - 1) * C);
                ref_conv_row(st[row], C, x.data() + (size_t) row * C, kW.data(), dc, o64s[row], st_new[row]);
            }
            gdp_conv_step(cs.data(), x.data(), kW.data(), out.data(), rows, C, dc, nullptr);
            for (int64_t row = 0; row < rows; ++row) {
                worst(w, rel(out.data() + (size_t) row * C, o64s[row]));
                for (int64_t i = 0; i < dc - 1; ++i)
                    for (int64_t c = 0; c < C; ++c)
                        if (cs[((size_t) row * (dc - 1) + i) * C + c] != (float) st_new[row][i * C + c])
                            slide_ok = false;
            }
        }
        CHECK(w <= 1e-5, "flash conv: %.3g off the f64 reference (bar 1e-5)", w);
        CHECK(slide_ok, "flash conv: the state slide differs from the reference");
        worst(g_worst, w);
        std::printf("  flash conv: %lld channels, worst rel %.3g, slide exact: %s\n", (long long) C, w,
                    slide_ok ? "yes" : "NO");
    }

    // the decay clamp: Flash's -20 floor clips, Nano's absent bound clips nothing, at 40 heads
    {
        const int64_t dr = 3;
        std::vector<float> raw((size_t) dr * sh.h), bias(sh.h), alog(sh.h), gg((size_t) dr * sh.h);
        fill(raw, rng, -40, 40);
        fill(bias, rng, -3, 3);
        fill(alog, rng, -3, -0.05);
        gdp_decay_prep(gg.data(), raw.data(), bias.data(), alog.data(), dr, sh.h, -20.0, true, nullptr);
        int64_t clipped = 0, bad = 0;
        for (int64_t r = 0; r < dr; ++r)
            for (int64_t hh = 0; hh < sh.h; ++hh) {
                double g = ref_softplus((double) raw[(size_t) r * sh.h + hh] + (double) bias[hh]) *
                           (double) alog[hh];
                const bool was = g < -20.0;
                g = std::fmin(std::fmax(g, -20.0), 0.0);
                if (was) ++clipped;
                if (std::fabs((double) gg[(size_t) r * sh.h + hh] - g) > 1e-4) ++bad;
            }
        CHECK(clipped > 0, "flash decay: nothing reached the -20 floor - the check would prove nothing");
        CHECK(bad == 0, "flash decay: %lld of %lld values off the clipped reference", (long long) bad,
              (long long) (dr * sh.h));
        // the same inputs with no floor (Nano's files): nothing is clipped, not even at 0
        const std::vector<float> raw0 = raw;
        gdp_decay_prep(gg.data(), raw.data(), bias.data(), alog.data(), dr, sh.h, 0.0, false, nullptr);
        int64_t moved = 0;
        for (int64_t r = 0; r < dr; ++r)
            for (int64_t hh = 0; hh < sh.h; ++hh) {
                const double g = ref_softplus((double) raw0[(size_t) r * sh.h + hh] + (double) bias[hh]) *
                                 (double) alog[hh];
                const double got = (double) gg[(size_t) r * sh.h + hh];
                if (std::fabs(got - g) > 1e-4 * std::fmax(std::fabs(g), 1e-3)) ++moved;
            }
        CHECK(moved == 0, "no floor: %lld values differ from the unclipped reference", (long long) moved);
        std::printf("  flash decay: %lld of %lld values clipped at -20; the no-floor path clips none\n",
                    (long long) clipped, (long long) (dr * sh.h));
    }

    // the recurrence at 40 heads: the step's output and state against the f64 reference, token by token
    {
        const int64_t T = 3, S = gdp_state_elems(sh);
        std::vector<TokenIn> toks;
        for (int64_t t = 0; t < T; ++t) toks.push_back(make_token(sh, rng, false));
        std::vector<float> state((size_t) S, 0.0f), o((size_t) sh.h * sh.v, 0.0f);
        fill(state, rng, -0.5f, 0.5f);
        std::vector<double> Sr((size_t) sh.h * sh.v * sh.d, 0.0), So;
        for (int64_t hh = 0; hh < sh.h; ++hh)
            for (int64_t j = 0; j < sh.v; ++j)
                for (int64_t i = 0; i < sh.d; ++i)
                    Sr[(hh * sh.v + j) * sh.d + i] = state[(i * sh.h + hh) * sh.v + j];
        double wc = 0, ws = 0;
        std::vector<float> oref((size_t) sh.h * sh.v);
        for (int64_t t = 0; t < T; ++t) {
            gdp_step(state.data(), toks[t].q.data(), toks[t].k.data(), toks[t].v.data(), toks[t].decay.data(),
                     toks[t].beta.data(), o.data(), sh, 1, nullptr, 0, nullptr);
            ref_step_token(Sr, sh.h, sh.v, sh.d, sh.r, toks[t].q.data(), toks[t].k.data(), toks[t].v.data(),
                           toks[t].beta.data(), toks[t].decay.data(), So, oref);
            std::vector<double> o64(oref.begin(), oref.end());
            worst(wc, rel(o.data(), o64));
            Sr = So;
        }
        std::vector<double> want((size_t) S);
        for (int64_t hh = 0; hh < sh.h; ++hh)
            for (int64_t j = 0; j < sh.v; ++j)
                for (int64_t i = 0; i < sh.d; ++i)
                    want[(i * sh.h + hh) * sh.v + j] = Sr[(hh * sh.v + j) * sh.d + i];
        ws = rel(state.data(), want);
        worst(g_worst, std::fmax(wc, ws));
        CHECK(wc <= 1e-5 && ws <= 1e-5, "flash step: core %.3g state %.3g past 1e-5", wc, ws);
        std::printf("  flash step: %lld heads, T=%lld, core worst rel %.3g, state worst rel %.3g\n",
                    (long long) sh.h, (long long) T, wc, ws);
    }
}

static void test_rows() {
    std::mt19937 rng(404);
    const GdpShapes sh{16, 3, 8, 3, 4};
    const int64_t rows = 3, T = 5, S = gdp_state_elems(sh);
    std::vector<std::vector<TokenIn>> toks((size_t) T, std::vector<TokenIn>((size_t) rows));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) toks[t][r] = make_token(sh, rng, false);

    std::vector<float> states((size_t) rows * S, 0.0f);
    fill(states, rng, -0.5f, 0.5f);
    StepBufs bufs;
    bufs.resize(sh, rows);
    std::vector<float> o_1((size_t) sh.h * sh.v);
    bool ok = true;
    // grouped run vs per-row run, both from the same start
    std::vector<float> s_g = states, s_1 = states;
    for (int64_t t = 0; t < T; ++t) {
        bufs.set(sh, rows, toks[t]);
        gdp_step(s_g.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                 bufs.beta.data(), bufs.o.data(), sh, rows, nullptr, 0, nullptr);
        const std::vector<float> o_g = bufs.o;
        for (int64_t r = 0; r < rows; ++r) {
            gdp_step(s_1.data() + r * S, bufs.q.data() + (size_t) r * sh.h * sh.d,
                     bufs.k.data() + (size_t) r * sh.r * sh.h * sh.d,
                     bufs.v.data() + (size_t) r * sh.r * sh.h * sh.v,
                     bufs.decay.data() + r * sh.h, bufs.beta.data() + (size_t) r * sh.r * sh.h,
                     o_1.data(), sh, 1, nullptr, 0, nullptr);
            if (!same_bits(s_1.data() + r * S, s_g.data() + r * S, (size_t) S) ||
                !same_bits(o_1.data(), o_g.data() + (size_t) r * sh.h * sh.v, (size_t) sh.h * sh.v))
                ok = false;
        }
    }
    CHECK(ok, "rows: a grouped step differs from per-row steps (bitwise)");
    std::printf("  rows: %lld rows, grouped == per-row over %lld tokens, bitwise: %s\n", (long long) rows,
                (long long) T, ok ? "yes" : "NO");
}

static void test_rollback_nr2() {
    std::mt19937 rng(505);
    const GdpShapes sh{16, 3, 8, 3, 4};
    const int64_t S = gdp_state_elems(sh), rows = 2, T = 12;
    std::vector<std::vector<TokenIn>> truth((size_t) T, std::vector<TokenIn>((size_t) rows));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) truth[t][r] = make_token(sh, rng, false);

    StepBufs bufs;
    bufs.resize(sh, rows);
    const int64_t ob = (size_t) rows * sh.h * sh.v;

    // run A: no drafts, every token stepped once
    std::vector<float> s0((size_t) rows * S, 0.0f), sA, sB, oA((size_t) T * ob, 0.0f),
        oB((size_t) T * ob, 0.0f);
    fill(s0, rng, -0.5f, 0.5f);
    sA = s0;
    sB = s0;
    for (int64_t t = 0; t < T; ++t) {
        bufs.set(sh, rows, truth[t]);
        gdp_step(sA.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                 bufs.beta.data(), bufs.o.data(), sh, rows, nullptr, 0, nullptr);
        std::memcpy(oA.data() + (size_t) t * ob, bufs.o.data(), ob * sizeof(float));
    }

    // run B: MTP-style drafts at depths 1-3 over the same stream, forced-wrong drafts, partial accepts;
    // every position ends stepped with its truth input (accepted drafts or the continuation after the
    // rollback), so the final state and every token's output must equal run A's bitwise
    const int64_t max_slots = (T + 4) * sh.r + 1;
    std::vector<float> ckpts((size_t) max_slots * rows * S, 0.0f);
    const int depths[] = {1, 2, 3};
    const int accepts[] = {0, 1, 2, 3, 1, 0, 2, 3};
    int64_t slot = 0, t = 0;
    int di = 0;
    while (t < T) {
        const int D = depths[di % 3];
        const int D_used = std::min<int>(D, (int) (T - t));
        const int a = std::min(accepts[di % 8], D_used);
        gdp_ckpt_save(ckpts.data() + (size_t) slot * rows * S, sB.data(), rows, sh, nullptr);
        const int64_t base = slot;
        slot += D_used * sh.r;
        for (int u = 0; u < D_used; ++u) {
            std::vector<TokenIn> draft((size_t) rows);
            for (int64_t r = 0; r < rows; ++r)
                draft[r] = (u < a) ? truth[t + u][r] : make_token(sh, rng, true);
            bufs.set(sh, rows, draft);
            gdp_step(sB.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                     bufs.beta.data(), bufs.o.data(), sh, rows, ckpts.data(), base + (int64_t) u * sh.r,
                     nullptr);
            std::memcpy(oB.data() + (size_t) (t + u) * ob, bufs.o.data(), ob * sizeof(float));
        }
        gdp_rollback(sB.data(), ckpts.data(), base + (int64_t) a * sh.r, rows, sh, nullptr);
        t += a;
        for (int u = a; u < D_used; ++u) {
            bufs.set(sh, rows, truth[t]);
            gdp_step(sB.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                     bufs.beta.data(), bufs.o.data(), sh, rows, nullptr, 0, nullptr);
            std::memcpy(oB.data() + (size_t) t * ob, bufs.o.data(), ob * sizeof(float));
            ++t;
        }
        ++di;
    }
    CHECK(same_bits(sB.data(), sA.data(), (size_t) rows * S),
          "NR2: the draft run's final state differs from the no-draft run");
    CHECK(same_bits(oB.data(), oA.data(), oB.size()),
          "NR2: the draft run's per-token outputs differ from the no-draft run");

    // a checkpointed run == the plain run, bitwise (the checkpoint copies perturb nothing)
    {
        std::vector<float> sC = s0;
        std::vector<float> ck((size_t) (T + 1) * sh.r * rows * S, 0.0f);
        gdp_ckpt_save(ck.data(), sC.data(), rows, sh, nullptr);
        for (int64_t i = 0; i < T; ++i) {
            bufs.set(sh, rows, truth[i]);
            gdp_step(sC.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                     bufs.beta.data(), bufs.o.data(), sh, rows, ck.data(), i * sh.r, nullptr);
        }
        CHECK(same_bits(sC.data(), sA.data(), (size_t) rows * S),
              "ckpt: a checkpointed run's state differs from the plain run");
    }

    // slot u == the state after exactly u rank-1 updates past the base, every u in 0..n*r, against a
    // fresh f64 transcription (an off-by-one update, or tokens counted for updates, lands past the bar)
    const int64_t n = 6;
    std::vector<TokenIn> seq;
    for (int64_t i = 0; i < n; ++i) seq.push_back(make_token(sh, rng, false));
    std::vector<float> sbase(S, 0.0f);
    fill(sbase, rng, -0.5f, 0.5f);
    std::vector<float> ck2((size_t) (n * sh.r + 1) * S, 0.0f);
    gdp_ckpt_save(ck2.data(), sbase.data(), 1, sh, nullptr);
    std::vector<float> o((size_t) sh.h * sh.v);
    for (int64_t i = 0; i < n; ++i)
        gdp_step(sbase.data(), seq[i].q.data(), seq[i].k.data(), seq[i].v.data(), seq[i].decay.data(),
                 seq[i].beta.data(), o.data(), sh, 1, ck2.data(), i * sh.r, nullptr);
    // the base, recaptured from slot 0 (sbase has moved on)
    std::vector<double> Sr((size_t) sh.h * sh.v * sh.d);
    {
        std::vector<float> base(S);
        std::memcpy(base.data(), ck2.data(), S * sizeof(float));
        for (int64_t hh = 0; hh < sh.h; ++hh)
            for (int64_t j = 0; j < sh.v; ++j)
                for (int64_t i = 0; i < sh.d; ++i)
                    Sr[(hh * sh.v + j) * sh.d + i] = base[(i * sh.h + hh) * sh.v + j];
    }
    double wu = 0;
    std::vector<float> rc(S);
    std::vector<double> Sr2;
    for (int64_t u = 0; u <= n * sh.r; ++u) {
        gdp_rollback(rc.data(), ck2.data(), u, 1, sh, nullptr);
        CHECK(same_bits(rc.data(), ck2.data() + (size_t) u * S, (size_t) S),
              "rollback: slot %lld is not the buffer's own slot", (long long) u);
        Sr2 = Sr;
        const int64_t full = u / sh.r, rem = u % sh.r;
        for (int64_t i = 0; i < full; ++i)
            ref_step_token(Sr2, sh.h, sh.v, sh.d, sh.r, seq[i].q.data(), seq[i].k.data(), seq[i].v.data(),
                           seq[i].beta.data(), seq[i].decay.data(), Sr2, o);
        if (rem > 0) {   // decay + the first rem updates of token `full`, by hand in f64
            for (int64_t hh = 0; hh < sh.h; ++hh) {
                const double dec = exp((double) seq[full].decay[hh]);
                for (int64_t j = 0; j < sh.v; ++j) {
                    double* s = &Sr2[(hh * sh.v + j) * sh.d];
                    for (int64_t i = 0; i < sh.d; ++i) s[i] *= dec;
                    for (int64_t uu = 0; uu < rem; ++uu) {
                        const float* kk = seq[full].k.data() + (size_t) uu * sh.h * sh.d + hh * sh.d;
                        double sk = 0;
                        for (int64_t i = 0; i < sh.d; ++i) sk += s[i] * (double) kk[i];
                        const double dlt = ((double) seq[full].v[(size_t) uu * sh.h * sh.v + hh * sh.v + j] -
                                            sk) *
                                           (double) seq[full].beta[(size_t) uu * sh.h + hh];
                        for (int64_t i = 0; i < sh.d; ++i) s[i] += (double) kk[i] * dlt;
                    }
                }
            }
        }
        std::vector<double> want((size_t) S);
        for (int64_t hh = 0; hh < sh.h; ++hh)
            for (int64_t j = 0; j < sh.v; ++j)
                for (int64_t i = 0; i < sh.d; ++i)
                    want[(i * sh.h + hh) * sh.v + j] = Sr2[(hh * sh.v + j) * sh.d + i];
        worst(wu, rel(rc.data(), want));
    }
    worst(g_worst, wu);
    CHECK(wu <= 1e-5, "rollback: slot u past 1e-5 from the f64 update-count reference: %.3g", wu);
    std::printf("  rollback: NR2 draft/no-draft bitwise identical; slots 0..%lld == the u-update states "
                "(worst rel %.3g)\n",
                (long long) (n * sh.r), wu);

    // edges: empty / negative inputs are no-ops, not crashes
    std::vector<float> edge(S, 7.0f);
    gdp_step(edge.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sh, 0, nullptr, 0,
             nullptr);
    gdp_rollback(edge.data(), ck2.data(), -1, 1, sh, nullptr);
    gdp_ckpt_save(nullptr, edge.data(), 0, sh, nullptr);
    CHECK(edge[0] == 7.0f, "edges: a no-op call changed the state");
}

int main() {
    try {
        test_conv();
        test_element_ops();
        test_step_parity();
        test_flash_shape();
        test_rows();
        test_rollback_nr2();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_gdp_test: %d checks, %d failed, worst f32-vs-f64 rel %.3g\n", g_checks, g_fail,
                g_worst);
    return g_fail ? 1 : 0;
}