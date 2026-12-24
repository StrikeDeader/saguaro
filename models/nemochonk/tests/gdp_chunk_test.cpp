// The chunked WY prefill's CPU-side tests (N0.4): the chunk form against the step kernel it must parity
// with (the plan's "parity vs the step kernel"), against an f64 transcription of ref.py's gdp() (the
// recurrence's own definition), the DeltaProduct identity (the explicit-T solve == the serial solve),
// the rows dimension, the chunk boundaries (the tail chunk, sub-chunk T, single token) and the no-op
// contract.  The bars are the plan's "FP32 tolerances for the exact parts": the two forms regroup the
// same f32 arithmetic, so chunk-vs-step and chunk-vs-f64 land at f32 rounding level, not bitwise.
#include "nemochonk/kernels/gdp_chunk.hpp"

// the body's per-chunk functions (cumsum / build_ap / col_scan) are the library's math - the delta-
// product test below pins them directly, so the test includes them the way every backend does: after
// gdp.hpp and gdp_body.inc (the .inc's own contract), where NC_DEVICE is a plain inline under g++.
#include "nemochonk/kernels/gdp_body.inc"
#include "nemochonk/kernels/gdp_chunk_body.inc"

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

// ---- f64 reference: ref.py's gdp() one token at a time (gdp_test.cpp's transcription, the recurrence's
// definition both forms are measured against).  S is (h, v, d): S[(hh * v + j) * d + i].
static double ref_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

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

// ---- one row's inputs for a token position, laid out for the (T, rows, ...) buffers: q/k L2-normalised,
// beta a fraction, decay <= 0 (the pre-exp value gdp_decay_prep would hand the kernels)
struct TokenIn {
    std::vector<float> q, k, v, beta, decay;
};

static TokenIn make_token(const GdpShapes& sh, std::mt19937& rng) {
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
    std::uniform_real_distribution<float> u(-1.5f, -0.05f);
    for (auto& z : t.decay) z = u(rng);
    gdp_l2_norm(t.q.data(), sh.h, sh.d, 1e-6, nullptr);
    gdp_l2_norm(t.k.data(), sh.r * sh.h, sh.d, 1e-6, nullptr);
    for (size_t i = 0; i < t.beta.size(); ++i) t.beta[i] = (float) ref_sigmoid((double) braw[i]);
    return t;
}

// the (T, rows, ...) input buffers, filled from per-token per-row TokenIns
struct PrefillBufs {
    std::vector<float> q, k, v, decay, beta, o;
    void resize(const GdpShapes& sh, int64_t rows, int64_t T) {
        q.assign((size_t) T * rows * sh.h * sh.d, 0);
        k.assign((size_t) T * rows * sh.r * sh.h * sh.d, 0);
        v.assign((size_t) T * rows * sh.r * sh.h * sh.v, 0);
        decay.assign((size_t) T * rows * sh.h, 0);
        beta.assign((size_t) T * rows * sh.r * sh.h, 0);
        o.assign((size_t) T * rows * sh.h * sh.v, 0);
    }
    void set(const GdpShapes& sh, int64_t rows, int64_t t, const std::vector<TokenIn>& toks) {
        for (int64_t r = 0; r < rows; ++r) {
            const TokenIn& ti = toks[r];
            std::memcpy(q.data() + ((size_t) t * rows + r) * sh.h * sh.d, ti.q.data(), ti.q.size() * 4);
            std::memcpy(k.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.d, ti.k.data(),
                        ti.k.size() * 4);
            std::memcpy(v.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.v, ti.v.data(),
                        ti.v.size() * 4);
            std::memcpy(decay.data() + ((size_t) t * rows + r) * sh.h, ti.decay.data(),
                        ti.decay.size() * 4);
            std::memcpy(beta.data() + ((size_t) t * rows + r) * sh.r * sh.h, ti.beta.data(),
                        ti.beta.size() * 4);
        }
    }
};

// chunked prefill vs the step kernel over the same tokens: per-token o and the final state
static void run_parity(const GdpShapes& sh, int64_t rows, int64_t T, int64_t seed, double& wc, double& ws,
                       double& wo64, double& ws64, GdpChunkTier tier = GdpChunkTier::Fma) {
    std::mt19937 rng((unsigned) seed);
    std::vector<std::vector<TokenIn>> toks((size_t) T, std::vector<TokenIn>((size_t) rows));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) toks[t][r] = make_token(sh, rng);

    const int64_t S = gdp_state_elems(sh);
    std::vector<float> states((size_t) rows * S, 0.0f);
    fill(states, rng, -0.5f, 0.5f);
    PrefillBufs bufs;
    bufs.resize(sh, rows, T);

    // the step kernel's run: token by token, grouped rows (the parity oracle the plan names)
    std::vector<float> s_step = states, o_step((size_t) rows * sh.h * sh.v, 0.0f);
    std::vector<float> o_step_all((size_t) T * rows * sh.h * sh.v, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        bufs.set(sh, rows, t, toks[t]);
        gdp_step(s_step.data(), bufs.q.data() + (size_t) t * rows * sh.h * sh.d,
                 bufs.k.data() + (size_t) t * rows * sh.r * sh.h * sh.d,
                 bufs.v.data() + (size_t) t * rows * sh.r * sh.h * sh.v,
                 bufs.decay.data() + (size_t) t * rows * sh.h, bufs.beta.data() + (size_t) t * rows * sh.r * sh.h,
                 o_step.data(), sh, rows, nullptr, 0, nullptr);
        std::memcpy(o_step_all.data() + (size_t) t * rows * sh.h * sh.v, o_step.data(),
                    (size_t) rows * sh.h * sh.v * sizeof(float));
    }

    // the f64 recurrence's run: per row, the state (h, v, d) and every token's core
    std::vector<std::vector<double>> S64((size_t) rows);
    std::vector<double> o64_all((size_t) T * rows * sh.h * sh.v, 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        S64[r].assign((size_t) sh.h * sh.v * sh.d, 0.0);
        for (int64_t hh = 0; hh < sh.h; ++hh)
            for (int64_t j = 0; j < sh.v; ++j)
                for (int64_t i = 0; i < sh.d; ++i)
                    S64[r][(hh * sh.v + j) * sh.d + i] =
                        states[(size_t) r * S + (i * sh.h + hh) * sh.v + j];
        std::vector<double> So;
        std::vector<float> o1((size_t) sh.h * sh.v);
        for (int64_t t = 0; t < T; ++t) {
            ref_step_token(S64[r], sh.h, sh.v, sh.d, sh.r,
                           bufs.q.data() + ((size_t) t * rows + r) * sh.h * sh.d,
                           bufs.k.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.d,
                           bufs.v.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.v,
                           bufs.beta.data() + ((size_t) t * rows + r) * sh.r * sh.h,
                           bufs.decay.data() + ((size_t) t * rows + r) * sh.h, So, o1);
            S64[r] = So;
            for (int64_t e = 0; e < sh.h * sh.v; ++e)
                o64_all[(size_t) t * rows * sh.h * sh.v + (size_t) r * sh.h * sh.v + e] = o1[e];
        }
    }

    // the chunked prefill under test
    std::vector<float> s_ch = states;
    const bool ran = gdp_chunk_prefill(s_ch.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(),
                                       bufs.decay.data(), bufs.beta.data(), bufs.o.data(), sh, rows, T, tier, nullptr);
    CHECK(ran, "the chunked prefill declined a supported call");

    // vs the step kernel
    wc = 0, ws = 0;
    {
        std::vector<double> want(o_step_all.size());
        for (size_t i = 0; i < o_step_all.size(); ++i) want[i] = o_step_all[i];
        wc = rel(bufs.o.data(), want);
        std::vector<double> wstate((size_t) rows * S);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < sh.d; ++i)
                for (int64_t hh = 0; hh < sh.h; ++hh)
                    for (int64_t j = 0; j < sh.v; ++j)
                        wstate[(size_t) r * S + (i * sh.h + hh) * sh.v + j] =
                            s_step[(size_t) r * S + (i * sh.h + hh) * sh.v + j];
        ws = rel(s_ch.data(), wstate);
    }
    // vs the f64 recurrence
    wo64 = rel(bufs.o.data(), o64_all);
    {
        std::vector<double> wstate((size_t) rows * S);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t hh = 0; hh < sh.h; ++hh)
                for (int64_t j = 0; j < sh.v; ++j)
                    for (int64_t i = 0; i < sh.d; ++i)
                        wstate[(size_t) r * S + (i * sh.h + hh) * sh.v + j] =
                            S64[r][(hh * sh.v + j) * sh.d + i];
        }
        ws64 = rel(s_ch.data(), wstate);
    }
}

static void test_parity() {
    const GdpShapes tiny{128, 2, 64, 3, 4};
    const GdpShapes small_shapes{16, 3, 8, 3, 4};
    struct Case {
        const char* what;
        GdpShapes sh;
        int64_t rows, T;
        unsigned seed;
    };
    // the chunk boundaries: full chunks, a tail, sub-chunk T, one token, and the tiny geometry's 40
    const Case cases[] = {
        {"tiny T=40 rows=1 (16+16+8)", tiny, 1, 40, 11},
        {"tiny T=32 rows=1 (2 full chunks)", tiny, 1, 32, 12},
        {"tiny T=17 rows=1 (16+1)", tiny, 1, 17, 13},
        {"tiny T=1 rows=1", tiny, 1, 1, 14},
        {"tiny T=15 rows=1 (sub-chunk)", tiny, 1, 15, 15},
        {"tiny T=33 rows=3 (grouped)", tiny, 3, 33, 16},
        {"small T=40 rows=2", small_shapes, 2, 40, 17},
        {"small T=64 rows=1 (4 full chunks)", small_shapes, 1, 64, 18},
    };
    for (const Case& cs : cases) {
        double wc = 0, ws = 0, wo = 0, wso = 0;
        run_parity(cs.sh, cs.rows, cs.T, cs.seed, wc, ws, wo, wso);
        CHECK(wc <= 1e-5 && ws <= 1e-5, "%s: chunk vs step past 1e-5: o %.3g state %.3g", cs.what, wc, ws);
        CHECK(wo <= 1e-5 && wso <= 1e-5, "%s: chunk vs f64 past 1e-5: o %.3g state %.3g", cs.what, wo, wso);
        worst(g_worst, std::fmax(wc, ws));
        std::printf("  %s: vs step o %.3g state %.3g; vs f64 o %.3g state %.3g\n", cs.what, wc, ws, wo,
                    wso);
    }
}

// the rows dimension: grouped prefill == per-row prefills, bitwise (the per-(row, head) scan is the same
// code per row - gdp_test's rows check, for the chunk form)
static void test_rows() {
    std::mt19937 rng(404);
    const GdpShapes sh{16, 3, 8, 3, 4};
    const int64_t rows = 3, T = 37, S = gdp_state_elems(sh);
    std::vector<std::vector<TokenIn>> toks((size_t) T, std::vector<TokenIn>((size_t) rows));
    for (int64_t t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) toks[t][r] = make_token(sh, rng);
    std::vector<float> states((size_t) rows * S, 0.0f);
    fill(states, rng, -0.5f, 0.5f);
    PrefillBufs bufs;
    bufs.resize(sh, rows, T);
    for (int64_t t = 0; t < T; ++t) bufs.set(sh, rows, t, toks[t]);

    std::vector<float> s_g = states, o_g((size_t) T * rows * sh.h * sh.v, 0.0f);
    gdp_chunk_prefill(s_g.data(), bufs.q.data(), bufs.k.data(), bufs.v.data(), bufs.decay.data(),
                      bufs.beta.data(), o_g.data(), sh, rows, T, GdpChunkTier::Fma, nullptr);

    bool ok = true;
    for (int64_t r = 0; r < rows; ++r) {
        // one row's slice of the (T, rows, ...) buffers, repacked to (T, 1, ...)
        PrefillBufs b1;
        b1.resize(sh, 1, T);
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(b1.q.data() + (size_t) t * sh.h * sh.d,
                        bufs.q.data() + ((size_t) t * rows + r) * sh.h * sh.d, (size_t) sh.h * sh.d * 4);
            std::memcpy(b1.k.data() + (size_t) t * sh.r * sh.h * sh.d,
                        bufs.k.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.d,
                        (size_t) sh.r * sh.h * sh.d * 4);
            std::memcpy(b1.v.data() + (size_t) t * sh.r * sh.h * sh.v,
                        bufs.v.data() + ((size_t) t * rows + r) * sh.r * sh.h * sh.v,
                        (size_t) sh.r * sh.h * sh.v * 4);
            std::memcpy(b1.decay.data() + (size_t) t * sh.h, bufs.decay.data() + ((size_t) t * rows + r) * sh.h,
                        (size_t) sh.h * 4);
            std::memcpy(b1.beta.data() + (size_t) t * sh.r * sh.h,
                        bufs.beta.data() + ((size_t) t * rows + r) * sh.r * sh.h, (size_t) sh.r * sh.h * 4);
        }
        std::vector<float> s_1(states.data() + (size_t) r * S, states.data() + (size_t) (r + 1) * S),
            o_1((size_t) T * sh.h * sh.v, 0.0f);
        gdp_chunk_prefill(s_1.data(), b1.q.data(), b1.k.data(), b1.v.data(), b1.decay.data(), b1.beta.data(),
                          o_1.data(), sh, 1, T, GdpChunkTier::Fma, nullptr);
        if (!std::equal(s_1.begin(), s_1.end(), s_g.begin() + (size_t) r * S)) ok = false;
        // o_g is (T, rows, h, v): row r's tokens are strided by rows * h * v
        for (int64_t t = 0; t < T && ok; ++t)
            for (int64_t e = 0; e < sh.h * sh.v; ++e)
                if (o_1[(size_t) t * sh.h * sh.v + e] !=
                    o_g[((size_t) t * rows + r) * sh.h * sh.v + e])
                    ok = false;
    }
    CHECK(ok, "rows: a grouped chunk prefill differs from per-row prefills (bitwise)");
    std::printf("  rows: %lld rows grouped == per-row over %lld tokens, bitwise: %s\n", (long long) rows,
                (long long) T, ok ? "yes" : "NO");
}

// the DeltaProduct identity: the explicit-T solve (T = (I + A)^-1, dlt = T rhs) == the serial solve
// col_scan runs, on the same chunk's A - the identity the sm_75 tier's matmuls rely on.  f64 solves of
// the f32-built A isolate the identity from f32 noise; a wrong form lands O(1) apart.
static void test_delta_product() {
    std::mt19937 rng(505);
    const GdpShapes sh{128, 2, 64, 3, 4};
    const int64_t d = sh.d, r = sh.r, n = 16;   // one full chunk
    const int64_t M = r * n, at = r * kGdpChunkCH;
    std::vector<float> q((size_t) n * sh.h * d), k((size_t) n * sh.r * sh.h * d),
        vv((size_t) n * sh.r * sh.h * sh.v), beta((size_t) n * sh.r * sh.h), gg((size_t) n * sh.h);
    for (int64_t t = 0; t < n; ++t) {
        TokenIn ti = make_token(sh, rng);
        std::memcpy(q.data() + (size_t) t * sh.h * d, ti.q.data(), (size_t) sh.h * d * 4);
        std::memcpy(k.data() + (size_t) t * sh.r * sh.h * d, ti.k.data(), (size_t) ti.k.size() * 4);
        std::memcpy(vv.data() + (size_t) t * sh.r * sh.h * sh.v, ti.v.data(), (size_t) ti.v.size() * 4);
        std::memcpy(beta.data() + (size_t) t * sh.r * sh.h, ti.beta.data(), (size_t) ti.beta.size() * 4);
        std::memcpy(gg.data() + (size_t) t * sh.h, ti.decay.data(), (size_t) sh.h * 4);
    }
    const int64_t hh = 1;   // one head
    const float* kbase = k.data() + hh * d;
    const float* vbase = vv.data() + hh * sh.v;
    const float* qbase = q.data() + hh * d;
    const float* betabase = beta.data() + hh;
    const float* ggbase = gg.data() + hh;
    const int64_t ktok = sh.r * sh.h * d, kup = sh.h * d;   // rows == 1 layouts
    const int64_t vt = sh.r * sh.h * sh.v, vu = sh.h * sh.v;
    const int64_t qt = sh.h * d, bt = sh.r * sh.h, bpu = sh.h, ggstride = sh.h;

    std::vector<float> c(n), A((size_t) at * at), P((size_t) kGdpChunkCH * at, 0.0f);
    gdp_chunk_cumsum(ggbase, ggstride, c.data(), n);
    gdp_chunk_build_ap(A.data(), P.data(), c.data(), kbase, ktok, kup, qbase, qt, betabase, bt, bpu, at,
                       d, r, n);

    // col_scan's serial solve, one column, through the library itself (the state in, the state out)
    std::vector<float> state0((size_t) d * sh.h * sh.v, 0.0f);
    fill(state0, rng, -0.5f, 0.5f);
    std::vector<float> col(d), dlt((size_t) at, 0.0f), o((size_t) n, 0.0f);
    for (int64_t i = 0; i < d; ++i) col[i] = state0[(size_t) (i * sh.h + hh) * sh.v + 0];
    const float qdiv = (float) std::sqrt((double) d);
    gdp_chunk_col_scan(A.data(), P.data(), c.data(), col.data(), dlt.data(), kbase, ktok, kup, vbase, vt,
                       vu, qbase, qt, betabase, bt, bpu, o.data(), 1, at, d, r, n, qdiv);
    // ostride 1: the (T, 1 head, 1 column) readout - col_scan writes o[t] per token
    const std::vector<float> col_serial = col;   // col_scan left S_end in col

    // the explicit-T path on the same A, in f64: rhs_m = beta_m (v_m - exp(c_t) u_m), dlt = T rhs,
    // S_end' = exp(sigma) S0 + sum_m exp(sigma - c_t(m)) k_m dlt_m
    std::vector<double> Ad((size_t) at * at, 0.0);
    for (int64_t i = 0; i < (int64_t) A.size(); ++i) Ad[i] = A[i];
    // T = (I + A)^-1 by the body's forward substitution, then the matvec - both f64 here via doubles
    std::vector<double> Td((size_t) at * at, 0.0);
    for (int64_t i = 0; i < M; ++i)
        for (int64_t t = i; t < M; ++t) {
            double s = 0.0;
            for (int64_t kk = i; kk < t; ++kk) s += Ad[(size_t) t * at + kk] * Td[(size_t) kk * at + i];
            Td[(size_t) t * at + i] = (t == i ? 1.0 : 0.0) - s;
        }
    std::vector<double> rhs(M, 0.0), dltd(M, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u_ = m % r;
        double um = 0.0;
        for (int64_t i = 0; i < d; ++i)
            um += (double) kbase[(size_t) t * ktok + u_ * kup + i] * (double) state0[(size_t) (i * sh.h + hh) * sh.v + 0];
        const double ex = exp((double) c[t]);
        rhs[m] = (double) betabase[(size_t) t * bt + u_ * bpu] *
                 ((double) vbase[(size_t) t * vt + u_ * vu + 0] - ex * um);
    }
    for (int64_t m = 0; m < M; ++m) {
        double s = 0.0;
        for (int64_t mp = 0; mp <= m; ++mp) s += Td[(size_t) m * at + mp] * rhs[mp];
        dltd[m] = s;
    }
    // the serial solve's deltas, recomputed in f64 from the same f32 A (the identity's other side)
    std::vector<double> dlts(M, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        double s = rhs[m];
        for (int64_t mp = 0; mp < m; ++mp) s -= Ad[(size_t) m * at + mp] * dlts[mp];
        dlts[m] = s;
    }
    double wdt = 0;
    for (int64_t m = 0; m < M; ++m)
        wdt = std::fmax(wdt, std::fabs(dltd[m] - dlts[m]) / std::fmax(std::fabs(dlts[m]), 1e-6));
    CHECK(wdt <= 1e-9, "delta product: the explicit-T solve differs from the serial solve: %.3g", wdt);

    // and the state col_scan produced == the state the T-form deltas rebuild (f64 rebuild, f32 compare)
    std::vector<double> Send((size_t) d, 0.0);
    const double sg = exp((double) c[n - 1]);
    for (int64_t i = 0; i < d; ++i) Send[i] = sg * (double) state0[(size_t) (i * sh.h + hh) * sh.v + 0];
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u_ = m % r;
        const double ds = exp((double) c[n - 1] - (double) c[t]) * dltd[m];
        for (int64_t i = 0; i < d; ++i)
            Send[i] += (double) kbase[(size_t) t * ktok + u_ * kup + i] * ds;
    }
    // and the state col_scan produced == the state the T-form deltas rebuild: the goldens' rel rule
    // (one scale, not per-element - the f32 state's own accumulation noise is what this measures)
    double wst = rel(col_serial.data(), Send);
    CHECK(wst <= 1e-4, "delta product: col_scan's state differs from the T-form rebuild: %.3g", wst);
    worst(g_worst, std::fmax(wdt, wst));
    std::printf("  delta product: explicit-T == serial solve (f64 %.3g); col_scan's state == the T-form "
                "rebuild (%.3g)\n",
                wdt, wst);
}

// every tier the build has, on the family's pinned shape (the TC tiers' only one): the same inputs as
// test_parity's, several chunks and the boundaries, against the step kernel and the f64 recurrence.
// The state carried across chunks is what a wrong TC tier gets wrong (the Sm75 decay index, nc-gdp-tc-
// dense-fix), so most cases run 3+ chunks.  The CPU build has the Fma tier only; the TC tiers stage
// through FP16, so their bars are FP16-level: Sm75's hi/lo split near f32, Wmma's plain f16 operands
// ~1e-3 (QFN's wmma variant).
static void test_tiers() {
    const GdpShapes tiny{128, 2, 64, 3, 4};
    struct Case {
        const char* what;
        int64_t rows, T;
        unsigned seed;
    };
    const Case cases[] = {
        {"T=40 rows=1 (16+16+8)", 1, 40, 31},  {"T=64 rows=1 (4 full chunks)", 1, 64, 32},
        {"T=17 rows=1 (16+1)", 1, 17, 33},     {"T=1 rows=1", 1, 1, 34},
        {"T=15 rows=1 (sub-chunk)", 1, 15, 35}, {"T=100 rows=3 (grouped, 7 chunks)", 3, 100, 36},
    };
    struct Tier {
        GdpChunkTier t;
        const char* name;
        double bar;
    };
    const Tier tiers[] = {
        {GdpChunkTier::Fma, "Fma", 1e-5},
        {GdpChunkTier::Wmma, "Wmma", 5e-3},
        {GdpChunkTier::Sm75, "Sm75", 1e-4},
        {GdpChunkTier::HipWmma, "HipWmma", 5e-3},
    };
    for (const Tier& tr : tiers) {
        if (gdp_chunk_tile_max(tr.t) == 0) continue;   // the build lacks it
        double tw = 0;
        for (const Case& cs : cases) {
            double wc = 0, ws = 0, wo = 0, wso = 0;
            run_parity(tiny, cs.rows, cs.T, cs.seed, wc, ws, wo, wso, tr.t);
            CHECK(wc <= tr.bar && ws <= tr.bar && wo <= tr.bar && wso <= tr.bar,
                  "tier %s %s: past %.0e: vs step o %.3g state %.3g; vs f64 o %.3g state %.3g", tr.name,
                  cs.what, tr.bar, wc, ws, wo, wso);
            tw = std::fmax(tw, std::fmax(std::fmax(wc, ws), std::fmax(wo, wso)));
        }
        std::printf("  tier %s: %zu cases, worst rel %.3g (bar %.0e)\n", tr.name, sizeof(cases) / sizeof(cases[0]),
                    tw, tr.bar);
    }
}

// the no-op contract: a tier the build lacks, a geometry past the arrays, rows / T <= 0 - the state
// untouched, no crash (gdp.hpp's guard contract, for the chunk API)
static void test_edges() {
    std::mt19937 rng(606);
    const GdpShapes sh{16, 3, 8, 3, 4};
    const int64_t S = gdp_state_elems(sh);
    std::vector<float> state(S, 7.0f);
    const std::vector<float> state0 = state;
    int refused = 0;
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sh, 1, 4,
                                  GdpChunkTier::Wmma, nullptr);   // a CUDA tier: the CPU build lacks it
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sh, 0, 4,
                                  GdpChunkTier::Fma, nullptr);
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sh, 1, 0,
                                  GdpChunkTier::Fma, nullptr);
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sh, 1, -3,
                                  GdpChunkTier::Fma, nullptr);
    GdpShapes bigd = sh;
    bigd.d = kGdpChunkD + 1;   // past the column array
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bigd, 1, 4,
                                  GdpChunkTier::Fma, nullptr);
    GdpShapes bigr = sh;
    bigr.r = kGdpChunkR + 1;   // past the delta array
    refused += !gdp_chunk_prefill(state.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bigr, 1, 4,
                                  GdpChunkTier::Fma, nullptr);
    CHECK(std::equal(state.begin(), state.end(), state0.begin()),
          "edges: a refused call changed the state");
    CHECK(refused == 6, "edges: %d of 6 refused calls returned false", refused);
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Fma) == kGdpChunkCH, "edges: the Fma tier's tile max");
    std::printf("  edges: refused calls are no-ops; Fma tile max %lld\n",
                (long long) gdp_chunk_tile_max(GdpChunkTier::Fma));
}

int main() {
    try {
        test_parity();
        test_rows();
        test_delta_product();
        test_tiers();
        test_edges();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_gdp_chunk_test: %d checks, %d failed, worst rel %.3g\n", g_checks, g_fail,
                g_worst);
    return g_fail ? 1 : 0;
}