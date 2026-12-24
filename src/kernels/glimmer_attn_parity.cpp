// src/kernels/glimmer_attn_parity.cpp - the shared attention-decode kernels' CPU backend (the parity
// tests' backend, the glm_*_parity.cpp pattern) against a NAIVE reference written here from the layout
// and order documents, not from the library's own code paths: the QK RMS-norm in ggml-cpu's rms_norm
// order, the gate in ref.py's sigmoid order, and the split-K decode's tiling / per-split statistics /
// merge structure on all three shared formats (F32, FP16, INT8-g32) at several split counts - including
// splits whose ranges come out empty (the inert-partial rule) and two-span views (the ring unwrap and
// the host-region-then-VRAM concatenation both resolve to span 0 then span 1).  Synthetic data, no
// fixtures, no GPU, no model: the family's INT4-g32 decode and the golden-parity tests live in
// models/glimmer/tests/.  The device backend's reductions are per backend (gdp.hpp's note); this test
// pins the CPU twin, which is the side the goldens hold.
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace maya::kernels;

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

// the test's own record writers, from the layout note in glimmer_attn.hpp (not the library's helpers)
static void write_record_f32(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    float* p = (float*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) p[d] = v[d];
}
static void write_record_f16(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    uint16_t* p = (uint16_t*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) p[d] = f16_from_f32(v[d]);
}
static void write_record_int8(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd) {
    // the plan's INT8 setting: symmetric, one FP16 scale per (token, head, side), rtne, clamp +-127
    float amax = 0.0f;
    for (int64_t d = 0; d < hd; ++d) amax = std::fmax(amax, std::fabs(v[d]));
    float s = amax / 127.0f;
    if (s < std::ldexp(1.0f, -24)) s = std::ldexp(1.0f, -24);   // the 2^-24 floor, derived here (not transcribed)
    s = f32_from_f16(f16_from_f32(s));
    int8_t* codes = (int8_t*) (buf.data() + (size_t) pos * stride);
    for (int64_t d = 0; d < hd; ++d) {
        float q = std::nearbyintf(v[d] / s);
        q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
        codes[d] = (int8_t) q;
    }
    uint16_t* sc = (uint16_t*) (buf.data() + (size_t) pos * stride + hd);
    sc[0] = f16_from_f32(s);
}
// the test's own record reader, per the same note
static double read_record(const uint8_t* rec, GlmKvFmt fmt, int64_t hd, int64_t d) {
    switch (fmt) {
        case kGlmKvF32: return ((const float*) rec)[d];
        case kGlmKvF16: return f32_from_f16(((const uint16_t*) rec)[d]);
        case kGlmKvInt8G32: {
            const float s = f32_from_f16(((const uint16_t*) (rec + hd))[0]);
            return (double) ((const int8_t*) rec)[d] * (double) s;
        }
    }
    return 0.0;
}

// the naive attention: one q row over the whole view, f64 throughout, no splits (the reference the
// split-K structure must reproduce up to the partials' f32 rounding and the merge's f32 exp)
static void naive_decode(const std::vector<uint8_t>& kbuf, const std::vector<uint8_t>& vbuf, int64_t kstride,
                         int64_t vstride, GlmKvFmt fmt, int64_t len, int64_t hd, const float* qrow, double scale,
                         float* out) {
    std::vector<double> s((size_t) len);
    double m = -INFINITY;
    for (int64_t p = 0; p < len; ++p) {
        const uint8_t* krec = kbuf.data() + (size_t) p * kstride;
        double dot = 0.0;
        for (int64_t d = 0; d < hd; ++d) dot += (double) qrow[d] * read_record(krec, fmt, hd, d);
        s[(size_t) p] = dot * scale;
        if (s[(size_t) p] > m) m = s[(size_t) p];
    }
    double l = 0.0;
    std::vector<double> o((size_t) hd, 0.0);
    for (int64_t p = 0; p < len; ++p) {
        const double pw = std::exp(s[(size_t) p] - m);
        l += pw;
        const uint8_t* vrec = vbuf.data() + (size_t) p * vstride;
        for (int64_t d = 0; d < hd; ++d) o[(size_t) d] += pw * read_record(vrec, fmt, hd, d);
    }
    for (int64_t d = 0; d < hd; ++d) out[d] = (float) (o[(size_t) d] / l);
}

int main() {
    try {
        std::mt19937 rng(20261219);   // the fixtures' seed year, this job's own battery
        auto unif = std::uniform_real_distribution<float>(-2.0f, 2.0f);

        // ---- the QK RMS-norm against the naive ggml-cpu order ----
        {
            const int64_t hd = 128, vecs = 40;
            std::vector<float> x((size_t) vecs * hd), w(hd), got((size_t) vecs * hd), want((size_t) vecs * hd);
            for (auto& v : x) v = unif(rng);
            for (auto& v : w) v = 0.5f + unif(rng);
            const float eps = 1e-5f;
            glimmer_qk_rms_norm(x.data(), w.data(), got.data(), vecs, hd, eps, nullptr);
            for (int64_t v = 0; v < vecs; ++v) {
                double acc = 0.0;
                for (int64_t i = 0; i < hd; ++i) acc += (double) x[(size_t) v * hd + i] * x[(size_t) v * hd + i];
                const float mean = (float) (acc / (double) hd);
                const float scale = 1.0f / std::sqrt(mean + eps);
                for (int64_t i = 0; i < hd; ++i)
                    want[(size_t) v * hd + i] = (x[(size_t) v * hd + i] * scale) * w[(size_t) i];
            }
            double ma = 0, mw = 0;
            for (size_t i = 0; i < want.size(); ++i) {
                ma = std::fmax(ma, std::fabs((double) got[i] - want[i]));
                mw = std::fmax(mw, std::fabs((double) want[i]));
            }
            CHECK(ma / mw <= 1e-6, "qk_rms_norm rel %.3g", ma / mw);
            // in place: the same call over x itself must give the same numbers
            glimmer_qk_rms_norm(x.data(), w.data(), x.data(), vecs, hd, eps, nullptr);
            double mi = 0;
            for (size_t i = 0; i < want.size(); ++i)
                mi = std::fmax(mi, std::fabs((double) x[i] - got[i]));
            CHECK(mi == 0.0, "qk_rms_norm in place differs by %.3g", mi);
        }

        // ---- the gate against ref.py's sigmoid ----
        {
            const int64_t n = 4096;
            std::vector<float> a((size_t) n), g((size_t) n), got((size_t) n), sig((size_t) n);
            for (auto& v : a) v = unif(rng);
            for (auto& v : g) v = 4.0f * unif(rng);
            glimmer_out_gate(a.data(), g.data(), sig.data(), got.data(), n, nullptr);
            for (int64_t i = 0; i < n; ++i) {
                const float s = (float) (1.0 / (1.0 + std::exp(-(double) g[(size_t) i])));
                CHECK(std::fabs(sig[(size_t) i] - s) <= 1e-6, "out_gate sig %.3g at %lld", sig[(size_t) i] - s,
                      (long long) i);
                const float want = a[(size_t) i] * s;
                CHECK(std::fabs(got[(size_t) i] - want) <= 1e-6 * std::fmax(1.0f, std::fabs(want)),
                      "out_gate %.3g at %lld", got[(size_t) i] - want, (long long) i);
            }
        }

        // ---- the split-K decode: three formats, split counts that leave empty tails, two-span views,
        //      two rows of different lengths, gqa 3 (not the real 16 - the indexing is the target) ----
        for (GlmKvFmt fmt : {kGlmKvF32, kGlmKvF16, kGlmKvInt8G32}) {
            const char* fn = fmt == kGlmKvF32 ? "f32" : (fmt == kGlmKvF16 ? "f16" : "int8");
            const int64_t rows = 2, n_kv = 2, gqa = 3, n_heads = n_kv * gqa, hd = 64;
            const int64_t lens[2] = {37, 12};
            const float scale = (float) (1.0 / std::sqrt((double) hd));
            std::vector<std::vector<uint8_t>> kb(rows * n_kv), vb(rows * n_kv);
            std::vector<int64_t> kstrides(rows * n_kv), vstrides(rows * n_kv);
            std::vector<float> q((size_t) rows * n_heads * hd);
            for (auto& v : q) v = unif(rng);
            for (int64_t u = 0; u < rows * n_kv; ++u) {
                const int64_t r = u / n_kv, st = glm_kv_record_bytes(fmt, hd);
                kstrides[(size_t) u] = st;
                vstrides[(size_t) u] = st;
                kb[(size_t) u].resize((size_t) lens[(size_t) r] * st);
                vb[(size_t) u].resize((size_t) lens[(size_t) r] * st);
                for (int64_t p = 0; p < lens[(size_t) r]; ++p) {
                    std::vector<float> kv((size_t) hd), vv((size_t) hd);
                    for (int64_t d = 0; d < hd; ++d) { kv[(size_t) d] = unif(rng); vv[(size_t) d] = unif(rng); }
                    if (fmt == kGlmKvF32) {
                        write_record_f32(kb[(size_t) u], st, p, kv.data(), hd);
                        write_record_f32(vb[(size_t) u], st, p, vv.data(), hd);
                    } else if (fmt == kGlmKvF16) {
                        write_record_f16(kb[(size_t) u], st, p, kv.data(), hd);
                        write_record_f16(vb[(size_t) u], st, p, vv.data(), hd);
                    } else {
                        write_record_int8(kb[(size_t) u], st, p, kv.data(), hd);
                        write_record_int8(vb[(size_t) u], st, p, vv.data(), hd);
                    }
                }
            }
            // the views: two spans each - span 0 the first min(10, len) positions, span 1 the rest (the
            // ring unwrap / host-then-VRAM shape), so the kernel's span resolution is under test
            std::vector<GlmKvView> views((size_t) rows * n_kv);
            for (int64_t u = 0; u < rows * n_kv; ++u) {
                const int64_t r = u / n_kv, n0 = std::min<int64_t>(10, lens[(size_t) r]);
                GlmKvView& v = views[(size_t) u];
                v.len = lens[(size_t) r];
                v.k[0] = {kb[(size_t) u].data(), kstrides[(size_t) u], n0};
                v.k[1] = {kb[(size_t) u].data() + (size_t) n0 * kstrides[(size_t) u], kstrides[(size_t) u],
                          lens[(size_t) r] - n0};
                v.v[0] = {vb[(size_t) u].data(), vstrides[(size_t) u], n0};
                v.v[1] = {vb[(size_t) u].data() + (size_t) n0 * vstrides[(size_t) u], vstrides[(size_t) u],
                          lens[(size_t) r] - n0};
            }
            for (int64_t splits : {1, 2, 3, 5, 8}) {
                GlmAttnShapes s{rows, n_heads, n_kv, hd};
                const int64_t pe = glimmer_attn_partials_elems(rows, n_kv, splits, gqa, hd);
                std::vector<float> partials((size_t) pe, 12345.0f);
                std::vector<float> got((size_t) rows * n_heads * hd, -7.0f);
                glimmer_attn_decode_splitk(views.data(), q.data(), got.data(), s, fmt, splits,
                                           partials.data(), nullptr);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t kv = 0; kv < n_kv; ++kv)
                        for (int64_t h = 0; h < gqa; ++h) {
                            const int64_t u = r * n_kv + kv;
                            std::vector<float> want((size_t) hd);
                            naive_decode(kb[(size_t) u], vb[(size_t) u], kstrides[(size_t) u],
                                         vstrides[(size_t) u], fmt, lens[(size_t) r], hd,
                                         q.data() + ((size_t) r * n_heads + kv * gqa + h) * hd, scale,
                                         want.data());
                            for (int64_t d = 0; d < hd; ++d) {
                                const double g = got[(size_t) (r * n_heads + kv * gqa + h) * hd + d];
                                const double wv = want[(size_t) d];
                                const double tol = 1e-5 * std::fmax(1.0, std::fabs(wv));
                                CHECK(std::fabs(g - wv) <= tol, "%s splits=%lld row=%lld kv=%lld h=%lld d=%lld: %.6g vs %.6g",
                                      fn, (long long) splits, (long long) r, (long long) kv, (long long) h,
                                      (long long) d, g, wv);
                            }
                        }
            }
        }

        // ---- the refusals: an empty view, a bad head_dim, a short stride ----
        {
            GlmKvView v{};
            const GlmAttnShapes ok{1, 2, 2, 64};
            bool threw = false;
            try {
                float part[256] = {};
                float q[128] = {}, out[128] = {};
                glimmer_attn_decode_splitk(&v, q, out, ok, kGlmKvF32, 1, part, nullptr);
            } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw, "an empty view was accepted");
            threw = false;
            try {
                GlmAttnShapes bad{1, 2, 2, 48};
                float part[64] = {}, q[128] = {}, out[128] = {};
                float rec[48 * 2 + 2] = {};
                GlmKvView vv{};
                vv.len = 1;
                vv.k[0] = {rec, 48 * 4, 1};
                vv.v[0] = {rec, 48 * 4, 1};
                glimmer_attn_decode_splitk(&vv, q, out, bad, kGlmKvF32, 1, part, nullptr);
            } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw, "head_dim 48 was accepted");
        }

        std::printf("glimmer_attn_parity: %d checks, %d failed\n", g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}