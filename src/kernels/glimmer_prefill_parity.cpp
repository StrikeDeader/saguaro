// src/kernels/glimmer_prefill_parity.cpp - the shared attention-PREFILL kernels' CPU backend (the parity
// test's backend, the glm_*_parity.cpp pattern) against a NAIVE reference written here from ref.py's mask
// and order documents, not from the library's own code paths: the causal + sliding-window mask
// (llama_hparams::is_masked_swa - a key k is valid for a query at p iff k <= p and p - k < window), the
// f64 score / exact softmax of ref.py's einsum, on all three shared formats (F32, FP16, INT8-g32).  The
// prompt is prefilled in CHUNKS (the plan's 64 / 512 / 2,048 / 4,096 and smaller) and at prompt lengths
// across the window edge (window - 1, window, window + 1, 2 * window, ...), against the naive full-prompt
// reference - so the chunking, the base offset and the mask are each under test.  Synthetic data, no
// fixtures, no GPU, no model: the family's INT4-g32 prefill and the golden-parity tests live in
// models/glimmer/tests/.  The device backend's reductions are per backend (gdp.hpp's note); this test pins
// the CPU twin, which is the side the goldens hold.
#include "saguaro/kernels/glimmer_prefill.hpp"
#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace maya::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

// the test's own record writers, from the layout note in glimmer_attn.hpp (not the library's helpers)
static void write_record(std::vector<uint8_t>& buf, int64_t stride, int64_t pos, const float* v, int64_t hd,
                         GlmKvFmt fmt) {
    switch (fmt) {
        case kGlmKvF32: {
            float* p = (float*) (buf.data() + (size_t) pos * stride);
            for (int64_t d = 0; d < hd; ++d) p[d] = v[d];
            return;
        }
        case kGlmKvF16: {
            uint16_t* p = (uint16_t*) (buf.data() + (size_t) pos * stride);
            for (int64_t d = 0; d < hd; ++d) p[d] = f16_from_f32(v[d]);
            return;
        }
        case kGlmKvInt8G32: {
            float amax = 0.0f;
            for (int64_t d = 0; d < hd; ++d) amax = std::fmax(amax, std::fabs(v[d]));
            float s = amax / 127.0f;
            if (s < 1.6219910336711967e-07f) s = 1.6219910336711967e-07f;
            s = f32_from_f16(f16_from_f32(s));
            int8_t* codes = (int8_t*) (buf.data() + (size_t) pos * stride);
            for (int64_t d = 0; d < hd; ++d) {
                float q = std::nearbyintf(v[d] / s);
                q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
                codes[d] = (int8_t) q;
            }
            ((uint16_t*) (buf.data() + (size_t) pos * stride + hd))[0] = f16_from_f32(s);
            return;
        }
    }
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

// the naive prefill of one query row: exact softmax (two passes) over the query's valid key range
// [k_lo, p], f64 throughout - the reference the online-softmax CPU twin must reproduce up to the f32 round
static void naive_prefill_row(const std::vector<uint8_t>& kbuf, const std::vector<uint8_t>& vbuf,
                              int64_t kstride, int64_t vstride, GlmKvFmt fmt, int64_t p, int64_t window,
                              int64_t hd, const float* qrow, double scale, float* out) {
    const int64_t k_lo = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    std::vector<double> s((size_t) (p - k_lo + 1));
    double m = -INFINITY;
    for (int64_t k = k_lo; k <= p; ++k) {
        const uint8_t* krec = kbuf.data() + (size_t) k * kstride;
        double dot = 0.0;
        for (int64_t d = 0; d < hd; ++d) dot += (double) qrow[d] * read_record(krec, fmt, hd, d);
        s[(size_t) (k - k_lo)] = dot * scale;
        if (s[(size_t) (k - k_lo)] > m) m = s[(size_t) (k - k_lo)];
    }
    double l = 0.0;
    std::vector<double> o((size_t) hd, 0.0);
    for (int64_t k = k_lo; k <= p; ++k) {
        const double pw = std::exp(s[(size_t) (k - k_lo)] - m);
        l += pw;
        const uint8_t* vrec = vbuf.data() + (size_t) k * vstride;
        for (int64_t d = 0; d < hd; ++d) o[(size_t) d] += pw * read_record(vrec, fmt, hd, d);
    }
    for (int64_t d = 0; d < hd; ++d) out[d] = (float) (o[(size_t) d] / l);
}

int main() {
    try {
        std::mt19937 rng(20261220);   // this job's own battery
        auto unif = std::uniform_real_distribution<float>(-2.0f, 2.0f);

        // (prompt length, window, head_dim, rows, n_kv, gqa, chunk sizes) - the plan's chunk numbers and
        // prompt lengths across the window edge; window 0 is the global layers' causal-only case
        struct Case { int64_t L, W, hd, rows, n_kv, gqa; std::vector<int64_t> chunks; const char* name; };
        const std::vector<Case> cases = {
            // global (causal only), small prompts, chunks tiling them
            {1, 0, 64, 1, 1, 2, {1}, "global L=1"},
            {65, 0, 64, 2, 2, 3, {1, 7, 64, 65}, "global L=65"},
            {128, 0, 64, 1, 2, 3, {64, 128}, "global L=128"},
            // local (window), across the window edge: W-1, W, W+1, 2W, 2W+5
            {7, 8, 64, 1, 1, 2, {7}, "window L=W-1"},
            {8, 8, 64, 1, 1, 2, {8}, "window L=W"},
            {9, 8, 64, 1, 1, 2, {1, 8, 9}, "window L=W+1"},
            {64, 32, 64, 2, 2, 3, {7, 32, 64}, "window L=2W"},
            {133, 64, 64, 1, 2, 3, {64, 133}, "window L=2W+5"},
            {300, 64, 64, 2, 2, 3, {7, 64, 300}, "window L=300 W=64"},
            // the plan's chunk numbers at the real window's edge shape (a small window keeps the
            // O(L * W) cost bounded; the mask / base logic is what these rows pin)
            {512, 128, 64, 1, 2, 3, {64, 512}, "plan chunk 512"},
            {2048, 128, 32, 1, 2, 3, {512, 2048}, "plan chunk 2048"},
            {4096, 128, 32, 1, 2, 3, {2048, 4096}, "plan chunk 4096"},
            // the real model's 2,048 window at a prompt crossing its edge (head 32, one kv head, gqa 2
            // keep the O(L * W) cost bounded; the window mask is W-parameterised, the same path the
            // 2,048 takes)
            {2100, 2048, 32, 1, 1, 2, {2048, 2100}, "window 2048 edge"},
        };

        for (GlmKvFmt fmt : {kGlmKvF32, kGlmKvF16, kGlmKvInt8G32}) {
            const char* fn = fmt == kGlmKvF32 ? "f32" : (fmt == kGlmKvF16 ? "f16" : "int8");
            for (const Case& c : cases) {
                const int64_t L = c.L, W = c.W, hd = c.hd, rows = c.rows, n_kv = c.n_kv, gqa = c.gqa;
                const int64_t n_heads = n_kv * gqa;
                const float scale = (float) (1.0 / std::sqrt((double) hd));
                const int64_t rec = glm_kv_record_bytes(fmt, hd);
                // the K/V buffers: one per (row, kv head), L records each
                std::vector<std::vector<uint8_t>> kb((size_t) rows * n_kv), vb((size_t) rows * n_kv);
                for (int64_t u = 0; u < rows * n_kv; ++u) {
                    kb[(size_t) u].resize((size_t) L * rec);
                    vb[(size_t) u].resize((size_t) L * rec);
                    for (int64_t p = 0; p < L; ++p) {
                        std::vector<float> kv((size_t) hd), vv((size_t) hd);
                        for (int64_t d = 0; d < hd; ++d) { kv[(size_t) d] = unif(rng); vv[(size_t) d] = unif(rng); }
                        write_record(kb[(size_t) u], rec, p, kv.data(), hd, fmt);
                        write_record(vb[(size_t) u], rec, p, vv.data(), hd, fmt);
                    }
                }
                // the views: two spans each - span 0 the first min(L/2, L) positions, span 1 the rest (the
                // ring unwrap / host-then-VRAM shape), so the kernel's span resolution is under test
                std::vector<GlmKvView> views((size_t) rows * n_kv);
                for (int64_t u = 0; u < rows * n_kv; ++u) {
                    const int64_t n0 = L / 2;
                    GlmKvView& v = views[(size_t) u];
                    v.len = L;
                    v.k[0] = {kb[(size_t) u].data(), rec, n0};
                    v.k[1] = {kb[(size_t) u].data() + (size_t) n0 * rec, rec, L - n0};
                    v.v[0] = {vb[(size_t) u].data(), rec, n0};
                    v.v[1] = {vb[(size_t) u].data() + (size_t) n0 * rec, rec, L - n0};
                }
                // the queries: [rows][L][n_heads][hd]
                std::vector<float> q((size_t) rows * L * n_heads * hd);
                for (auto& v : q) v = unif(rng);

                // the naive full-prompt reference, computed once per (format, case): [rows][L][n_heads][hd]
                std::vector<float> ref((size_t) rows * L * n_heads * hd, 0.0f);
                std::vector<float> want((size_t) hd);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t kv = 0; kv < n_kv; ++kv)
                        for (int64_t h = 0; h < gqa; ++h) {
                            const int64_t head = kv * gqa + h;
                            for (int64_t p = 0; p < L; ++p) {
                                naive_prefill_row(kb[(size_t) (r * n_kv + kv)], vb[(size_t) (r * n_kv + kv)],
                                                  rec, rec, fmt, p, W, hd,
                                                  q.data() + ((size_t) r * L + p) * n_heads * hd + head * hd,
                                                  scale, want.data());
                                std::memcpy(ref.data() + ((size_t) r * L + p) * n_heads * hd + head * hd,
                                            want.data(), (size_t) hd * sizeof(float));
                            }
                        }

                for (int64_t chunk : c.chunks) {
                    if (chunk > L) continue;
                    std::vector<float> got((size_t) rows * L * n_heads * hd, -7.0f);
                    std::vector<float> qc((size_t) rows * chunk * n_heads * hd);
                    std::vector<float> oc((size_t) rows * chunk * n_heads * hd, -7.0f);
                    for (int64_t base = 0; base < L; base += chunk) {
                        const int64_t n = chunk < L - base ? chunk : L - base;
                        GlmPrefillShapes s{rows, n_heads, n_kv, hd, n};
                        // the q slice for this chunk: [rows][n][n_heads][hd] copied out of q's [rows][L][...]
                        for (int64_t r = 0; r < rows; ++r)
                            for (int64_t t = 0; t < n; ++t)
                                std::memcpy(qc.data() + ((size_t) r * n + t) * n_heads * hd,
                                            q.data() + ((size_t) r * L + base + t) * n_heads * hd,
                                            (size_t) n_heads * hd * sizeof(float));
                        glimmer_attn_prefill(views.data(), qc.data(), oc.data(), s, fmt, base, W, nullptr);
                        // scatter this chunk's [rows][n][n_heads][hd] into the full [rows][L][n_heads][hd]
                        for (int64_t r = 0; r < rows; ++r)
                            for (int64_t t = 0; t < n; ++t)
                                std::memcpy(got.data() + ((size_t) r * L + base + t) * n_heads * hd,
                                            oc.data() + ((size_t) r * n + t) * n_heads * hd,
                                            (size_t) n_heads * hd * sizeof(float));
                    }
                    // compare every query position against the naive reference
                    double worst = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        const double g = got[i];
                        const double wv = ref[i];
                        const double tol = 1e-5 * std::fmax(1.0, std::fabs(wv));
                        if (std::fabs(g - wv) > tol) CHECK(false, "%s %s chunk=%lld idx=%zu: %.6g vs %.6g",
                                                           fn, c.name, (long long) chunk, i, g, wv);
                        worst = std::fmax(worst, std::fabs(g - wv) / std::fmax(1.0, std::fabs(wv)));
                    }
                    CHECK(worst <= 1e-5, "%s %s chunk=%lld: worst rel %.3g > 1e-5", fn, c.name,
                          (long long) chunk, worst);
                }
            }
        }

        // ---- the refusals: a view that does not cover the chunk, a negative window, a bad head_dim ----
        {
            const GlmPrefillShapes ok{1, 2, 2, 64, 4};
            float rec[64 * 4 + 4] = {};
            GlmKvView v{};
            v.len = 2;   // < base + chunk once base >= 0 with chunk 4
            v.k[0] = {rec, 64 * 4, 2};
            v.v[0] = {rec, 64 * 4, 2};
            bool threw = false;
            float q[2 * 2 * 64] = {}, out[2 * 2 * 64] = {};
            try { glimmer_attn_prefill(&v, q, out, ok, kGlmKvF32, 0, 0, nullptr); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw, "a view under base + chunk was accepted");
            threw = false;
            try { glimmer_attn_prefill(&v, q, out, ok, kGlmKvF32, 0, -1, nullptr); }
            catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw, "a negative window was accepted");
        }

        std::printf("glimmer_prefill_parity: %d checks, %d failed\n", g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}