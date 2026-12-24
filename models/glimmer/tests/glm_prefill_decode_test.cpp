// GL0.3b's prefill-decode consistency test: prefill-then-decode equals decode-only on the CPU reference,
// in BOTH K/V formats the plan names - the trained INT4-g32 (the family's, through glm_kv_prefill's
// routing) and the INT8 setting (the shared kernel's).  A conversation's prompt is prefilled in one chunk
// (the K/V appended through the global store's append - the same quantise the decode's append writes),
// then the next position is decoded over the store; the reference is the decode-only path (every position
// appended and decoded one at a time).  The two must agree: the prefill tile and the split-K decode
// compute the same causal attention over the same K/V bits, and the prefill leaves the store in exactly
// the state the decode-only path would.  Synthetic data, no fixtures, no GPU, no model: the global (causal,
// NoPE) case - the local layers' window mask is glimmer_prefill_parity's (synthetic, against the naive
// reference) and glm_prefill_ref_test's (the tiny goldens).  gqa 2, head 64, a prompt that exercises the
// causal edge at both ends.
#include "glimmer/kernels/glm_attn.hpp"
#include "saguaro/kernels/glimmer_prefill.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace glimmer::kernels;
using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvView;
using maya::kernels::GlmPrefillShapes;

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

// one conversation's global store over a flat host region (the whole prompt fits the host tier, so the
// view is the single span the two-span contract's first span); the vram bases are non-null dummies the
// append never touches (vram_cap 0)
struct Store {
    std::vector<uint8_t> hk, hv, vk, vv;
    GlmGlobalStore st;
};

static Store make_store(int fmt, int64_t cap, int64_t stride) {
    Store s;
    s.hk.resize((size_t) cap * stride);
    s.hv.resize((size_t) cap * stride);
    s.vk.resize((size_t) stride);
    s.vv.resize((size_t) stride);
    s.st.host_k = s.hk.data();
    s.st.host_v = s.hv.data();
    s.st.vram_k = s.vk.data();
    s.st.vram_v = s.vv.data();
    s.st.host_cap = cap;
    s.st.vram_cap = 0;
    s.st.split = cap;
    s.st.n = 0;
    s.st.fmt = fmt;
    return s;
}

int main() {
    try {
        std::mt19937 rng(20261220);
        auto unif = std::uniform_real_distribution<float>(-2.0f, 2.0f);

        const int64_t rows = 1, nh = 4, nkv = 2, hd = 64, T = 40;
        const int64_t gqa = nh / nkv;
        const GlmAttnShapes ds{rows, nh, nkv, hd};
        const int64_t qdim = nh * hd, kdim = nkv * hd;

        for (int fmt : {kGlmKvInt4G32, (int) maya::kernels::kGlmKvInt8G32}) {
            const char* fn = fmt == kGlmKvInt4G32 ? "int4" : "int8";
            const int64_t rec = fmt == kGlmKvInt4G32 ? glm_int4_record_bytes(hd)
                                                     : maya::kernels::glm_kv_record_bytes(
                                                           maya::kernels::kGlmKvInt8G32, hd);
            const int64_t stride = nkv * rec;

            // the conversation's K (post QK-norm; the global layer is NoPE so no RoPE) and V, and the Q
            std::vector<float> kv((size_t) (T + 1) * kdim), vv((size_t) (T + 1) * kdim);
            std::vector<float> q((size_t) (T + 1) * qdim);
            for (auto& x : kv) x = unif(rng);
            for (auto& x : vv) x = unif(rng);
            for (auto& x : q) x = unif(rng);

            // ---- the decode-only reference: append each position, decode over [0, p] ----
            Store ref = make_store(fmt, T + 1, stride);
            std::vector<float> ref_out((size_t) (T + 1) * qdim, -7.0f);
            std::vector<float> k1(kdim), v1(kdim);
            std::vector<int64_t> pos1{0};
            std::vector<GlmKvView> rviews((size_t) nkv);
            const int64_t pe = maya::kernels::glimmer_attn_partials_elems(rows, nkv, 1, gqa, hd);
            std::vector<float> rpartials((size_t) pe, 0.0f);
            for (int64_t p = 0; p <= T; ++p) {
                pos1[0] = p;
                for (int64_t d = 0; d < kdim; ++d) {
                    k1[d] = kv[(size_t) p * kdim + d];
                    v1[d] = vv[(size_t) p * kdim + d];
                }
                glm_global_append(k1.data(), v1.data(), &ref.st, pos1.data(), ds, nullptr, nullptr, nullptr);
                ref.st.n = p + 1;
                for (int64_t u = 0; u < nkv; ++u) rviews[(size_t) u] = glm_global_view(ref.st, ds, u);
                glm_kv_decode_splitk(rviews.data(), q.data() + (size_t) p * qdim,
                                     ref_out.data() + (size_t) p * qdim, ds, fmt, 1, rpartials.data(),
                                     nullptr);
            }

            // ---- prefill-then-decode: append [0, T), prefill the chunk, then append T and decode it ----
            Store test = make_store(fmt, T + 1, stride);
            std::vector<float> prefill_out((size_t) T * qdim, -7.0f);
            for (int64_t p = 0; p < T; ++p) {
                pos1[0] = p;
                for (int64_t d = 0; d < kdim; ++d) {
                    k1[d] = kv[(size_t) p * kdim + d];
                    v1[d] = vv[(size_t) p * kdim + d];
                }
                glm_global_append(k1.data(), v1.data(), &test.st, pos1.data(), ds, nullptr, nullptr,
                                  nullptr);
                test.st.n = p + 1;
            }
            std::vector<GlmKvView> tviews((size_t) nkv);
            for (int64_t u = 0; u < nkv; ++u) tviews[(size_t) u] = glm_global_view(test.st, ds, u);   // [0, T)
            const GlmPrefillShapes ps{rows, nh, nkv, hd, T};
            glm_kv_prefill(tviews.data(), q.data(), prefill_out.data(), ps, fmt, 0, 0, nullptr);
            // the next position: append T, decode over [0, T]
            pos1[0] = T;
            for (int64_t d = 0; d < kdim; ++d) {
                k1[d] = kv[(size_t) T * kdim + d];
                v1[d] = vv[(size_t) T * kdim + d];
            }
            glm_global_append(k1.data(), v1.data(), &test.st, pos1.data(), ds, nullptr, nullptr, nullptr);
            test.st.n = T + 1;
            std::vector<float> decode_out((size_t) qdim, -7.0f);
            for (int64_t u = 0; u < nkv; ++u) tviews[(size_t) u] = glm_global_view(test.st, ds, u);   // [0, T + 1)
            glm_kv_decode_splitk(tviews.data(), q.data() + (size_t) T * qdim, decode_out.data(), ds, fmt, 1,
                                 rpartials.data(), nullptr);

            // ---- the two must agree: the prefill's chunk output and the decode's next position ----
            for (int64_t p = 0; p < T; ++p)
                for (int64_t d = 0; d < qdim; ++d) {
                    ++g_checks;
                    const double g = prefill_out[(size_t) p * qdim + d];
                    const double w = ref_out[(size_t) p * qdim + d];
                    const double tol = 1e-5 * std::fmax(1.0, std::fabs(w));
                    if (std::fabs(g - w) > tol) {
                        ++g_fail;
                        std::fprintf(stderr, "FAIL %s prefill p=%lld d=%lld: %.6g vs %.6g\n", fn,
                                     (long long) p, (long long) d, g, w);
                    }
                }
            for (int64_t d = 0; d < qdim; ++d) {
                ++g_checks;
                const double g = decode_out[d];
                const double w = ref_out[(size_t) T * qdim + d];
                const double tol = 1e-5 * std::fmax(1.0, std::fabs(w));
                if (std::fabs(g - w) > tol) {
                    ++g_fail;
                    std::fprintf(stderr, "FAIL %s decode-after-prefill d=%lld: %.6g vs %.6g\n", fn,
                                 (long long) d, g, w);
                }
            }
            std::printf("%s: prefill-then-decode == decode-only over %lld positions\n", fn, (long long) (T + 1));
        }

        std::printf("glm_prefill_decode_test: %d checks, %d failed\n", g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}