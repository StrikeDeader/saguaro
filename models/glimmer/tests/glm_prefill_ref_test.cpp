// GL0.3b's golden-parity test: the CPU prefill reference against gl0-1's goldens on the tiny model - the
// prefill tile for a whole prompt (the local layers' 2,048-window mask and the global layer's causal
// NoPE), driven seam by seam the way glm_attn_ref_test drives the decode: the QK-norm and RoPE from the
// GGUF's own projections of the golden attn_norm, the golden K (roped on the local layers) and projected
// V appended through the ring (local) / the host-tier + VRAM-window global store, and the prefill output
// held to the golden attn_out (pre-gate) at the manifest's 1e-5 bar.  The prompt is prefilled in chunks
// (the whole prompt, and chunked with a partial last chunk) so the chunking, the base offset and the mask
// are each under test against llama.cpp.  The window edge and the plan's 64 / 512 / 2,048 / 4,096 chunk
// numbers at large prompts are glimmer_prefill_parity's (synthetic); the tiny trunk's 40 tokens cannot
// cross the 2,048 window.  The real 5-layer slice's goldens are the manager's check (the slice + its
// goldens live outside this worktree and the Q4_K dequantizer has not landed - gl0-1's REPORT says so).
#include "glimmer/ref/fixture.hpp"

#include "glimmer/kernels/glm_attn.hpp"
#include "saguaro/kernels/glimmer_prefill.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace glimmer::ref;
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

// x (T, in) times W (out, in) with f64 accumulation - glm_attn_ref_test's mm, the projections the golden
// test drives the kernels with
static std::vector<float> mm(const Model& m, const std::string& w, const float* x, size_t T, size_t in) {
    const auto shape = m.shape(w);            // GGUF order: [in, out]
    const size_t out = shape[1];
    const std::vector<float> W = m.f32(w);    // numpy order (out, in)
    std::vector<float> y(T * out);
    for (size_t r = 0; r < T; ++r)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double) W[o * in + k] * x[r * in + k];
            y[r * out + o] = (float) s;
        }
    return y;
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    try {
        const double bar = 1e-5;
        Golden g(fixture("tiny-glimmer.full.gld"));
        Model m(fixture("tiny-glimmer.gguf"));
        const auto toks = g.tokens();
        const size_t T = toks.size(), E = m.u("muse-glimmer.embedding_length"),
                     nb = m.u("muse-glimmer.block_count"), nh = m.u("muse-glimmer.attention.head_count"),
                     nhkv = m.u("muse-glimmer.attention.head_count_kv"),
                     hd = m.u("muse-glimmer.attention.key_length");
        const float eps = (float) m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
        const float freq_base = (float) m.f("muse-glimmer.rope.freq_base_swa");
        const int64_t window = (int64_t) m.u("muse-glimmer.attention.sliding_window");
        const auto pat = m.u_array("muse-glimmer.attention.sliding_window_pattern");
        CHECK(T == 40 && E == 128 && nb == 4 && nh == 2 && nhkv == 1 && hd == 64,
              "geometry T=%zu E=%zu nb=%zu nh=%zu nhkv=%zu hd=%zu", T, E, nb, nh, nhkv, hd);
        CHECK(pat.size() == nb && pat[0] == 1 && pat[1] == 1 && pat[2] == 1 && pat[3] == 0,
              "the tiny pattern is 3 local + 1 global");
        CHECK(window == 2048 && glm_ring_capacity(window) == 2064, "the plan's ring numbers");

        const int64_t qdim = (int64_t) (nh * hd), kdim = (int64_t) (nhkv * hd);
        // the chunk sizes: the whole prompt, and chunked with a partial last chunk (7 does not divide 40)
        const std::vector<int64_t> chunks = {(int64_t) T, 8, 7};

        double worst = 0;
        for (size_t ll = 0; ll < nb; ++ll) {
            const std::string L = "-" + std::to_string(ll);
            const std::string pre = "blk." + std::to_string(ll) + ".";
            const auto attn_norm = g.at("llama.attn_norm" + L);
            const auto q_raw = mm(m, pre + "attn_q.weight", attn_norm.f.data(), T, E);
            const auto k_raw = mm(m, pre + "attn_k.weight", attn_norm.f.data(), T, E);
            const auto v_raw = mm(m, pre + "attn_v.weight", attn_norm.f.data(), T, E);
            const auto qnw = m.f32(pre + "attn_q_norm.weight");
            const auto knw = m.f32(pre + "attn_k_norm.weight");
            const auto attn_gold = g.at("llama.attn_out" + L);

            // ---- the QK-norm + RoPE (the local layers), the same seams glm_attn_ref_test holds ----
            std::vector<float> qn(T * qdim), kn(T * kdim);
            maya::kernels::glimmer_qk_rms_norm(q_raw.data(), qnw.data(), qn.data(), (int64_t) (T * nh),
                                               (int64_t) hd, eps, nullptr);
            maya::kernels::glimmer_qk_rms_norm(k_raw.data(), knw.data(), kn.data(), (int64_t) (T * nhkv),
                                               (int64_t) hd, eps, nullptr);
            std::vector<float> qr = qn, kr = kn;
            std::vector<int64_t> pos(T);
            for (size_t t = 0; t < T; ++t) pos[t] = (int64_t) t;
            if (pat[ll]) {
                glm_rope_step(qr.data(), pos.data(), (int64_t) T, (int64_t) nh, (int64_t) hd, freq_base,
                              nullptr);
                glm_rope_step(kr.data(), pos.data(), (int64_t) T, (int64_t) nhkv, (int64_t) hd, freq_base,
                              nullptr);
            }
            const std::vector<float>& kq = pat[ll] ? kr : kn;   // the store's K: roped (local) / normed (global)
            const std::vector<float>& qq = pat[ll] ? qr : qn;   // the queries: roped (local) / normed (global)

            // ---- the store: the ring (local) / the host-tier + VRAM-window global store, F32 ----
            std::vector<GlmRingStore> rings(1);
            std::vector<GlmGlobalStore> globals(1);
            std::vector<std::vector<float>> store_bufs;
            auto fresh = [&](size_t n) {
                store_bufs.emplace_back(n, 0.0f);
                return store_bufs.back().data();
            };
            if (pat[ll]) {
                rings[0].k = fresh((size_t) 2064 * nhkv * hd);
                rings[0].v = fresh((size_t) 2064 * nhkv * hd);
                rings[0].capacity = 2064;
                rings[0].window = window;
                rings[0].fmt = maya::kernels::kGlmKvF32;
            } else {
                globals[0].host_k = fresh((size_t) 20 * nhkv * hd);
                globals[0].host_v = fresh((size_t) 20 * nhkv * hd);
                globals[0].vram_k = fresh((size_t) 20 * nhkv * hd);
                globals[0].vram_v = fresh((size_t) 20 * nhkv * hd);
                globals[0].host_cap = 20;
                globals[0].vram_cap = 20;
                globals[0].split = 20;   // positions 0..19 host, 20..39 VRAM: both spans get read
                globals[0].n = 0;
                globals[0].fmt = maya::kernels::kGlmKvF32;
            }

            // ---- append the whole prompt's K/V (the same quantise the decode's append writes) ----
            const GlmAttnShapes append_s{1, (int64_t) nh, (int64_t) nhkv, (int64_t) hd};
            std::vector<float> k1(kdim), v1(kdim);
            std::vector<int64_t> pos1{0};
            for (size_t t = 0; t < T; ++t) {
                pos1[0] = (int64_t) t;
                for (int64_t d = 0; d < kdim; ++d) {
                    k1[d] = kq[t * kdim + d];
                    v1[d] = v_raw[t * kdim + d];
                }
                if (pat[ll]) {
                    glm_ring_append(k1.data(), v1.data(), rings.data(), pos1.data(), append_s, nullptr,
                                    nullptr, nullptr);
                } else {
                    glm_global_append(k1.data(), v1.data(), globals.data(), pos1.data(), append_s, nullptr,
                                      nullptr, nullptr);
                    const int64_t n = (int64_t) t + 1;
                    if (globals[0].n < n) globals[0].n = n;
                }
            }

            // ---- the views over the appended store ----
            std::vector<GlmKvView> views(1);
            if (pat[ll])
                views[0] = glm_ring_view(rings[0], append_s, (int64_t) (T - 1), 0);
            else
                views[0] = glm_global_view(globals[0], append_s, 0);

            // ---- the prefill, in chunks, against the golden attn_out ----
            for (int64_t chunk : chunks) {
                std::vector<float> out((size_t) (T * qdim), -7.0f);
                for (int64_t base = 0; base < (int64_t) T; base += chunk) {
                    const int64_t n = chunk < (int64_t) T - base ? chunk : (int64_t) T - base;
                    const GlmPrefillShapes s{1, (int64_t) nh, (int64_t) nhkv, (int64_t) hd, n};
                    glm_kv_prefill(views.data(), qq.data() + base * qdim, out.data() + base * qdim, s,
                                   maya::kernels::kGlmKvF32, base, pat[ll] ? window : 0, nullptr);
                }
                const double d = diff(out, attn_gold).rel();
                CHECK(d <= bar, "layer %zu: prefill chunk=%lld rel %.3g > %.3g", ll, (long long) chunk, d,
                      bar);
                worst = std::fmax(worst, d);
            }
        }

        std::printf("glm_prefill_ref_test: %d checks, %d failed; worst rel %.2e (bar %.0e)\n", g_checks,
                    g_fail, worst, bar);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}