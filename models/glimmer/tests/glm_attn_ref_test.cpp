// GL0.3a's golden-parity test: the CPU reference against gl0-1's goldens on the tiny model - every seam
// this job's kernels own, per layer, at the manifest's 1e-5 bar: the QK-norm (Qcur_normed / Kcur_normed,
// driven from the GGUF's own projections of the golden attn_norm, gl0-1's ref_fixture_test's first-matmul
// pattern), the RoPE (Qcur_rope / Kcur_rope on the local layers, ref.py's incremental f32 theta at the
// tiny model's freq_base_swa), the decode (attn_out, appended golden K / projected V through the ring -
// local layers - and the host-tier + VRAM-window global store, layer 3, split at 20 so both spans are
// read), the gate (attn_gate_sig / attn_gated), and the fused step end to end (raw projections in, the
// three golden seams out).  The real 5-layer slice's goldens are the manager's check (PLAN's "the slice":
// the slice + its goldens live outside this worktree and the Q4_K dequantizer has not landed - gl0-1's
// REPORT says so); this test is the tiny model's half of that line.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/kernels/glm_attn.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace glimmer::ref;
using namespace glimmer::kernels;
using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvView;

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

// x (T, in) times W (out, in) with f64 accumulation - gl0-1's ref_fixture_test's mm, the projections the
// golden test drives the kernels with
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

        std::vector<int64_t> pos(T);
        for (size_t t = 0; t < T; ++t) pos[t] = (int64_t) t;
        std::vector<int64_t> pos1{0};
        const GlmAttnShapes s{1, (int64_t) nh, (int64_t) nhkv, (int64_t) hd};
        const int64_t qdim = (int64_t) (nh * hd), kdim = (int64_t) (nhkv * hd);

        double worst_norm = 0, worst_rope = 0, worst_decode = 0, worst_sig = 0, worst_gated = 0, worst_fused = 0;
        for (size_t ll = 0; ll < nb; ++ll) {
            const std::string L = "-" + std::to_string(ll);
            const std::string pre = "blk." + std::to_string(ll) + ".";
            const auto attn_norm = g.at("llama.attn_norm" + L);
            const auto q_raw = mm(m, pre + "attn_q.weight", attn_norm.f.data(), T, E);
            const auto k_raw = mm(m, pre + "attn_k.weight", attn_norm.f.data(), T, E);
            const auto v_raw = mm(m, pre + "attn_v.weight", attn_norm.f.data(), T, E);
            const auto gate = g.at("llama.attn_gate_proj" + L);
            const auto qnw = m.f32(pre + "attn_q_norm.weight");
            const auto knw = m.f32(pre + "attn_k_norm.weight");

            // ---- the QK-norm seam (the shared kernel, ggml-cpu's order) ----
            std::vector<float> qn(T * qdim), kn(T * kdim);
            maya::kernels::glimmer_qk_rms_norm(q_raw.data(), qnw.data(), qn.data(), (int64_t) (T * nh),
                                               (int64_t) hd, eps, nullptr);
            maya::kernels::glimmer_qk_rms_norm(k_raw.data(), knw.data(), kn.data(), (int64_t) (T * nhkv),
                                               (int64_t) hd, eps, nullptr);
            const double dn = std::fmax(diff(qn, g.at("llama.Qcur_normed" + L)).rel(),
                                        diff(kn, g.at("llama.Kcur_normed" + L)).rel());
            CHECK(dn <= bar, "layer %zu: QK-norm rel %.3g > %.3g", ll, dn, bar);
            worst_norm = std::fmax(worst_norm, dn);

            // ---- the RoPE seam (the local layers; ref.py's incremental f32 theta) ----
            std::vector<float> qr = qn, kr = kn;
            if (pat[ll]) {
                glm_rope_step(qr.data(), pos.data(), (int64_t) T, (int64_t) nh, (int64_t) hd, freq_base,
                                  nullptr);
                glm_rope_step(kr.data(), pos.data(), (int64_t) T, (int64_t) nhkv, (int64_t) hd, freq_base,
                                  nullptr);
                const double dr = std::fmax(diff(qr, g.at("llama.Qcur_rope" + L)).rel(),
                                            diff(kr, g.at("llama.Kcur_rope" + L)).rel());
                CHECK(dr <= bar, "layer %zu: RoPE rel %.3g > %.3g", ll, dr, bar);
                worst_rope = std::fmax(worst_rope, dr);
            } else {
                CHECK(!g.has("llama.Qcur_rope" + L), "the NoPE layer %zu has a RoPE seam", ll);
            }

            // ---- the gate seam (the shared kernel, golden inputs: attn_out and the gate projection) ----
            const auto attn_gold = g.at("llama.attn_out" + L);
            std::vector<float> sig(T * E), gated(T * E);
            maya::kernels::glimmer_out_gate(attn_gold.f.data(), gate.f.data(), sig.data(), gated.data(),
                                            (int64_t) (T * E), nullptr);
            const double ds = diff(sig, g.at("llama.attn_gate_sig" + L)).rel();
            const double dg = diff(gated, g.at("llama.attn_gated" + L)).rel();
            CHECK(ds <= bar && dg <= bar, "layer %zu: gate sig rel %.3g / gated rel %.3g > %.3g", ll, ds, dg,
                  bar);
            worst_sig = std::fmax(worst_sig, ds);
            worst_gated = std::fmax(worst_gated, dg);

            // ---- the decode seam on its own: golden K (roped on the local layers) appended through the
            // store, golden Q, the F32 format - the store's placement is what varies, not the arithmetic ----
            const std::vector<float>& kq = pat[ll] ? kr : kn;   // the store's K: roped (local) / normed (global)
            const std::vector<float>& qq = pat[ll] ? qr : qn;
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
            std::vector<float> k1(kdim), v1(kdim), out1((size_t) qdim);
            std::vector<GlmKvView> views(1);
            std::vector<float> partials((size_t) maya::kernels::glimmer_attn_partials_elems(1, nhkv, 1, s.gqa(),
                                                                                            (int64_t) hd));
            double worst_dec = 0;
            for (size_t t = 0; t < T; ++t) {
                pos1[0] = (int64_t) t;
                for (int64_t d = 0; d < kdim; ++d) {
                    k1[d] = kq[t * kdim + d];
                    v1[d] = v_raw[t * kdim + d];
                }
                if (pat[ll]) {
                    glm_ring_append(k1.data(), v1.data(), rings.data(), pos1.data(), s, nullptr, nullptr,
                                    nullptr);
                    views[0] = glm_ring_view(rings[0], s, (int64_t) t, 0);
                } else {
                    glm_global_append(k1.data(), v1.data(), globals.data(), pos1.data(), s, nullptr, nullptr,
                                      nullptr);
                    globals[0].n = (int64_t) t + 1;
                    views[0] = glm_global_view(globals[0], s, 0);
                }
                maya::kernels::glimmer_attn_decode_splitk(views.data(), qq.data() + t * qdim, out1.data(), s,
                                                          maya::kernels::kGlmKvF32, 1, partials.data(),
                                                          nullptr);
                worst_dec = std::fmax(worst_dec, diff(out1.data(), attn_gold.f.data() + t * qdim, qdim).rel());
            }
            CHECK(worst_dec <= bar, "layer %zu: decode rel %.3g > %.3g", ll, worst_dec, bar);
            worst_decode = std::fmax(worst_decode, worst_dec);

            // ---- the fused step end to end: raw projections in, the three golden seams out ----
            store_bufs.clear();
            rings.clear();
            globals.clear();
            if (pat[ll]) {
                rings.emplace_back();
                rings[0].k = fresh((size_t) 2064 * nhkv * hd);
                rings[0].v = fresh((size_t) 2064 * nhkv * hd);
                rings[0].capacity = 2064;
                rings[0].window = window;
                rings[0].fmt = maya::kernels::kGlmKvF32;
            } else {
                globals.emplace_back();
                globals[0].host_k = fresh((size_t) 20 * nhkv * hd);
                globals[0].host_v = fresh((size_t) 20 * nhkv * hd);
                globals[0].vram_k = fresh((size_t) 20 * nhkv * hd);
                globals[0].vram_v = fresh((size_t) 20 * nhkv * hd);
                globals[0].host_cap = 20;
                globals[0].vram_cap = 20;
                globals[0].split = 20;
                globals[0].n = 0;
                globals[0].fmt = maya::kernels::kGlmKvF32;
            }
            std::vector<float> q_normed((size_t) qdim), k_normed((size_t) kdim);
            std::vector<GlmKvView> fviews(1), fviews_host(1);
            std::vector<GlmAppendPlan> plan(1), plan_host(1);
            std::vector<float> fpartials((size_t) maya::kernels::glimmer_attn_partials_elems(
                                1, nhkv, 8, s.gqa(), (int64_t) hd));
            GlmStepBufs bufs;
            bufs.q_normed = q_normed.data();
            bufs.k_normed = k_normed.data();
            bufs.views = fviews.data();
            bufs.views_host = fviews_host.data();
            bufs.plan = plan.data();
            bufs.plan_host = plan_host.data();
            bufs.partials = fpartials.data();
            std::vector<float> a1((size_t) qdim), g1((size_t) qdim), sg1((size_t) qdim);
            double worst_f = 0;
            for (size_t t = 0; t < T; ++t) {
                pos1[0] = (int64_t) t;
                glm_attn_decode_step(q_raw.data() + t * qdim, k_raw.data() + t * kdim,
                                     v_raw.data() + t * kdim, gate.f.data() + t * E, qnw.data(), knw.data(),
                                     pos1.data(), pat[ll] != 0, freq_base, eps,
                                     pat[ll] ? rings.data() : nullptr,
                                     pat[ll] ? nullptr : globals.data(), s, maya::kernels::kGlmKvF32, 0, bufs,
                                     a1.data(), g1.data(), sg1.data(), nullptr);
                worst_f = std::fmax(worst_f, std::fmax(
                    diff(a1.data(), attn_gold.f.data() + t * qdim, qdim).rel(),
                    std::fmax(diff(g1.data(), g.at("llama.attn_gated" + L).f.data() + t * E, E).rel(),
                              diff(sg1.data(), g.at("llama.attn_gate_sig" + L).f.data() + t * E, E).rel())));
            }
            CHECK(worst_f <= bar, "layer %zu: the fused step's worst seam rel %.3g > %.3g", ll, worst_f, bar);
            worst_fused = std::fmax(worst_fused, worst_f);
        }

        std::printf("glm_attn_ref_test: %d checks, %d failed; worst rel - norm %.2e, rope %.2e, decode %.2e, "
                    "sig %.2e, gated %.2e, fused %.2e (bar %.0e)\n",
                    g_checks, g_fail, worst_norm, worst_rope, worst_decode, worst_sig, worst_gated, worst_fused,
                    bar);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}