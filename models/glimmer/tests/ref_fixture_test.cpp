// The Muse Glimmer fixtures as the GL0 kernel tests read them: the goldens load, ref.py matches llama.cpp at
// all 68 seams, the head and the first matmul recompute from the GGUF, the slice's tensor table is the
// source's bytes, and the drafter GGUF reads back.
#include "glimmer/ref/fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace glimmer::ref;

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

static void seam(const Golden& g, const std::string& name, double bar) {
    const Array &a = g.at("llama." + name), &b = g.at("ref." + name);
    CHECK(a.size() == b.size(), "%s: %zu vs %zu elements", name.c_str(), a.size(), b.size());
    if (a.size() != b.size()) return;
    const Diff d = diff(b.f.data(), a.f.data(), a.size());
    CHECK(d.rel() <= bar, "%s: ref vs llama rel %.3g > %.3g", name.c_str(), d.rel(), bar);
}

// x (T, in) times W (out, in) with f64 accumulation: the matmul a GL0 kernel must reproduce
static std::vector<float> mm(const Model& m, const std::string& w, const std::vector<float>& x, size_t T) {
    const auto shape = m.shape(w);            // GGUF order: [in, out]
    const size_t in = shape[0], out = shape[1];
    const std::vector<float> W = m.f32(w);    // numpy order (out, in): W[o * in + k]
    std::vector<float> y(T * out);
    for (size_t r = 0; r < T; ++r)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double)W[o * in + k] * x[r * in + k];
            y[r * out + o] = (float)s;
        }
    return y;
}

// ref.py's rms_norm in ggml-cpu's order: double sum of f32 squares, f32 mean and scale, f32 (x * scale) * w
static void rms_norm(const float* x, const float* w, size_t n, float eps, float* y) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i] * x[i];
    const float mean = (float)(s / (double)n);
    const float scale = 1.0f / std::sqrt((double)mean + (double)eps);
    for (size_t i = 0; i < n; ++i) y[i] = (x[i] * scale) * (w ? w[i] : 1.0f);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    try {
        const double bar = 1e-5;
        const Golden g(fixture("tiny-glimmer.full.gld"));
        const Model m(fixture("tiny-glimmer.gguf"));
        const auto toks = g.tokens();
        const size_t T = toks.size(), E = m.u("muse-glimmer.embedding_length"),
                     V = m.u("muse-glimmer.vocab_size"), nb = m.u("muse-glimmer.block_count"),
                     nh = m.u("muse-glimmer.attention.head_count"), hd = m.u("muse-glimmer.attention.key_length");
        const float eps = (float)m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
        CHECK(T == 40 && E == 128 && V == 256 && nb == 4 && nh == 2 && hd == 64,
              "geometry T=%zu E=%zu V=%zu blocks=%zu heads=%zu head_dim=%zu", T, E, V, nb, nh, hd);

        // every golden seam: ref.py holds llama.cpp at 1e-5 (14 x 4 layers + 2 x the local layers + 6 global)
        int seams = 0;
        const char* per[] = {"attn_norm", "attn_gate_proj", "Qcur_normed", "Kcur_normed", "attn_out",
                             "attn_gate_sig", "attn_gated", "attn_o_proj", "attn_post_norm", "ffn_inp",
                             "ffn_norm", "ffn_out", "ffn_post_norm", "l_out"};
        const auto pat = m.u_array("muse-glimmer.attention.sliding_window_pattern");
        CHECK(pat.size() == nb, "pattern %zu long", pat.size());
        for (size_t il = 0; il < nb; ++il) {
            for (const char* p : per) {
                seam(g, std::string(p) + "-" + std::to_string(il), bar);
                ++seams;
            }
            const std::string s = "-" + std::to_string(il);
            if (pat[il]) {
                seam(g, "Qcur_rope" + s, bar);
                seam(g, "Kcur_rope" + s, bar);
                seams += 2;
            } else {
                CHECK(!g.has("llama.Qcur_rope" + s), "the NoPE layer %zu has a RoPE seam", il);
            }
        }
        for (const char* n : {"embd_norm", "result_norm", "logits_head", "logits_scaled", "result_output",
                              "logits"}) {
            seam(g, n, bar);
            ++seams;
        }
        CHECK(seams == 68, "%d seams", seams);

        // the head from the GGUF: logits_head = output.weight . result_norm
        const Diff dl = diff(mm(m, "output.weight", g.at("llama.result_norm").f, T), g.at("llama.logits_head"));
        CHECK(dl.rel() <= bar, "head from the GGUF rel %.3g", dl.rel());

        // the embedding read: embd_norm = weightless RMS-norm of the token rows
        const auto emb = m.f32("token_embd.weight");
        std::vector<float> x0(T * E);
        for (size_t t = 0; t < T; ++t)
            rms_norm(emb.data() + (size_t)toks[t] * E, nullptr, E, eps, x0.data() + t * E);
        const Diff dn = diff(x0, g.at("llama.embd_norm"));
        CHECK(dn.rel() <= bar, "embd_norm rel %.3g", dn.rel());

        // block 0's Q path from the golden attn_norm: the first matmul a kernel job meets, then the QK-norm
        const size_t qdim = nh * hd;
        const auto q = mm(m, "blk.0.attn_q.weight", g.at("llama.attn_norm-0").f, T);
        const auto qn = m.f32("blk.0.attn_q_norm.weight");
        std::vector<float> qnormed(T * qdim);
        for (size_t t = 0; t < T; ++t)
            for (size_t h = 0; h < nh; ++h)
                rms_norm(q.data() + (t * nh + h) * hd, qn.data(), hd, eps, qnormed.data() + (t * nh + h) * hd);
        const Diff dq = diff(qnormed, g.at("ref.Qcur_normed-0"));
        CHECK(dq.rel() <= bar, "blk.0 attn_q + QK-norm rel %.3g", dq.rel());

        // the slice: every kept tensor is the source's bytes, the dropped blocks are gone
        const Model cut(fixture("tiny-glimmer.slice.gguf"));
        CHECK(cut.u("muse-glimmer.block_count") == 2, "slice block_count %llu",
              (unsigned long long)cut.u("muse-glimmer.block_count"));
        CHECK(cut.gguf().tensors().size() == m.gguf().tensors().size() - 2 * 14, "slice tensor count %zu",
              cut.gguf().tensors().size());
        CHECK(!cut.has("blk.2.attn_norm.weight") && !cut.has("blk.3.ffn_down.weight"), "slice kept a dropped block");
        CHECK(cut.has("token_embd.weight") && cut.has("output.weight") && cut.has("output_norm.weight"),
              "slice dropped the embedding, head or norms");
        const auto cpat = cut.u_array("muse-glimmer.attention.sliding_window_pattern");
        CHECK(cpat.size() == 2 && cpat[0] == 1 && cpat[1] == 1, "slice pattern");
        for (const auto& t : cut.gguf().tensors()) {
            CHECK(m.has(t.name), "%s: not in the source", t.name.c_str());
            if (!m.has(t.name)) continue;
            const auto& s = m.info(t.name);
            CHECK(s.type == t.type && s.shape == t.shape, "%s: table differs", t.name.c_str());
            CHECK(std::memcmp(cut.raw(t.name), m.raw(t.name), cut.raw_bytes(t.name)) == 0, "%s: bytes differ",
                  t.name.c_str());
        }

        // the drafter GGUF reads back (its forward reference is the spec-decode job's)
        const Model df(fixture("tiny-dflash.gguf"));
        CHECK(df.gguf().tensors().size() == 36, "dflash tensor count %zu", df.gguf().tensors().size());
        const auto fc = df.shape("fc.weight");
        CHECK(fc.size() == 2 && fc[0] == 256 && fc[1] == 128, "fc.weight shape");
        CHECK(df.u("dflash.block_size") == 16 && df.u("dflash.conv_kernel_size") == 2 &&
                  df.u("dflash.conv_group_size") == 16 && df.u("dflash.selector_rank") == 64 &&
                  df.u("dflash.selector_top_k") == 10,
              "dflash keys");
        const auto tl = df.u_array("dflash.target_layers");
        CHECK(tl.size() == 2 && tl[0] == 1 && tl[1] == 2, "dflash target_layers");
        CHECK(df.type("blk.0.attn_conv_base") == 0 && df.type("blk.1.ffn_conv_proj.weight") == 0,
              "dflash conv tensor types");

        std::printf("glimmer_ref_test: %d seams, head rel %.2e, embd rel %.2e, q rel %.2e\n", seams, dl.rel(),
                    dn.rel(), dq.rel());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_ref_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}