// The linear layers against the committed goldens: every seam this job owns, on the tiny model and on the
// 2-block slice, at the 1e-5 bar the goldens are held to.
//
// GL0.4-shared: this runs the SHARED library (maya::kernels, include/saguaro/kernels/glimmer_linear.hpp) -
// the five shared rows moved to src/kernels/ + include/saguaro/kernels/ and the family links them.
//
// The tiny GGUFs are F32, so this runs the f32-activation path (gemv) - the path ref.py's matmul is the
// reference for, and the one a golden can actually pin.  The attention core between attn_norm and
// attn_o_proj is GL0.3a's, so attn_o_proj is fed the golden's own attn_gated and everything after it is
// this library's.  The q8_1 path is checked separately, against the f32 path, at the format's own error.
//
// Usage: linear_fixture_test [model.gguf] [golden.gld]  - the defaults are the committed tiny fixtures.
// Passing the real Q4_K slice and its goldens runs the quantised weights through the same entries; the
// library dequantises them, so no fixture change is needed for that.
#include "glimmer/ref/fixture.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace glimmer::ref;
using namespace maya::kernels;

static int g_fail = 0, g_checks = 0;
static double g_worst = 0.0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

static void seam(const Golden& g, const std::vector<float>& got, const std::string& name, double bar) {
    if (!g.has("llama." + name)) {
        CHECK(false, "%s: no golden record", name.c_str());
        return;
    }
    const Array& a = g.at("llama." + name);
    if (got.size() != a.size()) {
        CHECK(false, "%s: %zu values vs the golden's %zu", name.c_str(), got.size(), a.size());
        return;
    }
    const Diff d = diff(got, a);
    g_worst = std::fmax(g_worst, d.rel());
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", name.c_str(), d.rel(), bar);
}

// A weight tensor as the library takes it: the raw GGUF bytes and the type id, no decode here.
struct W {
    const uint8_t* p;
    int type;
    int64_t n_in, n_out;
};

static W tw(const Model& m, const std::string& name) {
    const auto s = m.shape(name);
    return {m.raw(name), (int) m.type(name), (int64_t) s[0], (int64_t) s[1]};
}

// One projection.  quant false is the f32-activation path a golden can pin; quant true is the q8_1
// activation path the real run uses, whose output carries the format's own error on top of the kernel's.
static std::vector<float> proj(const W& w, const float* x, int64_t rows, bool quant) {
    std::vector<float> y((size_t) rows * (size_t) w.n_out);
    if (!quant) {
        gemv(w.type, w.p, x, y.data(), w.n_in, w.n_out, rows, nullptr);
        return y;
    }
    std::vector<uint8_t> xq(q8_1_bytes(w.n_in, rows));
    quantize_q8_1(x, xq.data(), w.n_in, rows, nullptr);
    gemv_q(w.type, w.p, xq.data(), y.data(), w.n_in, w.n_out, rows, nullptr);
    return y;
}

// The library's run of one layer's linear path, checking every seam it owns against the goldens.
static void run(const Model& m, const Golden& g, const std::vector<int32_t>& toks, int64_t layers,
                double bar, bool quant) {
    const int64_t T = (int64_t) toks.size();
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t FF = (int64_t) m.u("muse-glimmer.feed_forward_length");
    const float eps = (float) m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
    const float post_eps = 1e-8f;  // muse-glimmer.cpp's fixed post_norm_eps

    std::vector<float> x((size_t) T * (size_t) E);
    embd_norm((int) m.type("token_embd.weight"), m.raw("token_embd.weight"), toks.data(), eps, E, T,
              x.data(), nullptr);
    seam(g, x, "embd_norm", bar);

    std::vector<float> preq((size_t) T * q8_1_row_bytes(E));
    for (int64_t il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const std::string sfx = "-" + std::to_string(il);
        const std::vector<float> xin = x;

        std::vector<float> cur((size_t) T * (size_t) E);
        const std::vector<float> attn_norm_w = m.f32(p + "attn_norm.weight");
        rms_norm(x.data(), attn_norm_w.data(), eps, E, T, cur.data(), nullptr);
        seam(g, cur, "attn_norm" + sfx, bar);

        seam(g, proj(tw(m, p + "attn_gate.weight"), cur.data(), T, quant), "attn_gate_proj" + sfx, bar);

        // the attention core is GL0.3a's: feed the golden's own gated output and continue from there
        const std::vector<float> gated = g.at("llama.attn_gated" + sfx).f;
        const std::vector<float> y = proj(tw(m, p + "attn_output.weight"), gated.data(), T, quant);
        seam(g, y, "attn_o_proj" + sfx, bar);

        std::vector<float> pa((size_t) T * (size_t) E);
        const std::vector<float> post_attn_w = m.f32(p + "post_attention_norm.weight");
        rms_norm(y.data(), post_attn_w.data(), post_eps, E, T, pa.data(), nullptr);
        seam(g, pa, "attn_post_norm" + sfx, bar);

        // the attention-side sandwich: post-norm, residual, the next pre-norm, quantised
        // the attention-side sandwich: the post-norm, the residual, and the FFN's own pre-norm
        std::vector<float> res((size_t) T * (size_t) E), pn((size_t) T * (size_t) E);
        const std::vector<float> ffn_norm_w = m.f32(p + "ffn_norm.weight");
        sandwich(y.data(), xin.data(), post_attn_w.data(), ffn_norm_w.data(), post_eps, eps, res.data(),
                 pn.data(), preq.data(), E, T, nullptr);
        seam(g, res, "ffn_inp" + sfx, bar);
        seam(g, pn, "ffn_norm" + sfx, bar);

        const std::vector<float> up = proj(tw(m, p + "ffn_up.weight"), pn.data(), T, quant);
        const std::vector<float> gt = proj(tw(m, p + "ffn_gate.weight"), pn.data(), T, quant);
        std::vector<float> act((size_t) T * (size_t) FF);
        swiglu(gt.data(), up.data(), act.data(), nullptr, FF, T, nullptr);
        const std::vector<float> down = proj(tw(m, p + "ffn_down.weight"), act.data(), T, quant);
        seam(g, down, "ffn_out" + sfx, bar);

        std::vector<float> pf((size_t) T * (size_t) E);
        const std::vector<float> post_ffw_w = m.f32(p + "post_ffw_norm.weight");
        rms_norm(down.data(), post_ffw_w.data(), post_eps, E, T, pf.data(), nullptr);
        seam(g, pf, "ffn_post_norm" + sfx, bar);

        // l_out = post-norm + the FFN's input, through the sandwich's residual half
        std::vector<float> lout((size_t) T * (size_t) E), discard((size_t) T * (size_t) E);
        sandwich(down.data(), res.data(), post_ffw_w.data(), nullptr, post_eps, eps,
                 lout.data(), discard.data(), nullptr, E, T, nullptr);
        seam(g, lout, "l_out" + sfx, bar);
        x = lout;
    }
}

int main(int argc, char** argv) {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    std::string model_path = fixture("tiny-glimmer.gguf");
    std::string gold_path = fixture("tiny-glimmer.full.gld");
    if (argc >= 2) model_path = argv[1];
    if (argc >= 3) gold_path = argv[2];
    try {
        const double bar = 1e-5;
        const Golden g(gold_path);
        const Model m(model_path);
        const auto toks = g.tokens();
        const int64_t nb = (int64_t) m.u("muse-glimmer.block_count");
        run(m, g, toks, nb, bar, false);
        std::printf("glimmer_linear_fixture_test: %s, %lld layers, worst rel %.3g\n", model_path.c_str(),
                    (long long) nb, g_worst);

        // the same seams through the q8_1 activation path.  The bar here is the FORMAT's error, not a
        // correctness one: q8_1 keeps about seven bits per value, so this pass is expected to sit well
        // above 1e-5, and what it proves is that the quantised path lands near the golden at all.
        g_worst = 0.0;
        run(m, g, toks, nb, 0.1, true);
        std::printf("glimmer_linear_fixture_test: q8_1 activations, worst rel %.3g (bar 0.1)\n", g_worst);

        // the committed 2-block slice: the same goldens, the layers it keeps
        if (argc < 2) {
            g_worst = 0.0;
            const Model cut(fixture("tiny-glimmer.slice.gguf"));
            const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
            CHECK(cnb == 2, "slice block_count %lld", (long long) cnb);
            run(cut, g, toks, cnb, bar, false);
            std::printf("glimmer_linear_fixture_test: %s, %lld layers, worst rel %.3g\n",
                        "tiny-glimmer.slice.gguf", (long long) cnb, g_worst);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_linear_fixture_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
