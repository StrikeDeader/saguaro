// The NemoChonk fixtures as the N0 kernel tests read them: goldens load, ref.py matches llama.cpp, the GGUF
// views decode to the values the goldens were computed from, and both name maps hold the same bytes.
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::ref;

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

static void seam(const Golden& g, const std::string& llama, const std::string& ref, double bar) {
    const Array &a = g.at("llama." + llama), &b = g.at("ref." + ref);
    CHECK(a.size() == b.size(), "%s: %zu vs %zu elements", llama.c_str(), a.size(), b.size());
    if (a.size() != b.size()) return;
    const Diff d = diff(b.f.data(), a.f.data(), a.size());
    CHECK(d.rel() <= bar, "%s: ref vs llama rel %.3g > %.3g", llama.c_str(), d.rel(), bar);
}

// x (T, in) times W (out, in) with W's activation rounding: llama.cpp's mul_mat on the CPU
static std::vector<float> mm(const Model& m, const std::string& w, const std::vector<float>& x, size_t T) {
    const auto shape = m.shape(w);
    const size_t in = shape[0], out = shape[1];
    const std::vector<float> W = m.f32(w);
    std::vector<float> xr(x);
    const uint32_t t = m.type(w);
    if (t == 30)
        for (auto& v : xr) v = round_bf16(v);
    else if (t == 8 || t == 39)
        round_q8_0(x.data(), xr.data(), xr.size());
    std::vector<float> y(T * out);
    for (size_t r = 0; r < T; ++r)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double)W[o * in + k] * xr[r * in + k];
            y[r * out + o] = (float)s;
        }
    return y;
}

static void layout(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size(), E = m.u("nemochonk.embedding_length"), V = m.u("nemochonk.vocab_size");
    const size_t nb = m.u("nemochonk.block_count");
    CHECK(T == 40 && E == 128 && V == 256 && nb == 8, "%s: geometry T=%zu E=%zu V=%zu blocks=%zu", lay.c_str(), T,
          E, V, nb);

    seam(g, "logits", "logits", bar);
    seam(g, "h_nextn", "result_norm", bar);
    for (size_t il = 0; il + 1 < nb; ++il) {
        seam(g, "attn_norm-" + std::to_string(il), "attn_norm-" + std::to_string(il), bar);
        seam(g, "l_out-" + std::to_string(il), "l_out-" + std::to_string(il), bar);
    }
    seam(g, "mtp.logits", "mtp.logits", bar);
    for (const char* n : {"ref.gdp_state-0", "ref.gdp_conv_state-0", "ref.idx_topk-2", "ref.idx_margin-2",
                          "ref.moe_ids-3", "ref.kqv-5", "ref.mtp.h_nextn", "llama.logits_ub1", "llama.logits_ub7",
                          "llama.new_state-3", "llama.indexer_score-5"})
        CHECK(g.has(n), "%s: missing record %s", lay.c_str(), n);

    // the head from the GGUF: logits = output . result_norm
    const Array& h = g.at("llama.h_nextn");
    const auto logits = mm(m, "output.weight", h.f, T);
    const Diff dl = diff(logits, g.at("llama.logits"));
    CHECK(dl.rel() <= bar, "%s: head from the GGUF rel %.3g", lay.c_str(), dl.rel());

    // block 0's read: three equal streams, sigmoid-folded read weights, RMSNorm
    const auto emb = m.f32("token_embd.weight"), rw = m.f32("blk.0.hc_attn_read.weight"),
               nw = m.f32("blk.0.attn_norm.weight");
    const double eps = m.f("nemochonk.attention.layer_norm_rms_epsilon");
    std::vector<float> x0(T * E);
    const double ws = (double)rw[0] + rw[1] + rw[2];
    for (size_t t = 0; t < T; ++t) {
        double ss = 0;
        for (size_t e = 0; e < E; ++e) {
            const double v = (double)emb[(size_t)toks[t] * E + e] * ws;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / E + eps);
        for (size_t e = 0; e < E; ++e) x0[t * E + e] = (float)((double)emb[(size_t)toks[t] * E + e] * ws * inv * nw[e]);
    }
    const Diff dn = diff(x0, g.at("llama.attn_norm-0"));
    CHECK(dn.rel() <= 1e-5, "%s: block 0 read rel %.3g", lay.c_str(), dn.rel());

    // the GDP q projection of block 0 from the golden attn_norm (the first matmul a kernel job meets)
    const auto qkv = mm(m, "blk.0.attn_q.weight", g.at("llama.attn_norm-0").f, T);
    const Array& want = g.at("ref.gdp_qkv-0");
    const size_t hd = m.shape("blk.0.attn_q.weight")[1], C = want.dim(1);
    double worst = 0, scale = 0;
    for (size_t t = 0; t < T; ++t)
        for (size_t c = 0; c < hd; ++c) {
            worst = std::fmax(worst, std::fabs((double)qkv[t * hd + c] - want.f[t * C + c]));
            scale = std::fmax(scale, std::fabs((double)want.f[t * C + c]));
        }
    CHECK(worst / scale <= bar, "%s: blk.0 attn_q rel %.3g", lay.c_str(), worst / scale);
    std::printf("%s: logits ref-vs-llama ok, head rel %.2e, read rel %.2e\n", lay.c_str(), dl.rel(), dn.rel());
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        layout("f32", 1e-5);
        layout("mx", 1e-2);

        // one set of values behind both layouts: BF16 and MXFP4 decode to the F32 file's numbers exactly
        const Model f(fixture("tiny-f32.blk.gguf")), x(fixture("tiny-mx.blk.gguf")), o(fixture("tiny-mx.orig.gguf"));
        for (const char* n : {"blk.0.attn_q.weight", "blk.2.ffn_up_exps.weight", "blk.5.ffn_down_exps.weight",
                              "blk.7.nextn.eh_proj.weight", "output.weight"}) {
            const auto a = f.f32(n), b = x.f32(n);
            CHECK(a == b, "%s: mx layout does not decode to the f32 layout's values", n);
        }
        CHECK(x.type("blk.2.ffn_up_exps.weight") == 39 && x.type("blk.0.attn_q.weight") == 30 &&
                  x.type("blk.0.ssm_conv1d.weight") == 0,
              "mx layout types");
        const auto e3 = x.f32("blk.2.ffn_up_exps.weight", 3), all = x.f32("blk.2.ffn_up_exps.weight");
        CHECK(std::equal(e3.begin(), e3.end(), all.begin() + 3 * e3.size()), "expert slice");

        // release names: same tensor count, same bytes; blocks map to the release's sublayers (M- M *E ME ...)
        CHECK(o.gguf().tensors().size() == x.gguf().tensors().size(), "orig tensor count");
        const std::pair<const char*, const char*> pairs[] = {
            {"blk.0.attn_q.weight", "layers.0.attention.wq.weight"},
            {"blk.0.ffn_up.weight", "layers.1.ffn.ffn.w1.weight"},
            {"blk.1.ssm_conv1d.weight", "layers.2.attention.conv1d.weight"},
            {"blk.2.indexer.attn_k.weight", "layers.3.attention.indexer.wk.weight"},
            {"blk.2.ffn_up_exps.weight", "layers.4.experts.w1.weight"},
            {"blk.2.hc_moe_read.weight", "layers.4.shortcut_moe_reader.read_logit"},
            {"blk.3.ssm_a.weight", "layers.5.attention.decay.A_log"},
            {"blk.6.ffn_down.weight", "layers.11.ffn.ffn.w2.weight"},
            {"blk.7.nextn.eh_proj.weight", "mtp_linear.weight"},
            {"blk.7.indexer.proj.weight", "mtp_layers.0.attention.indexer.weights_proj.weight"},
            {"hc_head_read.weight", "wide_residual_readout.read_logit"},
            {"token_embd.weight", "tok_embeddings.weight"},
        };
        for (auto& [b, n] : pairs) {
            const bool ok = o.has(n) && o.raw_bytes(n) == x.raw_bytes(b) &&
                            std::memcmp(o.raw(n), x.raw(b), x.raw_bytes(b)) == 0;
            CHECK(ok, "%s -> %s: not the same bytes", b, n);
        }

        // the activation rounding helpers against values ggml produces
        CHECK(round_bf16(1.00390625f) == 1.0f && round_bf16(1.01171875f) == 1.015625f, "bf16 ties to even");
        CHECK(e8m0_half(127) == 0.5f && e8m0_half(128) == 1.0f && e8m0_half(1) == std::ldexp(1.0f, -127), "e8m0");
        float q[32], qy[32];
        for (int i = 0; i < 32; ++i) q[i] = (float)(i - 16) * 0.37f;
        round_q8_0(q, qy, 32);
        const float dh = f16_to_f32(f32_to_f16(5.92f / 127.0f));
        CHECK(qy[0] == -127 * dh && qy[16] == 0 && qy[17] == std::roundf(0.37f * (127.0f / 5.92f)) * dh, "q8_0 round");
        float t[32] = {127.0f, 14.5f, -14.5f, 15.5f}, ty[32];       // amax 127: x * id = x, the .5 ties go to even
        round_q8_0(t, ty, 32);
        CHECK(ty[1] == 14 && ty[2] == -14 && ty[3] == 16 && ty[4] == 0, "q8_0 ties to even");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_ref_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
