// The DFlash-2 drafter against the committed goldens (GL0.7): the golden round - the trunk's taps
// (the trunk golden's own l_out records at the drafter's target layers) through context() + block(),
// the final norm against the golden's result_norm, the head's window against result_output, the
// proposed block equal to the golden's, the probabilities against a walk of the golden's lattice -
// and the shared head's TP2 / TP4 split giving the same proposals and probabilities.  The f32 seams
// are held at the 1e-5 bar the goldens carry; the picks and the split's outputs are exact.
//
// The tiny GGUFs are F32, so this runs the f32-activation path - the path ref.py's matmul is the
// reference for.  The drafter's own logit_scale / softcap keys are what llama.cpp's dflash.cpp reads
// (and the tiny file carries neither: scale off, cap off - the head entry's neutral scale is 1.0).
//
// Usage: dflash2_fixture_test  - the fixture dir (GLIMMER_FIXTURE_DIR) holds the tiny GGUFs and the
// goldens the glimmer_fixtures ctest writes.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/kernels/dflash2.hpp"
#include "glimmer/kernels/head.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace glimmer::ref;
using namespace glimmer::kernels;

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

static void seam(const std::vector<float>& got, const float* want, size_t n, const char* name, double bar) {
    const Diff d = diff(got.data(), want, n);
    g_worst = std::fmax(g_worst, d.rel());
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", name, d.rel(), bar);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    try {
        const double bar = 1e-5;
        const Golden G_df(fixture("tiny-dflash.llama.gld"));
        const Golden G_tr(fixture("tiny-glimmer.full.gld"));
        const Model tr(fixture("tiny-glimmer.gguf"));
        const Model df(fixture("tiny-dflash.gguf"));

        // the geometry: the drafter GGUF's metadata, the round's mask from the golden (the tiny vocab
        // has no <mask>, so the driver took it as an argument and recorded what it used)
        DFlash2Geometry g;
        g.n_embd = (int64_t) df.u("dflash.embedding_length");
        g.n_ff = (int64_t) df.u("dflash.feed_forward_length");
        g.n_layer = (int) df.u("dflash.block_count");
        g.q_heads = (int) df.u("dflash.attention.head_count");
        g.kv_heads = (int) df.u("dflash.attention.head_count_kv");
        g.head_dim = (int) df.u("dflash.attention.key_length");
        g.block = (int) df.u("dflash.block_size");
        g.window = (int) df.u("dflash.attention.sliding_window");
        g.conv_kernel = (int) df.u("dflash.conv_kernel_size");
        g.conv_group = (int) df.u("dflash.conv_group_size");
        g.rank = (int) df.u("dflash.selector_rank");
        g.top_k = (int) df.u("dflash.selector_top_k");
        for (auto t : df.u_array("dflash.target_layers")) g.taps.push_back((int) t);
        g.rope_theta = (float) df.f("dflash.rope.freq_base");
        g.eps = (float) df.f("dflash.attention.layer_norm_rms_epsilon");
        g.vocab = (int64_t) tr.u("muse-glimmer.vocab_size");
        const auto& a_mask = G_df.at("dflash.mask");
        const auto& a_causal = G_df.at("dflash.causal");
        g.mask_token = a_mask.i[0];
        g.causal = a_causal.i[0] != 0;
        std::string why;
        CHECK(dflash2_gate_ok(g, why), "the tiny geometry must pass: %s", why.c_str());

        // the golden's round parameters against the file's metadata and the trunk's
        const auto& toks = G_df.at("dflash.tokens").i;
        const int64_t T = (int64_t) toks.size();
        CHECK(std::memcmp(G_df.at("dflash.tokens").i.data(), G_tr.at("tokens").i.data(), (size_t) T * 4) == 0,
              "the drafter's tokens are not the trunk golden's");
        CHECK((int64_t) G_df.at("dflash.block_size").i[0] == g.block, "block_size");
        CHECK((int64_t) G_df.at("dflash.top_k").i[0] == g.top_k, "top_k");
        CHECK((int64_t) G_df.at("dflash.causal").i[0] == (df.gguf().get("dflash.attention.causal")
                                                             ? (int) df.gguf().get("dflash.attention.causal")->num()
                                                             : 0),
              "causal disagrees with the GGUF");
        const auto taps_g = G_df.at("dflash.target_layers").i;
        CHECK(taps_g.size() == g.taps.size() &&
                  std::memcmp(taps_g.data(), g.taps.data(), taps_g.size() * 4) == 0,
              "target_layers disagrees with the GGUF");
        CHECK((int64_t) df.u("dflash.vocab_size") == g.vocab, "the drafter's and the trunk's vocabularies");
        const int64_t pos0 = G_df.at("dflash.pos0").i[0];
        CHECK(pos0 == T, "pos0 %lld vs the trunk's %lld tokens", (long long) pos0, (long long) T);
        const int32_t anchor = G_df.at("dflash.anchor").i[0];
        CHECK(anchor == toks[(size_t) T - 1], "the anchor is not the last committed token");
        CHECK(g.mask_token >= 0 && g.mask_token < g.vocab, "the mask token's range");

        // the weights: the tiny file is F32 throughout, so the conv / selector pieces are already in
        // the library's form (no widening); the matrices are the gemv's F32 path
        const int64_t E = g.n_embd, B = g.block, TK = g.top_k, R = g.rank, L = g.n_layer;
        const int64_t tap_n = (int64_t) g.taps.size() * E;
        DFlash2Weights w;
        w.matrix_type = (int) df.type("fc.weight");
        w.fc = df.raw("fc.weight");
        w.enc_norm = (const float*) df.raw("enc.output_norm.weight");
        w.out_norm = (const float*) df.raw("output_norm.weight");
        for (int64_t l = 0; l < L; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            w.q.push_back(df.raw(b + "attn_q.weight"));
            w.k.push_back(df.raw(b + "attn_k.weight"));
            w.v.push_back(df.raw(b + "attn_v.weight"));
            w.o.push_back(df.raw(b + "attn_output.weight"));
            w.gate.push_back(df.raw(b + "ffn_gate.weight"));
            w.up.push_back(df.raw(b + "ffn_up.weight"));
            w.down.push_back(df.raw(b + "ffn_down.weight"));
            w.attn_norm.push_back((const float*) df.raw(b + "attn_norm.weight"));
            w.ffn_norm.push_back((const float*) df.raw(b + "ffn_norm.weight"));
            w.q_norm.push_back((const float*) df.raw(b + "attn_q_norm.weight"));
            w.k_norm.push_back((const float*) df.raw(b + "attn_k_norm.weight"));
            w.attn_conv_proj.push_back(df.raw(b + "attn_conv_proj.weight"));
            w.ffn_conv_proj.push_back(df.raw(b + "ffn_conv_proj.weight"));
            w.attn_conv_base.push_back((const float*) df.raw(b + "attn_conv_base"));
            w.ffn_conv_base.push_back((const float*) df.raw(b + "ffn_conv_base"));
        }
        w.sel_hidden = (const float*) df.raw("selector_hidden.weight");
        w.pred_cb = (const float*) df.raw("selector_predecessor.weight");
        w.succ_cb = (const float*) df.raw("selector_successor.weight");

        Dflash2 d(g);
        d.bind_weights(w);
        d.bind_target((int) tr.type("token_embd.weight"), tr.raw("token_embd.weight"));

        // the taps: the trunk golden's residual stream entering each target layer (muse-glimmer.cpp
        // registers t_layer_inp[il] = inpL), packed [row][tap][channel] as context() reads them
        std::vector<float> taps((size_t) T * (size_t) tap_n);
        for (int64_t k = 0; k < (int64_t) g.taps.size(); ++k) {
            const int t = g.taps[(size_t) k];
            const Array& src = t == 0 ? G_tr.at("llama.embd_norm")
                                      : G_tr.at("llama.l_out-" + std::to_string(t - 1));
            CHECK(src.size() == (size_t) T * (size_t) E, "tap %d's source shape", (int) k);
            for (int64_t i = 0; i < T; ++i)
                std::memcpy(&taps[(size_t) i * (size_t) tap_n + (size_t) k * (size_t) E],
                            src.f.data() + (size_t) i * (size_t) E, (size_t) E * 4);
        }

        // the round: the context at positions 0 .. T - 1, then the block [anchor, mask * (B - 1)] at
        // the golden's pos0 - no new context rows (the golden's trunk prefilled all T)
        d.reset();
        d.context(taps.data(), T, 0);
        std::vector<float> fn((size_t) B * (size_t) E);
        d.block(nullptr, 0, pos0, anchor, fn.data());
        bool finite = true;
        for (float x : fn) finite = finite && std::isfinite(x);
        CHECK(finite, "the block's final norm has a non-finite entry");
        seam(fn, G_df.at("dflash.result_norm").f.data(), fn.size(), "result_norm", bar);

        // the head: the target's output weight with the drafter's own output transforms - llama.cpp's
        // dflash.cpp applies the scale only when nonzero and the cap only above zero, while the head
        // entry multiplies by the scale unconditionally, so an absent scale is the neutral 1.0
        const auto* vls = df.gguf().get("dflash.logit_scale");
        const auto* vcap = df.gguf().get("dflash.final_logit_softcapping");
        const float dscale = vls ? (float) vls->num() : 0.0f;
        const float dcap = vcap ? (float) vcap->num() : 0.0f;
        DFlash2Head hd;
        hd.type = (int) tr.type("output.weight");
        hd.w = tr.raw("output.weight");
        hd.vocab = g.vocab;
        hd.width = 1;
        hd.logit_scale = dscale != 0.0f ? dscale : 1.0f;
        hd.softcap = dcap;
        std::vector<float> win((size_t) (B - 1) * (size_t) hd.width * (size_t) g.vocab);
        hd.win = win.data();

        std::vector<int32_t> drafts((size_t) B - 1), split_drafts((size_t) B - 1);
        std::vector<float> probs((size_t) B - 1), split_probs((size_t) B - 1);
        d.select(fn.data(), anchor, hd, drafts.data(), probs.data());

        // the window against the golden's head output over the mask rows (rows 1 .. B - 1)
        std::vector<float> want_out((size_t) (B - 1) * (size_t) g.vocab);
        for (int64_t r = 0; r < B - 1; ++r)
            std::memcpy(&want_out[(size_t) r * (size_t) g.vocab],
                        G_df.at("dflash.result_output").f.data() + (size_t) (r + 1) * (size_t) g.vocab,
                        (size_t) g.vocab * 4);
        seam(win, want_out.data(), win.size(), "result_output", bar);

        // the proposed block equal to the golden's, token for token
        const auto& want_drafts = G_df.at("dflash.proposals").i;
        CHECK(want_drafts.size() == drafts.size(), "the golden's proposals' length");
        bool eq = true;
        for (size_t i = 0; i < drafts.size(); ++i) eq = eq && drafts[i] == want_drafts[i];
        CHECK(eq, "the proposed block differs from the golden's");

        // the probabilities against a walk of the golden's lattice: row i + 1 packs the candidates
        // (top_k ids) then the score matrix flattened candidate-fastest (index = pred * top_k + cand);
        // the walk reads the predecessor column, takes the first max, and the pick's softmax over the
        // row's scores is the probability.  The library's scores accumulate in double against the
        // graph's f32, so this is held loose - the picks themselves are exact.
        const auto& lat = G_df.at("dflash.lattice");
        CHECK(lat.size() == (size_t) B * (size_t) E, "the lattice's shape");
        std::vector<double> probs_ref((size_t) B - 1);
        int32_t prev_idx = 0;
        for (int64_t i = 0; i < B - 1; ++i) {
            const float* row = lat.f.data() + (size_t) (i + 1) * (size_t) E;
            double col[512];
            CHECK(TK <= 512, "the top_k's range");
            double best = -INFINITY;
            int32_t pick = 0;
            for (int64_t c = 0; c < TK; ++c) {
                col[c] = row[(size_t) TK + (size_t) prev_idx * (size_t) TK + (size_t) c];
                if (col[c] > best) { best = col[c]; pick = (int32_t) c; }
            }
            CHECK((int32_t) row[pick] == want_drafts[i], "the lattice's walk picks a different token at %d",
                  (int) i);
            double z = 0.0;
            for (int64_t c = 0; c < TK; ++c) z += std::exp(col[c] - best);
            probs_ref[(size_t) i] = 1.0 / z;
            prev_idx = pick;
        }
        for (size_t i = 0; i < probs.size(); ++i)
            CHECK(std::fabs((double) probs[i] - probs_ref[i]) <= 1e-4,
                  "probs[%d]: %.6g vs the lattice's walk %.6g", (int) i, probs[i], probs_ref[i]);

        // the shared head's TP split: each member's rows into the one window, then the top-k and the
        // walk over the merged rows - the picks and the probabilities equal the unsplit's exactly
        // (the epilogue is element-wise, so a shard's logits are the unsplit head's on those rows)
        const int64_t V = g.vocab;
        const std::size_t wr = weight_bytes(hd.type, E, 1);
        const float* rows = fn.data() + E;   // the block's mask rows 1 .. B - 1
        for (int nsh : {2, 4}) {
            std::vector<float> swin(win.size());
            for (int s = 0; s < nsh; ++s) {
                const int64_t off = V * s / nsh, len = V * (s + 1) / nsh - off;
                head(hd.type, (const uint8_t*) hd.w + (std::size_t) off * wr, rows, swin.data(), E, V,
                     B - 1, hd.width, off, len, hd.logit_scale, hd.softcap, nullptr);
            }
            std::vector<float> svals((size_t) (B - 1) * (size_t) TK);
            std::vector<int32_t> stoks((size_t) (B - 1) * (size_t) TK);
            df2_topk(swin.data(), (int64_t) hd.width * V, V, B - 1, TK, svals.data(), stoks.data(), nullptr);
            std::vector<float> hp((size_t) (B - 1) * (size_t) R);
            gemv(kF32, w.sel_hidden, rows, hp.data(), E, R, B - 1, nullptr);
            df2_select(hp.data(), svals.data(), stoks.data(), w.pred_cb, w.succ_cb, R, TK, V, B - 1,
                       anchor, split_drafts.data(), split_probs.data(), nullptr);
            bool seq = true;
            for (size_t i = 0; i < split_drafts.size(); ++i)
                seq = seq && split_drafts[i] == drafts[i] && split_probs[i] == probs[i];
            CHECK(seq, "the %d-way split's head does not give the same proposals", nsh);
        }

        std::printf("glimmer_dflash2_fixture_test: %s, worst rel %.3g\n", "tiny-dflash.llama.gld", g_worst);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_dflash2_fixture_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}