// models/nemochonk/tests/mtp_parity_test.cpp - the NemoChonk MTP head library (mtp/mtp.hpp, mtp/mtp.cpp) against
// llama.cpp 3ea58b12's own MTP seams on the tiny fixtures, and against the reference rule past them.
//
// The whole MTP block 7 is run from its two inputs - the next tokens' embedding rows and the trunk's result_norm
// rows (both from the goldens) - through mtp_step, and every seam the MTP block's goldens carry is checked in
// both layouts: eh_proj (mtp_x), the DSA projections, the indexer's scores / picks / margin (the picks by the
// near-tie rule against llama.cpp, exact against ref.py), the attention output (kqv), the output projection,
// the MoE seams, h_nextn and the logits.  No GPU.
#include "nemochonk/mtp/mtp.hpp"
#include "nemochonk/tests/mtp_fixture.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::mtp;
using namespace nemochonk::ref;
using nemochonk::mtp::test::AllWeights;
using nemochonk::mtp::test::bundle_all;
using nemochonk::mtp::test::tiny_moe_params;
using nemochonk::mtp::test::tiny_shapes;
using nemochonk::dsa::pick_flips;
using nemochonk::dsa::PickSeam;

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

static void seam(const std::vector<float>& got, const Array& want, double bar, const char* what) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    const Diff d = diff(got, want);
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", what, d.rel(), bar);
}
static void ids_seam(const std::vector<int32_t>& got, const Array& want, const char* what) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    for (size_t i = 0; i < got.size(); ++i)
        CHECK(got[i] == want.i[i], "%s: element %zu %d != %d", what, i, got[i], want.i[i]);
}

static void layout(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size(), Tm = T - 1;
    const Shapes s = tiny_shapes(m);
    CHECK(s.dim == 128 && s.heads == 4 && s.head_dim == 64 && s.indexer.heads == 4 && s.indexer.dim == 32 &&
              s.indexer.topk == 8 && T == 40,
          "%s: geometry dim=%lld nh=%lld hd=%lld ih=%d idim=%d topk=%d T=%zu", lay.c_str(), (long long) s.dim,
          (long long) s.heads, (long long) s.head_dim, s.indexer.heads, s.indexer.dim, s.indexer.topk, T);

    const nemochonk::moe::LayerParams mp = tiny_moe_params(m);
    CHECK(mp.dim == 128 && mp.experts == 16 && mp.top_k == 4 && mp.latent == 64 && mp.ffn == 96,
          "%s: moe geometry dim=%u experts=%u top_k=%u latent=%u ffn=%u", lay.c_str(), mp.dim, mp.experts,
          mp.top_k, mp.latent, mp.ffn);

    AllWeights a;
    bundle_all(m, mp, a);

    // the step's two inputs: the next tokens' embedding rows and the trunk's result_norm rows
    const std::vector<float> embd = g.at("ref.embd").f;            // (T, dim)
    const std::vector<float> rn = g.at("ref.result_norm").f;       // (T, dim)
    std::vector<float> emb(Tm * s.dim), h(Tm * s.dim);
    for (size_t t = 0; t < Tm; ++t) {
        std::memcpy(emb.data() + t * s.dim, embd.data() + (t + 1) * s.dim, s.dim * sizeof(float));
        std::memcpy(h.data() + t * s.dim, rn.data() + t * s.dim, s.dim * sizeof(float));
    }

    State st;
    Result R;
    mtp_step(s, a.w, emb.data(), h.data(), (int64_t) Tm, st, R);
    CHECK(st.n == (int64_t) Tm, "%s: the state grew to %lld, expected %zu", lay.c_str(), (long long) st.n, Tm);

    // eh_proj and the DSA projections
    seam(R.x, g.at("ref.mtp.mtp_x"), bar, "mtp_x vs ref");
    seam(R.q, g.at("ref.mtp.dsa_q-7"), bar, "dsa_q vs ref");
    seam(R.k, g.at("ref.mtp.dsa_k-7"), bar, "dsa_k vs ref");
    seam(R.v, g.at("ref.mtp.dsa_v-7"), bar, "dsa_v vs ref");
    seam(R.iq, g.at("ref.mtp.idx_q-7"), bar, "idx_q vs ref");
    seam(R.ik, g.at("ref.mtp.idx_k-7"), bar, "idx_k vs ref");
    seam(R.iw, g.at("ref.mtp.idx_w-7"), bar, "idx_w vs ref");

    // the indexer's scores: ref.py tight, llama.cpp by the layout's bar
    seam(R.score, g.at("ref.mtp.idx_score-7"), bar, "idx_score vs ref");
    seam(R.score, g.at("llama.mtp.indexer_score-7"), bar, "idx_score vs llama");

    // the picks: exact against ref.py, by the near-tie rule against llama.cpp
    ids_seam(R.picks, g.at("ref.mtp.idx_topk-7"), "idx_topk vs ref");
    const int64_t n = (int64_t) Tm;
    std::vector<int> valid(Tm);
    for (size_t t = 0; t < Tm; ++t) valid[t] = (int) (t + 1);   // n0 = 0: row t sees t + 1 positions
    const PickSeam ps = pick_flips(R.picks.data(), g.at("llama.mtp.indexer_top_k-7").i.data(), (int) Tm,
                                   s.indexer.topk, R.score.data(), g.at("llama.mtp.indexer_score-7").f.data(), n,
                                   valid.data());
    CHECK(ps.bad == 0, "%s: %d unexplained indexer pick flips vs llama.cpp (%d flips)", lay.c_str(), ps.bad,
          ps.flips);
    seam(R.margin, g.at("ref.mtp.idx_margin-7"), bar, "idx_margin vs ref");

    // the attention output and the output projection
    seam(R.kqv, g.at("ref.mtp.kqv-7"), bar, "kqv vs ref");
    seam(R.kqv, g.at("llama.mtp.kqv_out-7"), bar, "kqv vs llama");
    seam(R.mixer, g.at("ref.mtp.mixer_out-7"), bar, "mixer_out vs ref");

    // the MoE seams (N0.7's library, run through the step)
    seam(R.moe.probs, g.at("ref.mtp.moe_probs-7"), bar, "mtp probs vs ref");
    seam(R.moe.probs, g.at("llama.mtp.ffn_moe_probs-7"), bar, "mtp probs vs llama");
    seam(R.moe.sel, g.at("ref.mtp.moe_sel-7"), bar, "mtp scores vs ref");
    ids_seam(R.moe.ids, g.at("ref.mtp.moe_ids_own-7"), "mtp ids vs ref own");
    ids_seam(R.moe.ids, g.at("llama.mtp.ffn_moe_topk-7"), "mtp ids vs llama topk");
    seam(R.moe.weights, g.at("ref.mtp.moe_w-7"), bar, "mtp weights vs ref");
    seam(R.moe.weights, g.at("llama.mtp.ffn_moe_weights-7"), bar, "mtp weights vs llama");
    seam(R.moe.latent, g.at("ref.mtp.moe_latent-7"), bar, "mtp latent vs ref");
    seam(R.moe.routed, g.at("ref.mtp.moe_routed-7"), bar, "mtp routed vs ref");
    seam(R.moe.shared, g.at("ref.mtp.moe_shared-7"), bar, "mtp shared vs ref");
    seam(R.moe.y, g.at("ref.mtp.ffn_out-7"), bar, "mtp ffn_out vs ref");

    // the shared head norm and the logits
    seam(R.mh, g.at("ref.mtp.h_nextn"), bar, "h_nextn vs ref");
    seam(R.mh, g.at("llama.mtp.h_nextn"), bar, "h_nextn vs llama");
    seam(R.mh, g.at("ref.mtp.result_norm"), bar, "result_norm vs ref");
    seam(R.mh, g.at("llama.mtp.result_norm"), bar, "result_norm vs llama");
    seam(R.logits, g.at("ref.mtp.logits"), bar, "logits vs ref");
    seam(R.logits, g.at("llama.mtp.logits"), bar, "logits vs llama");

    std::printf("%s blk.7 (mtp): the whole step ok - mtp_x, DSA, indexer (%d flips, 0 unexplained), kqv, MoE, "
                "h_nextn, logits; worst rel under %.0e\n",
                lay.c_str(), ps.flips, bar);
}

int main() {
    try {
        layout("f32", 1e-5);
        layout("mx", 1e-2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_mtp_parity_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}