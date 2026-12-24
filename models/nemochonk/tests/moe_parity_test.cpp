// The N0.7 / N0.7b MoE library against the tiny goldens (ctest `nemochonk_moe_parity`): every MoE seam of trunk blocks
// 2/3/5 and of the MTP block 7 - router (probs, scores, picks, weights, margin), the latent path, the experts,
// the shared expert and the block's ffn_out - in both layouts, the Q2_K expert variant's and the unsloth
// UD-IQ2_XXS / UD-IQ3_XXS expert types' (IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS) known answers and matmuls,
// plus the encodings' cross-checks against nemochonk/ref and the router's tie / bias-space / clamp rules and
// the wiring on a synthetic F32 layer.  No GPU.
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_tune.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::moe;
using namespace nemochonk::ref;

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

static LayerParams tiny_params(const Model& m) {
    LayerParams p;
    p.dim = (uint32_t)m.u("nemochonk.embedding_length");
    p.experts = (uint32_t)m.u("nemochonk.expert_count");
    p.top_k = (uint32_t)m.u("nemochonk.expert_used_count");
    p.latent = (uint32_t)m.u("nemochonk.moe_latent_size");
    p.routed_scale = (float)m.f("nemochonk.expert_weights_scale");
    p.renorm = m.u("nemochonk.expert_weights_norm") != 0;
    p.eps = (float)m.f("nemochonk.attention.layer_norm_rms_epsilon");
    p.clamp = 16.0f;   // params.json's squared_relu_tanh_clamp_scale: not a GGUF key (the loader sources it)
    const auto& md = m.gguf().metadata();
    const auto it = md.find("nemochonk.router_bias_space");
    CHECK(it != md.end() && it->second.s == "score", "router_bias_space is not \"score\"");
    p.bias_in_score_space = it != md.end() && it->second.s == "score";
    return p;
}
static uint32_t block_ffn(const Model& m, int il) {
    maya::MetaValue v;
    if (!m.gguf().get_full("nemochonk.expert_feed_forward_length", v)) return 0;
    return il < (int)v.items.size() ? (uint32_t)v.items[il].u : 0;
}

struct Weights {
    Layer L;
    std::vector<float> bias, norm;   // L.bias / L.routed_norm point into these
};
static Weights bundle(const Model& m, int il, const LayerParams& p) {
    Weights w;
    w.L.p = p;
    const std::string pre = "blk." + std::to_string(il) + ".";
    auto set = [&](const char* n) {
        const std::string full = pre + n;
        const uint32_t t = m.type(full);
        CHECK(type_supported(t), "%s: unsupported ggml type %u", full.c_str(), t);
        return std::make_pair(t, m.raw(full));
    };
    std::tie(w.L.t_gate, w.L.gate) = set("ffn_gate_inp.weight");
    std::tie(w.L.t_lat_down, w.L.lat_down) = set("ffn_latent_down.weight");
    std::tie(w.L.t_lat_up, w.L.lat_up) = set("ffn_latent_up.weight");
    std::tie(w.L.t_sh_up, w.L.sh_up) = set("ffn_up_shexp.weight");
    std::tie(w.L.t_sh_down, w.L.sh_down) = set("ffn_down_shexp.weight");
    std::tie(w.L.t_up, w.L.up) = set("ffn_up_exps.weight");
    std::tie(w.L.t_down, w.L.down) = set("ffn_down_exps.weight");
    w.bias = m.f32(pre + "exp_probs_b.bias");
    w.norm = m.f32(pre + "ffn_routed_norm.weight");
    w.L.bias = w.bias.data();
    w.L.routed_norm = w.norm.data();
    return w;
}

static void layout_moe(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();
    LayerParams p = tiny_params(m);
    CHECK(T == 40 && p.dim == 128 && p.experts == 16 && p.top_k == 4 && p.latent == 64,
          "%s: geometry T=%zu dim=%zu experts=%zu top_k=%zu latent=%zu", lay.c_str(), T, (size_t)p.dim,
          (size_t)p.experts, (size_t)p.top_k, (size_t)p.latent);
    p.ffn = block_ffn(m, 2);
    CHECK(p.ffn == 96, "%s: ffn %zu", lay.c_str(), (size_t)p.ffn);

    for (int il : {2, 3, 5}) {
        const std::string N = std::to_string(il);
        const Array &xa = g.at("ref.ffn_inp-" + N), &ra = g.at("ref.shortcut-" + N);
        CHECK(xa.dims[0] == T && xa.dims[1] == p.dim && ra.dims[0] == T && ra.dims[1] == p.dim,
              "%s blk.%d: input shapes", lay.c_str(), il);
        Weights w = bundle(m, il, p);
        MoeResult R;
        moe_forward(w.L, xa.f.data(), ra.f.data(), T, R);

        seam(R.logits, g.at("ref.moe_logits-" + N), bar, ("blk." + N + " logits vs ref").c_str());
        seam(R.probs, g.at("ref.moe_probs-" + N), bar, ("blk." + N + " probs vs ref").c_str());
        seam(R.probs, g.at("llama.ffn_moe_probs-" + N), bar, ("blk." + N + " probs vs llama").c_str());
        seam(R.sel, g.at("ref.moe_sel-" + N), bar, ("blk." + N + " scores vs ref").c_str());
        seam(R.margin, g.at("ref.moe_margin-" + N), bar, ("blk." + N + " margin vs ref").c_str());
        ids_seam(R.ids, g.at("ref.moe_ids_own-" + N), ("blk." + N + " ids vs ref own").c_str());
        ids_seam(R.ids, g.at("llama.ffn_moe_topk-" + N), ("blk." + N + " ids vs llama topk").c_str());
        seam(R.weights, g.at("ref.moe_w-" + N), bar, ("blk." + N + " weights vs ref").c_str());
        seam(R.weights, g.at("llama.ffn_moe_weights-" + N), bar, ("blk." + N + " weights vs llama").c_str());
        seam(R.latent, g.at("ref.moe_latent-" + N), bar, ("blk." + N + " latent vs ref").c_str());
        seam(R.routed, g.at("ref.moe_routed-" + N), bar, ("blk." + N + " routed vs ref").c_str());
        seam(R.shared, g.at("ref.moe_shared-" + N), bar, ("blk." + N + " shared vs ref").c_str());
        seam(R.y, g.at("ref.ffn_out-" + N), bar, ("blk." + N + " ffn_out vs ref").c_str());
        std::printf("%s blk.%d: router + experts + shared ok (picks exact vs llama)\n", lay.c_str(), il);
    }

    // the MTP block 7: its ffn input is rebuilt from the goldens (mtp_x, the DSA output, the two norms),
    // routed from mtp_x through ffn_pre_exp_norm - ref.py's mtp() on the record values
    const size_t Tm = T - 1;
    const Array &mx = g.at("ref.mtp.mtp_x"), &mo = g.at("ref.mtp.mixer_out-7");
    CHECK(mx.dims[0] == Tm && mx.dims[1] == p.dim && mo.dims[0] == Tm && mo.dims[1] == p.dim,
          "%s: mtp input shapes", lay.c_str());
    Weights w = bundle(m, 7, p);
    std::vector<float> resid(Tm * p.dim), cur(Tm * p.dim), routed(Tm * p.dim);
    for (size_t i = 0; i < resid.size(); ++i) resid[i] = mx.f[i] + mo.f[i];
    const std::vector<float> fn = m.f32("blk.7.ffn_norm.weight"), pn = m.f32("blk.7.ffn_pre_exp_norm.weight");
    for (size_t t = 0; t < Tm; ++t) {
        rms_norm(resid.data() + t * p.dim, cur.data() + t * p.dim, fn.data(), p.dim, p.eps);
        rms_norm(mx.f.data() + t * p.dim, routed.data() + t * p.dim, pn.data(), p.dim, p.eps);
    }
    MoeResult R;
    moe_forward(w.L, cur.data(), routed.data(), Tm, R);
    seam(R.probs, g.at("ref.mtp.moe_probs-7"), bar, "mtp probs vs ref");
    seam(R.probs, g.at("llama.mtp.ffn_moe_probs-7"), bar, "mtp probs vs llama");
    seam(R.sel, g.at("ref.mtp.moe_sel-7"), bar, "mtp scores vs ref");
    ids_seam(R.ids, g.at("ref.mtp.moe_ids_own-7"), "mtp ids vs ref own");
    ids_seam(R.ids, g.at("llama.mtp.ffn_moe_topk-7"), "mtp ids vs llama topk");
    seam(R.weights, g.at("ref.mtp.moe_w-7"), bar, "mtp weights vs ref");
    seam(R.weights, g.at("llama.mtp.ffn_moe_weights-7"), bar, "mtp weights vs llama");
    seam(R.latent, g.at("ref.mtp.moe_latent-7"), bar, "mtp latent vs ref");
    seam(R.routed, g.at("ref.mtp.moe_routed-7"), bar, "mtp routed vs ref");
    seam(R.shared, g.at("ref.mtp.moe_shared-7"), bar, "mtp shared vs ref");
    seam(R.y, g.at("ref.mtp.ffn_out-7"), bar, "mtp ffn_out vs ref");
    std::printf("%s blk.7 (mtp): router + experts + shared ok (picks exact vs llama)\n", lay.c_str());
}

// ---- the synthetic checks
static void encodings() {
    // row_bytes against ggml's own block sizes
    CHECK(nemochonk::moe::row_bytes(kTypeMXFP4, 256) == 256 / 32 * sizeof(block_mxfp4), "mxfp4 row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeQ8_0, 256) == 256 / 32 * sizeof(block_q8_0), "q8_0 row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ3_S, 256) == sizeof(block_iq3_s), "iq3_s row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ2_XXS, 256) == sizeof(block_iq2_xxs), "iq2_xxs row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ2_XS, 256) == sizeof(block_iq2_xs), "iq2_xs row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ2_S, 256) == sizeof(block_iq2_s), "iq2_s row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ3_XXS, 256) == sizeof(block_iq3_xxs), "iq3_xxs row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ1_S, 256) == sizeof(block_iq1_s), "iq1_s row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeQ3_K, 256) == sizeof(block_q3_K), "q3_k row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ4_XS, 256) == sizeof(block_iq4_xs), "iq4_xs row bytes");
    CHECK(nemochonk::moe::type_supported(kTypeQ3_K) && nemochonk::moe::type_supported(kTypeIQ4_XS),
          "q3_k / iq4_xs type supported");
    CHECK(nemochonk::moe::row_bytes(kTypeBF16, 7) == 14 && nemochonk::moe::row_bytes(kTypeF32, 7) == 28,
          "bf16 / f32 row bytes");

    // the encodings against nemochonk/ref's, on values and on the ties ggml-cpu's rounding cares about
    uint32_t s = 12345;
    auto rnd = [&s]() {
        s = s * 1664525u + 1013904223u;
        return (float)((int)(s >> 8) % 2001) / 500.0f - 2.0f;
    };
    std::vector<float> x(32 * 64), y1(32 * 64), y2(32 * 64);
    for (auto& v : x) v = rnd();
    nemochonk::moe::round_q8_0(x.data(), y1.data(), x.size());
    ::nemochonk::ref::round_q8_0(x.data(), y2.data(), x.size());
    CHECK(y1 == y2, "round_q8_0 vs ref");
    std::vector<int8_t> c(x.size());
    std::vector<float> d(x.size() / 32);
    q8_0_quant(x.data(), x.size(), c.data(), d.data());
    std::vector<float> back(x.size());
    for (size_t i = 0; i < x.size(); ++i) back[i] = (float)c[i] * d[i / 32];
    CHECK(back == y1, "q8_0_quant codes x scale == round_q8_0");
    std::vector<int8_t> c2(x.size());
    std::vector<float> d2(x.size() / 32);
    q8_0_quant(y1.data(), y1.size(), c2.data(), d2.data());
    CHECK(c2 == c && d2 == d, "q8_0_quant idempotent");
    float t[32] = {127.0f, 14.5f, -14.5f, 15.5f}, ty[32];
    nemochonk::moe::round_q8_0(t, ty, 32);
    CHECK(ty[1] == 14 && ty[2] == -14 && ty[3] == 16 && ty[4] == 0, "q8_0 ties to even");
    float tiny[32];
    for (int i = 0; i < 32; ++i) tiny[i] = (i ? 1.0f : -1.0f) * 1e-30f;
    nemochonk::moe::round_q8_0(tiny, ty, 32);
    bool all_zero = true;
    for (int i = 0; i < 32; ++i) all_zero &= ty[i] == 0.0f;
    CHECK(all_zero, "tiny-amax block zeroes");
    for (int i = 0; i < 4096; ++i) {
        const float f = (float)i * 0.017f - 30.0f;
        CHECK(nemochonk::moe::round_bf16(f) == ::nemochonk::ref::round_bf16(f), "round_bf16 vs ref");
        CHECK(nemochonk::moe::f16_to_f32(nemochonk::moe::f32_to_f16(f)) == ::nemochonk::ref::f16_to_f32(::nemochonk::ref::f32_to_f16(f)),
              "f16 vs ref");
    }
    for (int i = 0; i < 256; ++i) CHECK(nemochonk::moe::e8m0_half((uint8_t)i) == ::nemochonk::ref::e8m0_half((uint8_t)i), "e8m0");

    // relu2_clamp: zero below, the clamp's square above, monotone between
    float z = 0;
    relu2_one(-3.0f, &z, 16.0f);
    CHECK(z == 0.0f, "relu2 negative");
    relu2_one(0.0f, &z, 16.0f);
    CHECK(z == 0.0f, "relu2 zero");
    relu2_one(1e9f, &z, 16.0f);
    CHECK(z == 256.0f, "relu2 clamped");
    float prev = -1.0f;
    for (int i = 0; i <= 200; ++i) {
        relu2_one((float)i * 0.2f, &z, 16.0f);
        CHECK(z >= prev, "relu2 monotone");
        prev = z;
    }
    CHECK(prev <= 256.0f, "relu2 bounded");
}

// a naive f64 matmul, the test's own view of ref.py's mm on F32 weights
static std::vector<float> naive_mm(const float* W, size_t out, size_t in, const float* x, size_t T) {
    std::vector<float> y(T * out);
    for (size_t t = 0; t < T; ++t)
        for (size_t o = 0; o < out; ++o) {
            double acc = 0;
            for (size_t k = 0; k < in; ++k) acc += (double)W[o * in + k] * x[t * in + k];
            y[t * out + o] = (float)acc;
        }
    return y;
}

static void router_rules() {
    // ties: equal scores to the lower index, ids ascending (ref.py's topk_set)
    const float scores[6] = {1.0f, 2.0f, 2.0f, 3.0f, 2.0f, 3.0f};
    int32_t ids[3];
    topk_row(scores, 6, 3, ids);
    CHECK(ids[0] == 1 && ids[1] == 3 && ids[2] == 5, "topk ties: %d %d %d", ids[0], ids[1], ids[2]);

    {
        const float nn[4] = {NAN, NAN, NAN, NAN};
        int32_t nid[3];
        topk_row(nn, 4, 3, nid);
        CHECK(nid[0] == 0 && nid[1] == 1 && nid[2] == 2, "all-NaN topk: %d %d %d", nid[0], nid[1], nid[2]);
        const float ni[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t iid[3];
        topk_row(ni, 4, 3, iid);
        CHECK(iid[0] == 0 && iid[1] == 1 && iid[2] == 2, "all--inf topk: %d %d %d", iid[0], iid[1], iid[2]);
        const float mix[4] = {NAN, 2.0f, -INFINITY, 1.0f};
        int32_t mid[2];
        topk_row(mix, 4, 2, mid);
        CHECK(mid[0] == 1 && mid[1] == 3, "mixed topk: %d %d", mid[0], mid[1]);
    }

    // the route weights: the f64 sum divided in f32, scaled; a zero row clamps at 2^-14
    const float probs[4] = {0.4f, 0.2f, 0.0f, 0.0f};
    const int32_t pids[2] = {0, 1}, zids[2] = {2, 3};
    float w[2];
    route_weights(probs, pids, w, 2, 3.16f, true);
    double s = (double)probs[0] + (double)probs[1];
    const float sf = (float)s;
    CHECK(w[0] == 0.4f / sf * 3.16f && w[1] == 0.2f / sf * 3.16f, "route weights: %g %g", w[0], w[1]);
    route_weights(probs, zids, w, 2, 3.16f, true);
    CHECK(w[0] == 0.0f && w[1] == 0.0f, "route weights zero row");
    const float tp[4] = {1e-6f, 1e-6f, 0, 0};
    route_weights(tp, pids, w, 2, 1.0f, true);
    CHECK(w[0] == 1e-6f / 6.103515625e-5f, "renorm clamp: %g", w[0]);
    route_weights(probs, pids, w, 2, 3.16f, false);
    CHECK(w[0] == 0.4f * 3.16f && w[1] == 0.2f * 3.16f, "route weights renorm off: %g %g", w[0], w[1]);

    // a whole layer on hand-built F32 weights: the two bias spaces, the sigmoid, the weights, and the wiring
    // (logits / latent / shared / y) against the test's own naive matmuls
    LayerParams p;
    p.dim = 32; p.latent = 32; p.ffn = 32; p.experts = 4; p.top_k = 2; p.routed_scale = 3.16f; p.renorm = true;
    p.clamp = 16.0f; p.eps = 1e-5f; p.bias_in_score_space = true;
    std::vector<float> gate(4 * 32), lat_down(32 * 32), lat_up(32 * 32), sh_up(32 * 32), sh_down(32 * 32),
        up(4 * 32 * 32), down(4 * 32 * 32), bias(4), norm(32, 1.0f), x(2 * 32), routed(2 * 32);
    uint32_t st = 777;
    auto rndw = [&st]() {
        st = st * 1103515245u + 12345u;
        return 0.02f * (float)((int)((st >> 16) % 2001) - 1000) / 1000.0f;
    };
    for (auto& v : gate) v = rndw();
    for (auto& v : lat_down) v = rndw();
    for (auto& v : lat_up) v = rndw();
    for (auto& v : sh_up) v = rndw();
    for (auto& v : sh_down) v = rndw();
    for (auto& v : up) v = rndw();
    for (auto& v : down) v = rndw();
    for (int e = 0; e < 4; ++e) bias[e] = 0.1f * (float)e;
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.05f * (float)((int)i % 7 - 3);
    routed = x;

    Weights wg;
    wg.bias = bias;
    wg.norm = norm;
    wg.L.p = p;
    wg.L.t_gate = wg.L.t_lat_down = wg.L.t_lat_up = wg.L.t_sh_up = wg.L.t_sh_down = kTypeF32;
    wg.L.t_up = wg.L.t_down = kTypeF32;
    wg.L.gate = (const uint8_t*)gate.data();
    wg.L.lat_down = (const uint8_t*)lat_down.data();
    wg.L.lat_up = (const uint8_t*)lat_up.data();
    wg.L.sh_up = (const uint8_t*)sh_up.data();
    wg.L.sh_down = (const uint8_t*)sh_down.data();
    wg.L.up = (const uint8_t*)up.data();
    wg.L.down = (const uint8_t*)down.data();
    wg.L.bias = bias.data();
    wg.L.routed_norm = norm.data();

    MoeResult R;
    moe_forward(wg.L, x.data(), routed.data(), 2, R);
    const auto lg = naive_mm(gate.data(), 4, 32, routed.data(), 2);
    CHECK(R.logits == lg, "logits vs naive mm");
    bool probs_ok = true;
    for (size_t i = 0; i < R.probs.size(); ++i) probs_ok &= R.probs[i] == sigmoid_f32(R.logits[i]);
    CHECK(probs_ok, "probs == sigmoid(logits)");
    bool sel_ok = true;
    for (size_t t = 0; t < 2; ++t)
        for (size_t e = 0; e < 4; ++e) sel_ok &= R.sel[t * 4 + e] == R.probs[t * 4 + e] + bias[e];
    CHECK(sel_ok, "score-space scores == probs + bias");
    for (size_t t = 0; t < 2; ++t)
        for (size_t j = 0; j < 2; ++j) {
            double ws = (double)R.probs[t * 4 + (size_t)R.ids[t * 2 + j]];
            ws += (double)R.probs[t * 4 + (size_t)R.ids[t * 2 + (1 - j)]];
            const float sf2 = (float)ws;
            CHECK(R.weights[t * 2 + j] == R.probs[t * 4 + (size_t)R.ids[t * 2 + j]] / sf2 * 3.16f,
                  "weights row %zu pick %zu", t, j);
        }
    CHECK(R.latent == naive_mm(lat_down.data(), 32, 32, routed.data(), 2), "latent vs naive mm");
    std::vector<float> si(2 * 32, 0.0f);
    relu2_clamp(naive_mm(sh_up.data(), 32, 32, x.data(), 2).data(), si.data(), si.size(), 16.0f);
    CHECK(R.shared == naive_mm(sh_down.data(), 32, 32, si.data(), 2), "shared vs naive mm (reads x)");
    CHECK(R.y == std::vector<float>([&]() {
              const auto ly = naive_mm(lat_up.data(), 32, 32, R.routed.data(), 2);
              std::vector<float> y(2 * 32);
              for (size_t i = 0; i < y.size(); ++i) y[i] = R.shared[i] + ly[i];
              return y;
          }()),
          "y == shared + latent_up . routed");

    // the logit space: the bias adds to the logits instead
    p.bias_in_score_space = false;
    wg.L.p = p;
    MoeResult R2;
    moe_forward(wg.L, x.data(), routed.data(), 2, R2);
    bool sel2_ok = true;
    for (size_t t = 0; t < 2; ++t)
        for (size_t e = 0; e < 4; ++e) sel2_ok &= R2.sel[t * 4 + e] == R2.logits[t * 4 + e] + bias[e];
    CHECK(sel2_ok, "logit-space scores == logits + bias");
    CHECK(R2.probs == R.probs && R2.latent == R.latent, "the bias space moves the picks, not the path");
}

// ---- Q2_K: the manager amendment's (12-19) small-file expert variant (bit parity with ggml's own rows is
// nemochonk_moe_ggml_test).  The known-answer block's decode was generated in Python from the formula
// verified bit-exact against a loop-for-loop transcription of the pinned llama.cpp's dequantize_row_q2_K
// (scratch/q2k_formula_check.py); with d = 0.25 and dmin = 0.125 every value is exact in f32.
static const uint8_t kQ2kBlk[84] = {
    109, 238, 222, 160, 84, 148, 160, 91, 139, 21, 27, 9, 48, 57, 189, 217, 138, 64, 113, 155, 222, 123, 94,
    16, 111, 236, 73, 88, 98, 62, 136, 179, 22, 150, 69, 234, 81, 154, 59, 84, 234, 114, 128, 154, 199, 152,
    147, 104, 61, 235, 160, 68, 29, 135, 132, 6, 152, 242, 76, 40, 153, 48, 111, 110, 181, 59, 50, 131, 234,
    224, 135, 128, 201, 247, 79, 247, 82, 35, 2, 18, 0, 52, 0, 48};
static const float kQ2kDec[16] = {5.75,  -0.75, 9.0,   5.25,  5.25,  -1.75, 5.375, -1.625,
                                  -1.25, -0.625, 2.125, 1.75, 7.25,  0.0,   -0.375, -1.625};
static const int kQ2kDecPos[16] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 191, 192, 255};

// random Q2_K rows: random codes / scales, small finite f16 d / dmin
template <class RB, class RF>
static void fill_q2k(uint8_t* raw, size_t blocks, RB& rb, RF& rnd) {
    for (size_t i = 0; i < blocks * 84; ++i) raw[i] = rb();
    for (size_t i = 0; i < blocks * 84; i += 84) {
        const uint16_t d16 = nemochonk::moe::f32_to_f16(rnd()), m16 = nemochonk::moe::f32_to_f16(rnd());
        raw[i + 80] = (uint8_t)(d16 & 0xff);
        raw[i + 81] = (uint8_t)(d16 >> 8);
        raw[i + 82] = (uint8_t)(m16 & 0xff);
        raw[i + 83] = (uint8_t)(m16 >> 8);
    }
}

// a minimal GGUF v3 (no metadata) of the given tensors, 32-byte aligned - the per-tensor types the loader reads
template <class T> static void put(std::vector<uint8_t>& b, T v) {
    const size_t n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> shape;   // GGUF order
    uint32_t type;
    std::vector<uint8_t> data;
};
static std::string write_gguf(const std::string& path, const std::vector<GgufTensor>& ts) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, 0);
    uint64_t off = 0;
    for (const auto& t : ts) {
        put<uint64_t>(b, t.name.size());
        b.insert(b.end(), t.name.begin(), t.name.end());
        put<uint32_t>(b, (uint32_t)t.shape.size());
        for (const uint64_t d : t.shape) put<uint64_t>(b, d);
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    for (const auto& t : ts) {
        b.insert(b.end(), t.data.begin(), t.data.end());
        b.resize((b.size() + 31) / 32 * 32, 0);
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return path;
}

static void q2k() {
    CHECK(nemochonk::moe::row_bytes(kTypeQ2_K, 512) == 2 * sizeof(block_q2_K), "q2_k row bytes");
    CHECK(type_supported(kTypeQ2_K), "q2_k type supported");

    // the known answers: the decode, on the block repeated twice
    std::vector<uint8_t> row(168);
    std::memcpy(row.data(), kQ2kBlk, 84);
    std::memcpy(row.data() + 84, kQ2kBlk, 84);
    std::vector<float> dec(512);
    decode_row(kTypeQ2_K, row.data(), 512, dec.data());
    for (int i = 0; i < 16; ++i)
        CHECK(dec[kQ2kDecPos[i]] == kQ2kDec[i] && dec[256 + kQ2kDecPos[i]] == kQ2kDec[i], "q2_k decode[%d]: %g != %g",
              kQ2kDecPos[i], (double)dec[kQ2kDecPos[i]], (double)kQ2kDec[i]);

    // the Q8_K activation rule: the first largest |x| sets the sign of d, codes stay in [-127, 127], ties to
    // even, an all-zero block zeroes
    CHECK(act_q8_K(kTypeQ2_K) && act_q8_K(kTypeIQ3_S) && !act_q8_K(kTypeMXFP4) && !act_q8_K(kTypeQ8_0),
          "q8_K activation types");
    std::vector<float> qx(512, 0.0f), qy(512);
    std::vector<int8_t> qc(512);
    float qd[2];
    qx[3] = 127.0f;   // iscale = -1: the codes are -x exactly
    qx[7] = -127.0f;
    qx[9] = 0.5f;     // ties to even -> 0
    qx[10] = 1.5f;    // ties to even -> -2
    q8_K_quant(qx.data(), 512, qc.data(), qd);
    CHECK(qd[0] == -1.0f && qc[3] == -127 && qc[7] == 127, "q8_K: the first max sets d's sign");
    CHECK(qc[9] == 0 && qc[10] == -2, "q8_K: ties to even (%d %d)", qc[9], qc[10]);
    CHECK(qd[1] == 0.0f && std::all_of(qc.begin() + 256, qc.end(), [](int8_t c) { return c == 0; }),
          "q8_K: an all-zero block zeroes");
    nemochonk::moe::round_q8_K(qx.data(), qy.data(), 512);
    CHECK(qy[3] == 127.0f && qy[7] == -127.0f && qy[10] == 2.0f, "q8_K: codes x d round-trip");

    // the matmuls against a naive f64 view of the decoded weights and the Q8_K-rounded activations on a
    // random Q2_K row set (the f32 block steps stay far under the bar)
    uint32_t st = 4242;
    auto rb = [&st]() {
        st = st * 1664525u + 1013904223u;
        return (uint8_t)(st >> 24);
    };
    auto rnd = [&st]() {
        st = st * 1664525u + 1013904223u;
        return 0.25f * ((float)((int)(st >> 8) % 2001) / 500.0f - 2.0f);
    };
    const size_t in = 512, R = 4, rb_row = nemochonk::moe::row_bytes(kTypeQ2_K, in);
    std::vector<uint8_t> wraw(R * rb_row);
    fill_q2k(wraw.data(), R * in / 256, rb, rnd);
    std::vector<float> w(R * in);
    for (size_t r = 0; r < R; ++r) decode_row(kTypeQ2_K, wraw.data() + r * rb_row, in, w.data() + r * in);
    auto naive = [&](const std::vector<float>& xin, bool relu) {
        std::vector<float> xr(in), out(R);
        nemochonk::moe::round_q8_K(xin.data(), xr.data(), in);
        for (size_t o = 0; o < R; ++o) {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double)xr[k] * (double)w[o * in + k];
            if (relu) relu2_one((float)s, out.data() + o, 16.0f);
            else out[o] = (float)s;
        }
        return out;
    };
    std::vector<float> x(in), y(R);
    for (size_t i = 0; i < in; ++i) x[i] = 4.0f * rnd();
    dense_mm(kTypeQ2_K, wraw.data(), in, R, x.data(), y.data(), 1);
    const auto yref = naive(x, false);
    const Diff dm = diff(y.data(), yref.data(), R);
    CHECK(dm.rel() <= 1e-5, "q2_k dense_mm vs naive f64: rel %.3g", dm.rel());
    std::vector<float> a(R);
    expert_up(kTypeQ2_K, wraw.data(), in, R, x.data(), a.data(), 16.0f);
    const auto aref = naive(x, true);
    const Diff du = diff(a.data(), aref.data(), R);
    CHECK(du.rel() <= 1e-5, "q2_k expert_up vs naive f64: rel %.3g", du.rel());
    std::vector<float> slot(R);
    expert_down(kTypeQ2_K, wraw.data(), in, R, x.data(), slot.data());
    CHECK(slot == y, "q2_k expert_down == dense_mm (one rule for every matmul)");

    // the guards: Q2_K needs its contraction a multiple of 256, on the CPU core and the device's mirrors
    LayerParams gp;
    gp.dim = 32; gp.latent = 64; gp.ffn = 32; gp.experts = 2; gp.top_k = 1; gp.clamp = 16.0f; gp.eps = 1e-5f;
    Layer gl;
    gl.p = gp;
    gl.t_up = kTypeQ2_K;
    bool threw = false;
    try {
        MoeResult Rg;
        moe_forward(gl, nullptr, nullptr, 1, Rg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "q2_k guard: lat 64 with Q2_K up throws");
    Layer gl2;
    gl2.p = gp;
    gl2.t_down = kTypeQ2_K;
    threw = false;
    try {
        MoeResult Rg;
        moe_forward(gl2, nullptr, nullptr, 1, Rg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "q2_k guard: ffn 32 with Q2_K down throws");

    // a whole layer with Q2_K experts (contractions 256) runs: the guards admit it and every seam is finite
    LayerParams p;
    p.dim = 256; p.latent = 256; p.ffn = 256; p.experts = 4; p.top_k = 2; p.routed_scale = 3.16f; p.renorm = true;
    p.clamp = 16.0f; p.eps = 1e-5f; p.bias_in_score_space = true;
    const size_t T = 2, ne = 4, dim = 256, lat = 256, fexp = 256;
    std::vector<float> gate(ne * dim), lat_down(lat * dim), lat_up(dim * lat), sh_up(fexp * dim),
        sh_down(dim * fexp), bias(ne), norm(lat, 1.0f), xx(T * dim), routed(T * dim);
    for (auto& q : gate) q = rnd();
    for (auto& q : lat_down) q = rnd();
    for (auto& q : lat_up) q = rnd();
    for (auto& q : sh_up) q = rnd();
    for (auto& q : sh_down) q = rnd();
    for (auto& q : bias) q = 0.1f * rnd();
    for (auto& q : xx) q = rnd();
    routed = xx;
    const size_t up_e = nemochonk::moe::row_bytes(kTypeQ2_K, fexp * lat), dn_e = nemochonk::moe::row_bytes(kTypeQ2_K, lat * fexp);
    std::vector<uint8_t> up(ne * up_e), down(ne * dn_e);
    fill_q2k(up.data(), up.size() / 84, rb, rnd);
    fill_q2k(down.data(), down.size() / 84, rb, rnd);
    Layer Lq;
    Lq.p = p;
    Lq.t_gate = Lq.t_lat_down = Lq.t_lat_up = Lq.t_sh_up = Lq.t_sh_down = kTypeF32;
    Lq.t_up = Lq.t_down = kTypeQ2_K;
    Lq.gate = (const uint8_t*)gate.data();
    Lq.lat_down = (const uint8_t*)lat_down.data();
    Lq.lat_up = (const uint8_t*)lat_up.data();
    Lq.sh_up = (const uint8_t*)sh_up.data();
    Lq.sh_down = (const uint8_t*)sh_down.data();
    Lq.up = up.data();
    Lq.down = down.data();
    Lq.bias = bias.data();
    Lq.routed_norm = norm.data();
    MoeResult Rq;
    moe_forward(Lq, xx.data(), routed.data(), T, Rq);
    bool finite = true;
    for (const std::vector<float>* vp : {&Rq.logits, &Rq.probs, &Rq.sel, &Rq.weights, &Rq.margin, &Rq.latent,
                                         &Rq.acc, &Rq.routed, &Rq.shared, &Rq.y})
        for (const float f : *vp) finite &= std::isfinite(f);
    CHECK(finite, "q2_k layer: every seam finite");
    bool picks_ok = true;
    for (size_t t = 0; t < T; ++t)
        for (size_t j = 0; j < 2; ++j) picks_ok &= Rq.ids[t * 2 + j] >= 0 && Rq.ids[t * 2 + j] < (int32_t)ne;
    CHECK(picks_ok, "q2_k layer: picks in range");

    // the published file's mixed layers: each expert tensor's type read from the GGUF.  Layer 0 Q2_K up /
    // MXFP4 down, layer 1 MXFP4 up / Q2_K down; per pick, acc must be the weighted sum of expert_up ->
    // expert_down on that layer's own types
    std::vector<uint8_t> mx_up(ne * nemochonk::moe::row_bytes(kTypeMXFP4, fexp * lat)),
        mx_dn(ne * nemochonk::moe::row_bytes(kTypeMXFP4, lat * fexp));
    for (auto& v : mx_up) v = rb();
    for (auto& v : mx_dn) v = rb();
    for (size_t i = 0; i < mx_up.size(); i += 17) mx_up[i] = (uint8_t)(118 + rb() % 4);   // E8M0 ~2^-9
    for (size_t i = 0; i < mx_dn.size(); i += 17) mx_dn[i] = (uint8_t)(118 + rb() % 4);
    const std::vector<uint64_t> up_shape{lat, fexp, ne}, dn_shape{fexp, lat, ne};
    const std::string gpath = fixture_dir() + "/moe-q2k-mixed.gguf";
    write_gguf(gpath, {{"blk.0.ffn_up_exps.weight", up_shape, kTypeQ2_K, up},
                       {"blk.0.ffn_down_exps.weight", dn_shape, kTypeMXFP4, mx_dn},
                       {"blk.1.ffn_up_exps.weight", up_shape, kTypeMXFP4, mx_up},
                       {"blk.1.ffn_down_exps.weight", dn_shape, kTypeQ2_K, down}});
    const Model gm(gpath);
    for (int il = 0; il < 2; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        Layer Lm = Lq;
        Lm.t_up = gm.type(pre + "ffn_up_exps.weight");
        Lm.t_down = gm.type(pre + "ffn_down_exps.weight");
        Lm.up = gm.raw(pre + "ffn_up_exps.weight");
        Lm.down = gm.raw(pre + "ffn_down_exps.weight");
        CHECK(Lm.t_up == (il ? kTypeMXFP4 : kTypeQ2_K) && Lm.t_down == (il ? kTypeQ2_K : kTypeMXFP4),
              "mixed gguf layer %d: the per-tensor types (%u, %u)", il, Lm.t_up, Lm.t_down);
        CHECK(gm.raw_bytes(pre + "ffn_up_exps.weight") == nemochonk::moe::row_bytes(Lm.t_up, fexp * lat) * ne &&
                  gm.raw_bytes(pre + "ffn_down_exps.weight") == nemochonk::moe::row_bytes(Lm.t_down, lat * fexp) * ne,
              "mixed gguf layer %d: tensor bytes", il);
        MoeResult Rm;
        moe_forward(Lm, xx.data(), routed.data(), T, Rm);
        std::vector<float> accw(T * lat, 0.0f), av(fexp), sl(lat);
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < 2; ++j) {
                const size_t e = (size_t)Rm.ids[t * 2 + j];
                expert_up(Lm.t_up, Lm.up + e * nemochonk::moe::row_bytes(Lm.t_up, fexp * lat), lat, fexp,
                          Rm.latent.data() + t * lat, av.data(), p.clamp);
                expert_down(Lm.t_down, Lm.down + e * nemochonk::moe::row_bytes(Lm.t_down, lat * fexp), fexp, lat,
                            av.data(), sl.data());
                for (size_t i = 0; i < lat; ++i) accw[t * lat + i] += sl[i] * Rm.weights[t * 2 + j];
            }
        CHECK(Rm.acc == accw, "mixed gguf layer %d: acc == the picks' up -> down on the file's types", il);
        bool nz = false;
        for (const float f : Rm.acc) nz |= f != 0.0f && std::isfinite(f);
        CHECK(nz, "mixed gguf layer %d: acc finite and non-zero", il);
    }
    std::remove(gpath.c_str());

}

// ---- N0.7b: the unsloth UD-IQ2_XXS / UD-IQ3_XXS expert types (IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS,
// all on ggml's Q8_K activations).  Bit parity with ggml's own rows is nemochonk_moe_ggml_test; here the
// wiring's known answers (the blocks below set d = 0.25 - exact in f16 - and one grid byte, so every value
// reads the grids' entry 0 / 1, whose bytes are third_party/ggml/ggml-common.h's first two entries), the
// matmuls against a naive f64 view of the decoded weights, the guards, and the layers.
static const uint32_t kIqTypes[5] = {kTypeIQ2_XXS, kTypeIQ2_XS, kTypeIQ2_S, kTypeIQ1_S, kTypeIQ3_XXS};

static void iqxxs() {
    for (uint32_t t : kIqTypes) {
        CHECK(type_supported(t) && act_q8_K(t) && quantized(t), "type %u: supported, Q8_K, quantized", t);
        CHECK(nemochonk::moe::row_bytes(t, 512) == 2 * nemochonk::moe::row_bytes(t, 256), "type %u row bytes", t);
    }
    CHECK(!act_q8_K(kTypeMXFP4) && !act_q8_K(kTypeQ8_0) && !act_q8_K(kTypeF32), "the Q8_0 types stay Q8_0");

    // the known answers: d = 0.25 (f16 0x3400), group 0's first grid byte 1 -> the grid's entry 1, the rest
    // zero; the block repeated twice so the row stride is exercised too
    struct KA {
        uint32_t t;
        size_t bs;
        size_t npos;
        int pos[5];
        float val[5];
    };
    const KA kas[5] = {
        {kTypeIQ2_XXS, 66, 5, {0, 1, 7, 8, 255}, {1.34375f, 0.25f, 0.25f, 0.25f, 0.25f}},
        {kTypeIQ2_XS, 74, 5, {0, 1, 7, 8, 255}, {1.34375f, 0.25f, 0.25f, 0.25f, 0.25f}},
        {kTypeIQ2_S, 82, 5, {0, 1, 7, 8, 255}, {1.34375f, 0.25f, 0.25f, 0.25f, 0.25f}},
        {kTypeIQ3_XXS, 98, 5, {0, 1, 4, 7, 255}, {1.25f, 0.25f, 0.25f, 0.25f, 0.25f}},
        {kTypeIQ1_S, 50, 5, {0, 1, 7, 8, 255}, {0.28125f, -0.21875f, -0.21875f, -0.21875f, -0.21875f}},
    };
    for (const KA& ka : kas) {
        std::vector<uint8_t> blk(ka.bs, 0);
        blk[0] = 0x00, blk[1] = 0x34;   // f16 0.25
        blk[2] = 1;
        std::vector<uint8_t> row(2 * ka.bs);
        std::memcpy(row.data(), blk.data(), ka.bs);
        std::memcpy(row.data() + ka.bs, blk.data(), ka.bs);
        std::vector<float> dec(512);
        decode_row(ka.t, row.data(), 512, dec.data());
        for (size_t i = 0; i < ka.npos; ++i)
            CHECK(dec[ka.pos[i]] == ka.val[i] && dec[256 + ka.pos[i]] == ka.val[i],
                  "type %u known answer [%d]: %g != %g", ka.t, ka.pos[i], (double)dec[ka.pos[i]],
                  (double)ka.val[i]);
    }
    // IQ1_S's all-zero block: grid entry 0 is -1 x8 under delta +0.125 -> -0.21875 everywhere
    {
        std::vector<uint8_t> z(50, 0);
        z[0] = 0x00, z[1] = 0x34;
        std::vector<float> dec(256);
        decode_row(kTypeIQ1_S, z.data(), 256, dec.data());
        bool all = true;
        for (float f : dec) all &= f == -0.21875f;
        CHECK(all, "iq1_s all-zero block decodes to -0.21875");
    }

    // random rows: random codes / scales, small finite f16 d; the three matmuls against a naive f64 view of
    // the decoded weights and the Q8_K-rounded activations (the f32 block steps stay far under the bar)
    uint32_t st = 90210;
    auto rb = [&st]() {
        st = st * 1664525u + 1013904223u;
        return (uint8_t)(st >> 24);
    };
    auto rnd = [&st]() {
        st = st * 1664525u + 1013904223u;
        return 0.25f * ((float)((int)(st >> 8) % 2001) / 500.0f - 2.0f);
    };
    auto fill_iq = [&](uint8_t* raw, size_t blocks, size_t bs) {
        for (size_t i = 0; i < blocks * bs; ++i) raw[i] = rb();
        for (size_t i = 0; i < blocks * bs; i += bs) {
            const uint16_t d16 = nemochonk::moe::f32_to_f16(rnd());
            raw[i] = (uint8_t)(d16 & 0xff);
            raw[i + 1] = (uint8_t)(d16 >> 8);
        }
    };
    const size_t in = 512, R = 4;
    for (uint32_t t : kIqTypes) {
        const size_t rb_row = nemochonk::moe::row_bytes(t, in);
        std::vector<uint8_t> wraw(R * rb_row);
        fill_iq(wraw.data(), R * in / 256, nemochonk::moe::row_bytes(t, 256));
        std::vector<float> w(R * in);
        for (size_t r = 0; r < R; ++r) decode_row(t, wraw.data() + r * rb_row, in, w.data() + r * in);
        auto naive = [&](const std::vector<float>& xin, bool relu) {
            std::vector<float> xr(in), out(R);
            nemochonk::moe::round_q8_K(xin.data(), xr.data(), in);
            for (size_t o = 0; o < R; ++o) {
                double s = 0;
                for (size_t k = 0; k < in; ++k) s += (double)xr[k] * (double)w[o * in + k];
                if (relu) relu2_one((float)s, out.data() + o, 16.0f);
                else out[o] = (float)s;
            }
            return out;
        };
        std::vector<float> x(in), y(R);
        for (size_t i = 0; i < in; ++i) x[i] = 4.0f * rnd();
        dense_mm(t, wraw.data(), in, R, x.data(), y.data(), 1);
        const Diff dm = diff(y.data(), naive(x, false).data(), R);
        CHECK(dm.rel() <= 1e-5, "type %u dense_mm vs naive f64: rel %.3g", t, dm.rel());
        std::vector<float> a(R);
        expert_up(t, wraw.data(), in, R, x.data(), a.data(), 16.0f);
        const Diff du = diff(a.data(), naive(x, true).data(), R);
        CHECK(du.rel() <= 1e-5, "type %u expert_up vs naive f64: rel %.3g", t, du.rel());
        std::vector<float> slot(R);
        expert_down(t, wraw.data(), in, R, x.data(), slot.data());
        CHECK(slot == y, "type %u expert_down == dense_mm (one rule for every matmul)", t);

        // the guards: a Q8_K type needs its contraction a multiple of 256
        LayerParams gp;
        gp.dim = 32; gp.latent = 64; gp.ffn = 32; gp.experts = 2; gp.top_k = 1; gp.clamp = 16.0f; gp.eps = 1e-5f;
        Layer gl;
        gl.p = gp;
        gl.t_up = t;
        bool threw = false;
        try {
            MoeResult Rg;
            moe_forward(gl, nullptr, nullptr, 1, Rg);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "type %u guard: lat 64 throws", t);
        Layer gl2;
        gl2.p = gp;
        gl2.t_down = t;
        threw = false;
        try {
            MoeResult Rg;
            moe_forward(gl2, nullptr, nullptr, 1, Rg);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "type %u guard: ffn 32 throws", t);
    }

    // a whole layer with the new types' experts (contractions 256): IQ2_XXS up, IQ1_S down - the guards admit
    // it and every seam is finite, the picks in range
    LayerParams p;
    p.dim = 256; p.latent = 256; p.ffn = 256; p.experts = 4; p.top_k = 2; p.routed_scale = 3.16f; p.renorm = true;
    p.clamp = 16.0f; p.eps = 1e-5f; p.bias_in_score_space = true;
    const size_t T = 2, ne = 4, dim = 256, lat = 256, fexp = 256;
    std::vector<float> gate(ne * dim), lat_down(lat * dim), lat_up(dim * lat), sh_up(fexp * dim),
        sh_down(dim * fexp), bias(ne), norm(lat, 1.0f), xx(T * dim), routed(T * dim);
    for (auto& q : gate) q = rnd();
    for (auto& q : lat_down) q = rnd();
    for (auto& q : lat_up) q = rnd();
    for (auto& q : sh_up) q = rnd();
    for (auto& q : sh_down) q = rnd();
    for (auto& q : bias) q = 0.1f * rnd();
    for (auto& q : xx) q = rnd();
    routed = xx;
    const size_t up_e = nemochonk::moe::row_bytes(kTypeIQ2_XXS, fexp * lat),
                 dn_e = nemochonk::moe::row_bytes(kTypeIQ1_S, lat * fexp);
    std::vector<uint8_t> up(ne * up_e), down(ne * dn_e);
    fill_iq(up.data(), up.size() / nemochonk::moe::row_bytes(kTypeIQ2_XXS, 256),
            nemochonk::moe::row_bytes(kTypeIQ2_XXS, 256));
    fill_iq(down.data(), down.size() / nemochonk::moe::row_bytes(kTypeIQ1_S, 256),
            nemochonk::moe::row_bytes(kTypeIQ1_S, 256));
    Layer Lq;
    Lq.p = p;
    Lq.t_gate = Lq.t_lat_down = Lq.t_lat_up = Lq.t_sh_up = Lq.t_sh_down = kTypeF32;
    Lq.t_up = kTypeIQ2_XXS;
    Lq.t_down = kTypeIQ1_S;
    Lq.gate = (const uint8_t*)gate.data();
    Lq.lat_down = (const uint8_t*)lat_down.data();
    Lq.lat_up = (const uint8_t*)lat_up.data();
    Lq.sh_up = (const uint8_t*)sh_up.data();
    Lq.sh_down = (const uint8_t*)sh_down.data();
    Lq.up = up.data();
    Lq.down = down.data();
    Lq.bias = bias.data();
    Lq.routed_norm = norm.data();
    MoeResult Rq;
    moe_forward(Lq, xx.data(), routed.data(), T, Rq);
    bool finite = true;
    for (const std::vector<float>* vp : {&Rq.logits, &Rq.probs, &Rq.sel, &Rq.weights, &Rq.margin, &Rq.latent,
                                         &Rq.acc, &Rq.routed, &Rq.shared, &Rq.y})
        for (const float f : *vp) finite &= std::isfinite(f);
    CHECK(finite, "iq layer: every seam finite");
    bool picks_ok = true;
    for (size_t t = 0; t < T; ++t)
        for (size_t j = 0; j < 2; ++j) picks_ok &= Rq.ids[t * 2 + j] >= 0 && Rq.ids[t * 2 + j] < (int32_t)ne;
    CHECK(picks_ok, "iq layer: picks in range");

    // the published files' mixed layers through the GGUF reader: blk.0 IQ2_XXS up / IQ1_S down, blk.1 the
    // reverse; per pick, acc must be the weighted sum of expert_up -> expert_down on that layer's own types
    std::vector<uint8_t> up2(ne * up_e), down2(ne * dn_e);
    fill_iq(up2.data(), up2.size() / nemochonk::moe::row_bytes(kTypeIQ2_XXS, 256),
            nemochonk::moe::row_bytes(kTypeIQ2_XXS, 256));
    fill_iq(down2.data(), down2.size() / nemochonk::moe::row_bytes(kTypeIQ1_S, 256),
            nemochonk::moe::row_bytes(kTypeIQ1_S, 256));
    const std::vector<uint64_t> up_shape{lat, fexp, ne}, dn_shape{fexp, lat, ne};
    const std::string gpath = fixture_dir() + "/moe-iqxxs-mixed.gguf";
    write_gguf(gpath, {{"blk.0.ffn_up_exps.weight", up_shape, kTypeIQ2_XXS, up},
                       {"blk.0.ffn_down_exps.weight", dn_shape, kTypeIQ1_S, down},
                       {"blk.1.ffn_up_exps.weight", up_shape, kTypeIQ1_S, down2},
                       {"blk.1.ffn_down_exps.weight", dn_shape, kTypeIQ2_XXS, up2}});
    const Model gm(gpath);
    for (int il = 0; il < 2; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        Layer Lm = Lq;
        Lm.t_up = gm.type(pre + "ffn_up_exps.weight");
        Lm.t_down = gm.type(pre + "ffn_down_exps.weight");
        Lm.up = gm.raw(pre + "ffn_up_exps.weight");
        Lm.down = gm.raw(pre + "ffn_down_exps.weight");
        CHECK(Lm.t_up == (il ? kTypeIQ1_S : kTypeIQ2_XXS) && Lm.t_down == (il ? kTypeIQ2_XXS : kTypeIQ1_S),
              "mixed iq gguf layer %d: the per-tensor types (%u, %u)", il, Lm.t_up, Lm.t_down);
        CHECK(gm.raw_bytes(pre + "ffn_up_exps.weight") == nemochonk::moe::row_bytes(Lm.t_up, fexp * lat) * ne &&
                  gm.raw_bytes(pre + "ffn_down_exps.weight") == nemochonk::moe::row_bytes(Lm.t_down, lat * fexp) * ne,
              "mixed iq gguf layer %d: tensor bytes", il);
        MoeResult Rm;
        moe_forward(Lm, xx.data(), routed.data(), T, Rm);
        std::vector<float> accw(T * lat, 0.0f), av(fexp), sl(lat);
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < 2; ++j) {
                const size_t e = (size_t)Rm.ids[t * 2 + j];
                expert_up(Lm.t_up, Lm.up + e * nemochonk::moe::row_bytes(Lm.t_up, fexp * lat), lat, fexp,
                          Rm.latent.data() + t * lat, av.data(), p.clamp);
                expert_down(Lm.t_down, Lm.down + e * nemochonk::moe::row_bytes(Lm.t_down, lat * fexp), fexp, lat,
                            av.data(), sl.data());
                for (size_t i = 0; i < lat; ++i) accw[t * lat + i] += sl[i] * Rm.weights[t * 2 + j];
            }
        CHECK(Rm.acc == accw, "mixed iq gguf layer %d: acc == the picks' up -> down on the file's types", il);
        bool nz = false;
        for (const float f : Rm.acc) nz |= f != 0.0f && std::isfinite(f);
        CHECK(nz, "mixed iq gguf layer %d: acc finite and non-zero", il);
    }
    std::remove(gpath.c_str());
}

// the launch shapes (N0.11): the table's size, the default being N0.7's own launches, every entry a
// usable block and split, and the setter's clamp (the card batch cannot wedge the choice)
static void shape_table() {
    static_assert(kMoeNSHapes == 3, "the candidate table");
    static_assert(kMoeShapes[0].threads == 256 && kMoeShapes[0].isplit == 1, "constexpr");
    for (int i = 0; i < kMoeNSHapes; ++i) {
        CHECK(kMoeShapes[i].threads > 0 && kMoeShapes[i].threads <= 256, "the shapes are usable blocks");
        CHECK(kMoeShapes[i].isplit >= 1, "the splits are at least one");
    }
    CHECK(moe_shape().threads == 256 && moe_shape().isplit == 1, "the load-time default is N0.7's launches");
    moe_set_shape(-1);
    CHECK(moe_shape().threads == 256, "the setter clamps a negative index to the default");
    moe_set_shape(kMoeNSHapes);
    CHECK(moe_shape().isplit == 1, "the setter clamps a past-the-table index to the default");
    moe_set_shape(2);
    CHECK(moe_shape().threads == 256 && moe_shape().isplit == 4, "the setter selects");
    moe_set_shape(0);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        shape_table();
        encodings();
        router_rules();
        q2k();
        iqxxs();
        layout_moe("f32", 1e-5);
        layout_moe("mx", 1e-2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_moe_parity_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}