// models/nemochonk/tests/dsa_index_test.cpp - the NemoChonk DSA library (kernels/dsa.hpp, kernels/dsa.cpp) against
// llama.cpp 3ea58b12's own indexer seams on the tiny fixtures, and against the reference rule past them.
//
// Two halves.  The fixtures: block 2 and block 5's indexer inputs, scores, picks and margins recomputed from the
// GGUF with this library, checked against ref.py's records (tight) and against llama.cpp's indexer_score /
// indexer_top_k records (the layout's bar, the picks by the near-tie rule).  The synthetic half: the geometry the
// tiny model cannot reach - the nano indexer's top-2048 over 1M keys, heavy ties, the dense rule, the int8 key and
// K/V stores' round trips and section 3's byte arithmetic - plus the wrong readings the checks must be able to see.
//
// F4 (PLAN-nemochonk-flash 4F row N0.5) adds synth_flash(): the same library at Flash's indexer geometry off
// the config - 8 heads x 128, the head weights' scale 1 / sqrt(1024) - with the same references.
#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace nemochonk::dsa;
using namespace nemochonk::ref;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                  \
        ++g_checks;                                                       \
        if (!(c)) {                                                       \
            ++g_fail;                                                     \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);      \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
        }                                                                 \
    } while (0)

// x (T, in) times W (out, in) with W's activation rounding - ref_fixture_test's rule, and the Q8_0 / MXFP4 case
// through this library's own quantizer (so the two roundings are checked against each other on the way).
static std::vector<float> mm(const Model& m, const std::string& w, const std::vector<float>& x, size_t T) {
    const auto shape = m.shape(w);
    const size_t in = shape[0], out = shape[1];
    const std::vector<float> W = m.f32(w);
    std::vector<float> xr(x);
    const uint32_t t = m.type(w);
    if (t == 30) {
        for (auto& v : xr) v = round_bf16(v);
    } else if (t == 8 || t == 39) {
        std::vector<std::int8_t> code(xr.size());
        std::vector<float> scale(xr.size() / kActBlock);
        quant_act_q8(xr.data(), (int) xr.size(), code.data(), scale.data());
        dequant_act_q8(code.data(), scale.data(), (int) xr.size(), xr.data());
    }
    std::vector<float> y(T * out);
    for (size_t r = 0; r < T; ++r)
        for (size_t o = 0; o < out; ++o) {
            double s = 0;
            for (size_t k = 0; k < in; ++k) s += (double) W[o * in + k] * xr[r * in + k];
            y[r * out + o] = (float) s;
        }
    return y;
}

static std::vector<float> norm_rows(const std::vector<float>& x, size_t T, int n, const float* w, const float* b,
                                    float eps) {
    std::vector<float> y(x.size());
    for (size_t t = 0; t < T; ++t) layer_norm(x.data() + t * n, w, b, n, eps, y.data() + t * n);
    return y;
}

// ---- the tiny fixtures: this library's indexer against llama.cpp's own seams
static void fixtures(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size(), E = m.u("nemochonk.embedding_length");
    const int ih = (int) m.u("nemochonk.attention.indexer.head_count");
    const int idim = (int) m.u("nemochonk.attention.indexer.key_length");
    const int topk = (int) m.u("nemochonk.attention.indexer.top_k");
    const float eps = (float) m.f("nemochonk.attention.layer_norm_epsilon");
    CHECK(ih == 4 && idim == 32 && topk == 8 && T == 40 && E == 128, "%s: geometry ih=%d idim=%d topk=%d T=%zu E=%zu",
          lay.c_str(), ih, idim, topk, T, E);

    for (const int il : {2, 5}) {
        const std::string s = std::to_string(il), pre = "blk." + s + ".";
        const std::vector<float> x(g.at("ref.attn_norm-" + s).f);
        const std::vector<float> qnw = m.f32(pre + "indexer.q_norm.weight"),
                                 qnb = m.f32(pre + "indexer.q_norm.bias"), knw = m.f32(pre + "indexer.k_norm.weight"),
                                 knb = m.f32(pre + "indexer.k_norm.bias");
        const float *qn = qnw.data(), *qb = qnb.data(), *kn = knw.data(), *kb = knb.data();

        // the indexer's inputs: LayerNorm(x) -> attn_q_b, attn_k -> LayerNorm, weights_proj / sqrt(idim * ih)
        const auto xq = norm_rows(x, T, (int) E, qn, qb, eps);
        const auto iq = mm(m, pre + "indexer.attn_q_b.weight", xq, T);
        const auto k0 = mm(m, pre + "indexer.attn_k.weight", x, T);
        const auto ik = norm_rows(k0, T, idim, kn, kb, eps);
        const auto w0 = mm(m, pre + "indexer.proj.weight", x, T);
        std::vector<float> iw(T * ih);
        const float ws = (float) (1.0 / std::sqrt((double) (idim * ih)));
        for (size_t i = 0; i < iw.size(); ++i) iw[i] = w0[i] * ws;

        const Diff dq = diff(iq, g.at("ref.idx_q-" + s));
        CHECK(dq.rel() <= bar, "%s blk.%d: idx_q rel %.3g", lay.c_str(), il, dq.rel());
        const Diff dk = diff(ik, g.at("ref.idx_k-" + s));
        CHECK(dk.rel() <= bar, "%s blk.%d: idx_k rel %.3g", lay.c_str(), il, dk.rel());
        const Diff dw = diff(iw, g.at("ref.idx_w-" + s));
        CHECK(dw.rel() <= bar, "%s blk.%d: idx_w rel %.3g", lay.c_str(), il, dw.rel());

        // the scores, and the picks they make
        std::vector<float> score(T * T);
        index_scores_f32(iq.data(), ik.data(), iw.data(), 0, (int) T, (int) T, ih, idim, score.data());
        const Diff dr = diff(score, g.at("ref.idx_score-" + s));
        CHECK(dr.rel() <= bar, "%s blk.%d: idx_score vs ref rel %.3g", lay.c_str(), il, dr.rel());
        const Diff dl = diff(score, g.at("llama.indexer_score-" + s));
        CHECK(dl.rel() <= bar, "%s blk.%d: idx_score vs llama rel %.3g", lay.c_str(), il, dl.rel());

        std::vector<int> picks(T * topk, -1), valid(T);
        std::vector<float> margin(T), scratch(T);
        for (size_t t = 0; t < T; ++t) valid[t] = (int) t + 1;
        index_picks(score.data(), (long long) T, 0, (int) T, topk, scratch.data(), picks.data(), margin.data());
        CHECK(picks == g.at("ref.idx_topk-" + s).i, "%s blk.%d: the picks are not ref.py's", lay.c_str(), il);
        const Diff dm = diff(margin, g.at("ref.idx_margin-" + s));
        CHECK(dm.rel() <= bar && !dm.finite_mismatch, "%s blk.%d: idx_margin rel %.3g", lay.c_str(), il, dm.rel());

        const PickSeam seam = pick_flips(picks.data(), g.at("llama.indexer_top_k-" + s).i.data(), (int) T, topk,
                                         score.data(), g.at("llama.indexer_score-" + s).f.data(), (long long) T,
                                         valid.data());
        CHECK(seam.bad == 0, "%s blk.%d: %d unexplained pick flips vs llama.cpp (%d flips)", lay.c_str(), il,
              seam.bad, seam.flips);
        std::printf("%s blk.%d: score rel ref %.2e llama %.2e, %d pick flips, 0 unexplained\n", lay.c_str(), il,
                    dr.rel(), dl.rel(), seam.flips);

        // the int8 path on the same keys and queries: the card's arithmetic, inside the family's bar
        std::vector<std::int8_t> kc(T * idim);
        std::vector<float> ks(T);
        for (size_t t = 0; t < T; ++t) quant_key(ik.data() + t * idim, idim, kc.data() + t * idim, ks.data() + t);
        std::vector<float> iscore(T * T);
        index_scores_i8(iq.data(), kc.data(), ks.data(), iw.data(), 0, (int) T, (int) T, ih, idim, iscore.data());
        const Diff di = diff(iscore, g.at("ref.idx_score-" + s));
        CHECK(di.rel() <= 1.5e-2, "%s blk.%d: the int8 path is %.3g off the f32 one (bar 1.5e-2)", lay.c_str(), il,
              di.rel());
        std::vector<int> ipicks(T * topk, -1);
        index_picks(iscore.data(), (long long) T, 0, (int) T, topk, scratch.data(), ipicks.data(), margin.data());
        const PickSeam iseam = pick_flips(ipicks.data(), g.at("llama.indexer_top_k-" + s).i.data(), (int) T, topk,
                                          iscore.data(), g.at("llama.indexer_score-" + s).f.data(), (long long) T,
                                          valid.data());
        CHECK(iseam.bad == 0, "%s blk.%d: the int8 path flips %d picks llama.cpp does not explain", lay.c_str(), il,
              iseam.bad);
        std::printf("%s blk.%d: int8 score rel %.2e, %d pick flips\n", lay.c_str(), il, di.rel(), iseam.flips);
    }
}

// ---- the pick rule past the tiny model: the nano geometry's top-2048 over up to 1M keys
static std::vector<int> rank_picks(const std::vector<float>& s, int k) {
    std::vector<int> idx(s.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });
    idx.resize((size_t) k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

static void synth_picks() {
    std::mt19937 rng(1218);
    // small n against the O(n^2) rank order the family's picks are defined by (score down, ties by the lower index)
    const int sizes[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257};
    const int tops[] = {1, 2, 4, 8, 16};
    for (int n : sizes)
        for (int top : tops) {
            for (int kind = 0; kind < 4; ++kind) {
                std::vector<float> s((size_t) n);
                std::uniform_real_distribution<float> u(0.0f, 10.0f);
                std::uniform_int_distribution<int> q(0, 5);
                for (int i = 0; i < n; ++i)
                    s[i] = kind == 0 ? u(rng)
                           : kind == 1 ? (q(rng) < 4 ? 0.0f : 0.25f * (float) q(rng))
                           : kind == 2 ? 1.5f
                                       : -u(rng);
                std::vector<int> out((size_t) top, -1);
                float margin = 0.0f;
                std::vector<float> scratch((size_t) n);
                const int w = select_picks(s.data(), n, top, out.data(), &margin, scratch.data());
                const int k = std::min(top, n);
                CHECK(w == k, "n=%d top=%d kind=%d: wrote %d, expected %d", n, top, kind, w, k);
                if (n <= top) {
                    bool dense = margin == HUGE_VALF;
                    for (int i = 0; i < n && dense; ++i) dense = out[i] == i;
                    CHECK(dense, "n=%d top=%d: a dense row is not every position in order", n, top);
                    continue;
                }
                const std::vector<int> want = rank_picks(s, k);
                CHECK(std::vector<int>(out.begin(), out.begin() + w) == want, "n=%d top=%d kind=%d: the picks are not the rank order",
                      n, top, kind);
                std::vector<float> sorted(s);
                std::sort(sorted.begin(), sorted.end(), std::greater<float>());
                CHECK(margin == sorted[k - 1] - sorted[k], "n=%d top=%d kind=%d: margin %.9g != %.9g", n, top, kind,
                      margin, sorted[k - 1] - sorted[k]);
            }
        }

    // the nano geometry at the sizes that matter: 2048 of up to 1M keys
    const int big[] = {2047, 2048, 2049, 4095, 4096, 4097, 65536, 262144, 1048576};
    for (int n : big) {
        std::vector<float> s((size_t) n);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (float& v : s) v = u(rng);
        const int k = std::min(n, kNano.topk);
        std::vector<int> out((size_t) kNano.topk, -1);
        std::vector<float> scratch((size_t) n), margin(1, 0.0f);
        const int w = select_picks(s.data(), n, kNano.topk, out.data(), margin.data(), scratch.data());
        CHECK(w == k, "n=%d: wrote %d, expected %d", n, w, k);
        CHECK(std::is_sorted(out.begin(), out.begin() + w), "n=%d: the picks are not in position order", n);
        std::vector<int> want((size_t) k);
        if (n <= kNano.topk) std::iota(want.begin(), want.end(), 0);   // the dense path
        else want = rank_picks(s, kNano.topk);
        CHECK(std::equal(out.begin(), out.begin() + w, want.begin()), "n=%d: the top-%d of %d are not the reference's",
              n, kNano.topk, n);
        std::printf("topk %d of %d: %d picks, in position order\n", kNano.topk, n, w);
    }

    // a key whose score is exactly at the cut: the ties at the k-th value are taken from the front
    {
        std::vector<float> s = {5.0f, 1.0f, 5.0f, 5.0f, 2.0f};
        std::vector<int> out(3, -1);
        float margin = 0.0f;
        std::vector<float> scratch(s.size());
        const int w = select_picks(s.data(), (int) s.size(), 3, out.data(), &margin, scratch.data());
        CHECK(w == 3 && out[0] == 0 && out[1] == 2 && out[2] == 3, "the ties at the cut: {%d,%d,%d}", out[0], out[1],
              out[2]);
        // the margin is the k-th minus the (k+1)-th largest VALUE: 5 and 2 here, the ties inside the top 3
        CHECK(margin == 3.0f, "the margin is %.9g, expected 3", margin);
    }
}

// ---- the stores: the round trips, the block rules and section 3's byte arithmetic
static void synth_stores() {
    CHECK(key_bytes(128) == 132 && kv_bytes(256) == 528, "the store sizes: key %d, kv %d", key_bytes(128),
          kv_bytes(256));
    // section 3: 9 attention layers, 4,752 B of K/V and 1,188 B of indexer keys a token, 6.23 GB at 1M
    const double kv_tok = (double) kAttnLayersNano * kv_bytes(kAttnDimNano);
    const double key_tok = (double) kAttnLayersNano * key_bytes(kNano.dim);
    CHECK(kv_tok == 4752.0 && key_tok == 1188.0, "a token's state: %.0f B K/V, %.0f B keys", kv_tok, key_tok);
    CHECK(std::fabs((kv_tok + key_tok) * 1048576.0 / 1e9 - 6.23) < 0.01, "1M tokens: %.3f GB, expected 6.23",
          (kv_tok + key_tok) * 1048576.0 / 1e9);

    std::mt19937 rng(5150);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int dim : {32, 128, 256}) {
        std::vector<float> v((size_t) dim);
        for (float& x : v) x = nd(rng);
        std::vector<std::int8_t> q((size_t) dim);
        float scale = 0.0f;
        quant_key(v.data(), dim, q.data(), &scale);
        std::vector<float> back((size_t) dim);
        dequant_key(q.data(), scale, dim, back.data());
        double worst = 0.0;
        for (int i = 0; i < dim; ++i) worst = std::fmax(worst, std::fabs((double) v[i] - back[i]));
        CHECK(worst <= (double) scale * 0.5 + 1e-6, "dim %d: the key's worst error %.3g over half an LSB %.3g", dim,
              worst, (double) scale * 0.5);
        const float amax = std::fabs(*std::max_element(v.begin(), v.end(),
                                                      [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
        CHECK(std::fabs(scale - amax / 127.0f) < 1e-6f, "dim %d: the scale %.9g is not amax/127", dim, scale);
    }
    // a zero key stays zero, and the K/V store's blocks
    {
        std::vector<float> z(128, 0.0f), back(128, 1.0f);
        std::vector<std::int8_t> q(128, 7);
        float zscale = 1.0f;
        quant_key(z.data(), 128, q.data(), &zscale);
        CHECK(zscale == 0.0f, "a zero key's scale is %.9g", zscale);
        dequant_key(q.data(), zscale, 128, back.data());
        bool zeroed = true;
        for (float x : back) zeroed = zeroed && x == 0.0f;
        CHECK(zeroed, "a zero key's codes are not zeroed");

        std::vector<float> kv(512);
        for (float& x : kv) x = nd(rng) * 3.0f;
        std::vector<std::int8_t> code(512);
        std::vector<float> scale(kv_blocks(512));
        quant_kv(kv.data(), 512, code.data(), scale.data());
        CHECK(kv_blocks(512) == 4 && kv_bytes(512) == 1056, "512 a block: %d blocks, %d B", kv_blocks(512),
              kv_bytes(512));
        std::vector<float> up(512);
        dequant_kv(code.data(), scale.data(), 512, up.data());
        for (int b = 0; b < 4; ++b) {
            double worst = 0.0, bmax = 0.0;
            for (int j = 0; j < kKvBlock; ++j) {
                worst = std::fmax(worst, std::fabs((double) kv[b * kKvBlock + j] - up[b * kKvBlock + j]));
                bmax = std::fmax(bmax, std::fabs((double) kv[b * kKvBlock + j]));
            }
            // half an LSB of the block's own scale, plus the scale's own rounding over the block's amax
            CHECK(worst <= (double) scale[b] * 0.5 + bmax * 1e-6, "block %d: %.3g over half an LSB %.3g", b, worst,
                  (double) scale[b] * 0.5);
        }
    }
    // the activation rounding: this library's quantizer is ggml's, block for block
    {
        std::vector<float> x(32 * 64);
        for (float& v : x) v = nd(rng);
        x[100] = 0.0f;
        x[101] = 0.0f;
        std::vector<std::int8_t> code(x.size());
        std::vector<float> scale(x.size() / kActBlock);
        quant_act_q8(x.data(), (int) x.size(), code.data(), scale.data());
        std::vector<float> want(x.size()), got(x.size());
        round_q8_0(x.data(), want.data(), (int) x.size());
        dequant_act_q8(code.data(), scale.data(), (int) x.size(), got.data());
        CHECK(got == want, "the Q8_0 activation rounding is not ggml-cpu's");
        bool ties_even = true;
        for (size_t i = 0; i < 32; ++i) ties_even = ties_even && std::fabs((double) code[i]) <= 127;
        CHECK(ties_even, "a code outside int8");
    }
    // f16: the scale's precision, against the fixture header's (validated against ggml's) conversion
    {
        std::mt19937 r2(77);
        std::uniform_real_distribution<float> u(1e-4f, 1e4f);
        bool same = true;
        for (int i = 0; i < 2000; ++i) {
            const float v = u(r2);
            same = same && f16_round(v) == f16_to_f32(f32_to_f16(v));
        }
        CHECK(same, "f16_round is not the fixture's f32_to_f16");
    }
}

// ---- the scores: the reference path's own arithmetic, and the wrong readings the checks must be able to see
static void synth_scores() {
    const Config c = kNano;
    std::mt19937 rng(31337);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) c.heads * c.dim), k(c.dim), w(c.heads);
    for (float& v : q) v = nd(rng);
    for (float& v : k) v = nd(rng);
    for (float& v : w) v = nd(rng) * 0.2f;

    // the f64 reference, straight from the plan's sentence
    auto ref = [&](const std::vector<float>& qq, const std::vector<float>& kk, const std::vector<float>& ww,
                   bool no_relu, bool unweighted) {
        double acc = 0.0;
        for (int h = 0; h < c.heads; ++h) {
            double dot = 0.0;
            for (int e = 0; e < c.dim; ++e) dot += (double) qq[(size_t) h * c.dim + e] * kk[e];
            acc += (no_relu ? dot : std::fmax(dot, 0.0)) * (unweighted ? 1.0 : (double) ww[h]);
        }
        return (float) acc;
    };
    CHECK(std::fabs(score_f32(q.data(), k.data(), w.data(), c.heads, c.dim) -
                    ref(q, k, w, false, false)) < 1e-4, "score_f32 is not the reference");
    CHECK(std::fabs(ref(q, k, w, true, false) - ref(q, k, w, false, false)) > 1e-3,
          "the relu is invisible - the scores would not catch its loss");
    CHECK(std::fabs(ref(q, k, w, false, true) - ref(q, k, w, false, false)) > 1e-3,
          "the head weights are invisible");

    // the int8 path against the f32 one over a batch of rows, by the family's rule (max |got - want| over the
    // largest |want|): one score can cancel to nothing and say nothing about the quantizer
    {
        const int rows = 64;
        std::vector<float> q((size_t) rows * c.heads * c.dim), w((size_t) rows * c.heads), score_f((size_t) rows),
            score_i((size_t) rows);
        for (float& v : q) v = nd(rng);
        for (float& v : w) v = nd(rng) * 0.2f;
        std::vector<std::int8_t> kc((size_t) c.dim);
        float ks = 0.0f;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> k((size_t) c.dim);
            for (float& v : k) v = nd(rng);
            quant_key(k.data(), c.dim, kc.data(), &ks);
            score_f[r] = score_f32(q.data() + (size_t) r * c.heads * c.dim, k.data(), w.data() + (size_t) r * c.heads,
                                   c.heads, c.dim);
            std::vector<std::int8_t> qc((size_t) c.heads * c.dim);
            std::vector<float> qs((size_t) c.heads * (c.dim / kActBlock));
            quant_act_q8(q.data() + (size_t) r * c.heads * c.dim, (int) (q.size() / rows), qc.data(), qs.data());
            score_i[r] = score_i8(qc.data(), qs.data(), kc.data(), ks, w.data() + (size_t) r * c.heads, c.heads,
                                  c.dim);
        }
        double worst = 0.0, big = 0.0;
        for (int r = 0; r < rows; ++r) {
            worst = std::fmax(worst, std::fabs((double) score_i[r] - score_f[r]));
            big = std::fmax(big, std::fabs((double) score_f[r]));
        }
        CHECK(worst / big < 1.5e-2, "the int8 scores are %.3g off over %d rows (bar 1.5e-2)", worst / big, rows);
        std::printf("the int8 path over %d rows: %.3g of the largest score\n", rows, worst / big);
    }
    {
        // exact by hand: one head, one block, codes 1 and 2 against a key of 3 and -1, both scales 1
        std::int8_t qa[32] = {1, 2}, kb[32] = {3, -1};
        const float one = 1.0f;
        CHECK(score_i8(qa, &one, kb, one, w.data(), 1, 32) == (1.0f * 3.0f + 2.0f * -1.0f) * one * w[0],
              "the int8 dot is not the codes' product sum");
    }
    // the causal end and the dense rule, on the matrix
    {
        const int T = 5, n0 = 3, n = n0 + T;
        std::vector<float> iq((size_t) T * c.heads * c.dim), ik((size_t) n * c.dim), iw((size_t) T * c.heads);
        for (float& v : iq) v = nd(rng);
        for (float& v : ik) v = nd(rng);
        for (float& v : iw) v = nd(rng);
        std::vector<float> score((size_t) T * n);
        index_scores_f32(iq.data(), ik.data(), iw.data(), n0, T, n, c.heads, c.dim, score.data());
        bool causal = true;
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < n; ++s) {
                const float v = score[(size_t) t * n + s];
                causal = causal && ((s < n0 + t + 1) == std::isfinite(v));
            }
        CHECK(causal, "the causal end is not -inf past position n0 + t");
        std::vector<int> picks((size_t) T * c.topk, -1), valid(T);
        std::vector<float> margin(T), scratch((size_t) n);
        for (int t = 0; t < T; ++t) valid[t] = n0 + t + 1;
        index_picks(score.data(), n, n0, T, c.topk, scratch.data(), picks.data(), margin.data());
        bool dense = true;
        for (int t = 0; t < T && n0 + t + 1 <= c.topk; ++t)
            for (int i = 0; i < n0 + t + 1; ++i) dense = dense && picks[(size_t) t * c.topk + i] == i;
        CHECK(dense, "a row of %d keys is not dense", n0 + T);
        bool padded = true;
        for (int t = 0; t < T; ++t)
            for (int i = n0 + t + 1; i < c.topk; ++i) padded = padded && picks[(size_t) t * c.topk + i] == -1;
        CHECK(padded, "the unused pick slots are not -1");
    }
    // LayerNorm: the mean and the variance of a known row, and the epsilon's place
    {
        std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f}, w(4, 1.0f), b(4, 0.0f), y(4);
        layer_norm(x.data(), w.data(), b.data(), 4, 0.0f, y.data());
        const double mean = 2.5, var = 1.25;
        double worst = 0.0;
        for (int i = 0; i < 4; ++i)
            worst = std::fmax(worst, std::fabs(y[i] - (float) ((x[i] - mean) / std::sqrt(var))));
        CHECK(worst < 1e-6, "layer_norm of {1,2,3,4} is off by %.3g", worst);
        std::vector<float> e(4, 0.0f);
        layer_norm(x.data(), w.data(), b.data(), 4, 1.0f, e.data());
        CHECK(std::fabs(e[0] - y[0] * std::sqrt(1.25) / std::sqrt(2.25)) < 1e-6, "the epsilon is not inside the sqrt");
    }
}

// F4 (PLAN-nemochonk-flash 4F row N0.5): the same library at Flash's indexer geometry, off the config -
// 8 heads x 128 (nemochonk.attention.indexer.head_count / .key_length) against Nano's 4 x 128, top-k 2048
// unchanged, and the head weights' scale 1 / sqrt(8 * 128) = 1 / sqrt(1024) instead of Nano's 1 / sqrt(512).
// The scores, the causal end, the picks and the int8 path are re-run at that geometry against the same f64
// reference the nano half uses, so a head count or a scale that only works at Nano's numbers fails here.
static void synth_flash() {
    const Config c = kFlash;
    CHECK(c.heads == 8 && c.dim == 128 && c.topk == 2048, "flash indexer %d %d %d", c.heads, c.dim, c.topk);
    // the plan's number, and the one that tells Flash from Nano
    CHECK(std::fabs(c.scale() - 1.0f / std::sqrt(1024.0f)) < 1e-9f, "flash scale %.9g", (double) c.scale());
    CHECK(std::fabs(kNano.scale() - 1.0f / std::sqrt(512.0f)) < 1e-9f, "nano scale %.9g", (double) kNano.scale());
    CHECK(c.scale() != kNano.scale(), "the scale did not move with the config");
    CHECK(key_bytes(c.dim) == 132 && kv_bytes(kAttnDimFlash) == 528, "flash store sizes %d %d",
          key_bytes(c.dim), kv_bytes(kAttnDimFlash));
    // section 3's Flash state: 13 DSA layers (12 trunk + the MTP) x 528 B K/V + 132 B keys a token
    const double kv_tok = (double) kAttnLayersFlash * kv_bytes(kAttnDimFlash);
    const double key_tok = (double) kAttnLayersFlash * key_bytes(c.dim);
    CHECK(kv_tok == 6864.0 && key_tok == 1716.0, "a flash token's state: %.0f B K/V, %.0f B keys", kv_tok, key_tok);
    CHECK(std::fabs((kv_tok + key_tok) * 1048576.0 / 1e9 - 8.997) < 0.01, "1M tokens: %.3f GB",
          (kv_tok + key_tok) * 1048576.0 / 1e9);

    std::mt19937 rng(8128);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // the scores at 8 x 128 against the f64 reference, with the head weights scaled by 1 / sqrt(1024)
    {
        const int rows = 32;
        std::vector<float> iq((size_t) rows * c.heads * c.dim), ik((size_t) c.dim), iw((size_t) rows * c.heads);
        for (float& v : iq) v = nd(rng);
        for (float& v : ik) v = nd(rng);
        for (float& v : iw) v = nd(rng) * c.scale();
        double worst = 0.0, big = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float* q = iq.data() + (size_t) r * c.heads * c.dim;
            const float* w = iw.data() + (size_t) r * c.heads;
            double acc = 0.0;
            for (int h = 0; h < c.heads; ++h) {
                double dot = 0.0;
                for (int e = 0; e < c.dim; ++e) dot += (double) q[(size_t) h * c.dim + e] * (double) ik[e];
                acc += std::fmax(dot, 0.0) * (double) w[h];
            }
            const float got = score_f32(q, ik.data(), w, c.heads, c.dim);
            worst = std::fmax(worst, std::fabs((double) got - acc));
            big = std::fmax(big, std::fabs(acc));
        }
        CHECK(big > 0 && worst / big < 1e-5, "flash score_f32 is %.3g off the f64 reference", worst / big);
        // the int8 path against the f32 one over the same rows, by the family's rule (the worst absolute
        // gap over the largest score - one score can cancel to nothing and say nothing about the quantizer)
        double wi = 0.0;
        for (int r = 0; r < rows; ++r) {
            const float* q = iq.data() + (size_t) r * c.heads * c.dim;
            const float* w = iw.data() + (size_t) r * c.heads;
            std::vector<std::int8_t> kc((size_t) c.dim);
            float ks = 0.0f;
            quant_key(ik.data(), c.dim, kc.data(), &ks);
            std::vector<std::int8_t> qc((size_t) c.heads * c.dim);
            std::vector<float> qs((size_t) c.heads * (c.dim / kActBlock));
            quant_act_q8(q, (int) (c.heads * c.dim), qc.data(), qs.data());
            const float sf = score_f32(q, ik.data(), w, c.heads, c.dim);
            const float si = score_i8(qc.data(), qs.data(), kc.data(), ks, w, c.heads, c.dim);
            wi = std::fmax(wi, std::fabs((double) si - (double) sf));
            big = std::fmax(big, std::fabs((double) sf));
        }
        CHECK(big > 0 && wi / big < 1.5e-2, "the flash int8 path is %.3g off the f32 one (bar 1.5e-2)", wi / big);
        std::printf("flash scores: 8 x 128, scale 1/sqrt(1024), f32 %.3g of the f64 reference, int8 %.3g\n",
                    worst / big, wi / big);
    }

    // the matrix and the picks at 8 x 128: the causal end, the dense rule, top-2048 over more keys
    {
        const int T = 4, n0 = 5, n = n0 + T;
        std::vector<float> iq((size_t) T * c.heads * c.dim), ik((size_t) n * c.dim), iw((size_t) T * c.heads);
        for (float& v : iq) v = nd(rng);
        for (float& v : ik) v = nd(rng);
        for (float& v : iw) v = nd(rng) * c.scale();
        std::vector<float> score((size_t) T * n);
        index_scores_f32(iq.data(), ik.data(), iw.data(), n0, T, n, c.heads, c.dim, score.data());
        bool causal = true;
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < n; ++s)
                causal = causal && ((s < n0 + t + 1) == std::isfinite(score[(size_t) t * n + s]));
        CHECK(causal, "flash: the causal end is not -inf past position n0 + t");
        std::vector<int> picks((size_t) T * c.topk, -1), valid(T);
        std::vector<float> margin(T), scratch((size_t) n);
        for (int t = 0; t < T; ++t) valid[t] = n0 + t + 1;
        index_picks(score.data(), n, n0, T, c.topk, scratch.data(), picks.data(), margin.data());
        bool dense = true;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < n0 + t + 1; ++i) dense = dense && picks[(size_t) t * c.topk + i] == i;
        CHECK(dense, "flash: a row of %d keys is not dense", n0 + T);
        // and past the top-k: 2048 of 4096, in position order, the reference's own set
        const int big = 4096;
        std::vector<float> s((size_t) big);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (float& v : s) v = u(rng);
        std::vector<int> out((size_t) c.topk, -1);
        std::vector<float> sc((size_t) big);
        float mg = 0.0f;
        const int w = select_picks(s.data(), big, c.topk, out.data(), &mg, sc.data());
        CHECK(w == c.topk, "flash: wrote %d picks, expected %d", w, c.topk);
        CHECK(std::is_sorted(out.begin(), out.begin() + w), "flash: the picks are not in position order");
        std::vector<int> want = rank_picks(s, c.topk);
        CHECK(std::equal(out.begin(), out.begin() + w, want.begin()), "flash: the top-2048 are not the reference's");
        std::printf("flash picks: 8 x 128, top-%d of %d, %d picks in position order\n", c.topk, big, w);
    }
}

// ---- the seam rule itself: a near-tie flip is explained, one our own scores rank is not
static void synth_flips() {
    const int topk = 4, nv = 10;
    // ours takes 3, theirs takes 9; the two score sets agree to 0.01 on both, and our own scores put 3 a hair
    // below 9 - the input moved, not the pick's math
    std::vector<int> own = {0, 1, 2, 3}, want = {0, 1, 2, 9};
    std::vector<float> s_own(nv, 0.0f), s_want(nv, 0.0f);
    s_own[3] = 2.90f;
    s_own[9] = 2.94f;
    s_want[3] = 2.91f;
    s_want[9] = 2.93f;
    std::vector<int> valid = {nv};
    PickSeam near_tie = pick_flips(own.data(), want.data(), 1, topk, s_own.data(), s_want.data(), nv, valid.data());
    CHECK(near_tie.flips == 1 && near_tie.bad == 0, "a 0.04 gap inside a 0.02 drift is not a near tie (%d, %d)",
          near_tie.flips, near_tie.bad);
    // the two score sets identical and our scores clearly preferring the position we kept: the flip is ours
    s_own[3] = 5.0f;
    s_own[9] = 1.0f;
    s_want[3] = 5.0f;
    s_want[9] = 1.0f;
    PickSeam real = pick_flips(own.data(), want.data(), 1, topk, s_own.data(), s_want.data(), nv, valid.data());
    CHECK(real.flips == 1 && real.bad == 1, "a pick our scores rank 4 above is not flagged (%d, %d)", real.flips,
          real.bad);
    // a real gap the two score sets' disagreement covers is still explained: the input moved
    s_own[3] = 5.0f;
    s_own[9] = 4.99f;
    s_want[3] = 5.05f;
    s_want[9] = 4.94f;
    PickSeam drift = pick_flips(own.data(), want.data(), 1, topk, s_own.data(), s_want.data(), nv, valid.data());
    CHECK(drift.flips == 1 && drift.bad == 0, "a 0.01 gap under a 0.1 drift is not explained (%d, %d)", drift.flips,
          drift.bad);
    // equal sets, whatever the order they are written in
    std::vector<int> other = {3, 2, 1, 0};
    PickSeam same = pick_flips(own.data(), other.data(), 1, topk, s_own.data(), s_want.data(), nv, valid.data());
    CHECK(same.flips == 0 && same.bad == 0, "a permuted equal set counts as a flip (%d, %d)", same.flips, same.bad);
    // the cells past a row's valid count are ignored (llama marks the future's cells, we mark them -1)
    std::vector<int> pad_own = {0, 1, 2, -1}, pad_want = {0, 1, 2, 7};
    std::vector<int> short_valid = {3};
    PickSeam padded = pick_flips(pad_own.data(), pad_want.data(), 1, topk, s_own.data(), s_want.data(), nv,
                                 short_valid.data());
    CHECK(padded.flips == 0 && padded.bad == 0, "an invalid cell is not ignored (%d, %d)", padded.flips, padded.bad);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        fixtures("f32", 1e-5);
        fixtures("mx", 1e-2);
        synth_picks();
        synth_stores();
        synth_scores();
        synth_flash();
        synth_flips();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_dsa_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}