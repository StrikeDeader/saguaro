// models/nemochonk/tests/mqa_test.cpp - the NemoChonk MQA library (kernels/mqa.hpp, kernels/mqa.cpp) against
// llama.cpp 3ea58b12's own attention seam on the tiny fixtures, and against the reference rule past them.
//
// Two halves.  The fixtures: the DSA blocks' q / K / V / picks through this library - the f32 core on the
// gathered rows (tight, against ref.py's kqv and llama.cpp's kqv_out) and the int8 store through mqa_decode (the
// NC BAR's 1.5e-2) - plus the store plumbing's bitwise identity with the core.  The synthetic half: the nano
// geometry the tiny model cannot reach - the f64 reference of ref.py's attention, the split-K merges against the
// sequential path, the ubatch > 64 rows (#35129's class: a row's answer depends on nothing but its own inputs),
// the prefill tiles, the dense / sparse rule, the scale and the max-subtraction the checks must be able to see,
// and the wrong readings the checks must be able to catch.
//
// F4 (PLAN-nemochonk-flash 4F row N0.6) adds synth_flash(): the same library at Flash's geometry off the
// config - 32 query heads over the one 256-wide K/V head, the scale computed by mqa_scale().
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace nemochonk::mqa;
using namespace nemochonk::ref;
namespace dsa = nemochonk::dsa;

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

// ref.py's dsa() attention over one row's gathered picked rows, in the reference's own f64 order: the scores
// divide by sqrt(dim), then the max, the exps, the sum, the normalised weights and the weighted V, f64 throughout
// and the output f32.  (The kernel multiplies by its f32 scale instead of dividing: for the dims this family
// runs - 64 and 256 - 1/sqrt is exact in f32, so the two agree to the f64 sums' own rounding.)
static void ref_attn(const float* q, const float* k, long long kstride, const float* v, long long vstride, int np,
                     int dim, float* out) {
    const double sd = std::sqrt((double) dim);
    std::vector<double> p((size_t) np);
    double m = -HUGE_VAL;
    for (int i = 0; i < np; ++i) {
        double dot = 0.0;
        for (int e = 0; e < dim; ++e) dot += (double) q[e] * (double) k[(size_t) i * (size_t) kstride + e];
        const double s = dot / sd;
        p[(size_t) i] = s;
        if (s > m) m = s;
    }
    double l = 0.0;
    for (int i = 0; i < np; ++i) {
        p[(size_t) i] = std::exp(p[(size_t) i] - m);
        l += p[(size_t) i];
    }
    for (int d = 0; d < dim; ++d) {
        double o = 0.0;
        for (int i = 0; i < np; ++i) o += (p[(size_t) i] / l) * (double) v[(size_t) i * (size_t) vstride + d];
        out[d] = (float) o;
    }
}

// the picked rows' K / V gathered side by side, the layout head_partial reads ([K dim][V dim] a row)
static void gather_f32(const float* K, const float* V, long long ks, long long vs, const int* picks, int np, int dim,
                       std::vector<float>& g) {
    g.resize((size_t) np * 2 * dim);
    for (int i = 0; i < np; ++i) {
        std::memcpy(g.data() + (size_t) i * 2 * dim, K + (size_t) picks[i] * (size_t) ks, dim * sizeof(float));
        std::memcpy(g.data() + (size_t) i * 2 * dim + dim, V + (size_t) picks[i] * (size_t) vs,
                    dim * sizeof(float));
    }
}

// the layer's int8 K/V store over n positions (quant_kv_token per row)
struct Store {
    std::vector<std::int8_t> code;
    std::vector<float> scale;
    int dim = 0, nb = 0;
};
static Store build_store(const float* K, const float* V, int n, int dim) {
    Store s;
    s.dim = dim;
    s.nb = dsa::kv_blocks(dim);
    s.code.resize((size_t) n * 2 * dim);
    s.scale.resize((size_t) n * 2 * s.nb);
    for (int t = 0; t < n; ++t)
        quant_kv_token(K + (size_t) t * dim, V + (size_t) t * dim, dim, s.code.data() + (size_t) t * 2 * dim,
                       s.scale.data() + (size_t) t * 2 * s.nb);
    return s;
}

// one head's answer through the library's own core: the partials over `splits` contiguous ranges, then the merge
static void core_head(const float* q, const std::vector<float>& g, int np, int dim, float scale, int splits,
                      float* out) {
    const int split_max = (np + splits - 1) / splits;
    std::vector<double> sc((size_t) splits * (size_t) split_max), parts((size_t) splits * (2 + dim));
    for (int s = 0; s < splits; ++s) {
        int lo = 0, hi = 0;
        split_range(np, splits, s, &lo, &hi);
        head_partial(q, g.data(), 2 * dim, g.data() + dim, 2 * dim, lo, hi, dim, scale,
                     sc.data() + (size_t) s * (size_t) split_max, parts.data() + (size_t) s * (2 + dim));
    }
    head_merge(splits, dim, parts.data(), out);
}

// np positions of [0, n) in ascending order, written at picks + off
static void random_picks(std::mt19937& rng, int n, int np, std::vector<int>& picks, size_t off) {
    std::vector<int> all((size_t) n);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::copy(all.begin(), all.begin() + np, picks.begin() + off);
    std::sort(picks.begin() + off, picks.begin() + off + np);
}

// ---- the tiny fixtures: this library's attention against llama.cpp's own kqv seam
static void fixtures(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();
    const int nh = (int) m.u("nemochonk.attention.head_count");
    const int hd = (int) m.u("nemochonk.attention.key_length");
    const int topk = (int) m.u("nemochonk.attention.indexer.top_k");
    CHECK(nh == 4 && hd == 64 && topk == 8 && T == 40, "%s: geometry nh=%d hd=%d topk=%d T=%zu", lay.c_str(), nh, hd,
          topk, T);
    const Config c{nh, hd, (float) (1.0 / std::sqrt((double) hd)), topk};

    for (const int il : {2, 5}) {
        const std::string s = std::to_string(il);
        const std::vector<float> q(g.at("ref.dsa_q-" + s).f);    // (T, nh, hd)
        const std::vector<float> K(g.at("ref.dsa_k-" + s).f);    // (T, hd)
        const std::vector<float> V(g.at("ref.dsa_v-" + s).f);    // (T, hd)
        const auto& topk_rec = g.at("ref.idx_topk-" + s);        // (T, topk), -1 past the picks
        const auto& kqv = g.at("ref.kqv-" + s);                  // (T, nh * hd)
        const auto& lkqv = g.at("llama.kqv_out-" + s);
        CHECK(topk_rec.dims.size() == 2 && topk_rec.dim(0) == T && topk_rec.dim(1) == (uint64_t) topk,
              "%s blk.%d: the picks record is not (T, topk)", lay.c_str(), il);
        CHECK(kqv.size() == T * (size_t) nh * hd && lkqv.size() == kqv.size(), "%s blk.%d: kqv's shape", lay.c_str(),
              il);

        std::vector<int> picks(T * (size_t) topk, -1), np(T);
        for (size_t t = 0; t < T; ++t) {
            int w = 0;
            for (int i = 0; i < topk; ++i) {
                const int p = topk_rec.i[t * (size_t) topk + i];
                if (p >= 0) picks[t * (size_t) topk + (size_t) w++] = p;
            }
            np[t] = w;
            CHECK(w >= 1 && w <= topk && w == (int) std::min((size_t) topk, t + 1), "%s blk.%d: row %zu's picks",
                  lay.c_str(), il, t);
        }

        // the f32 core on the gathered rows: the math alone, against ref.py's and llama.cpp's kqv
        std::vector<float> outA(T * (size_t) nh * hd), gg;
        std::vector<double> part(2 + hd), sc((size_t) topk);
        for (size_t t = 0; t < T; ++t) {
            gather_f32(K.data(), V.data(), hd, hd, picks.data() + t * (size_t) topk, np[t], hd, gg);
            for (int h = 0; h < nh; ++h) {
                head_partial(q.data() + (t * (size_t) nh + (size_t) h) * hd, gg.data(), 2 * hd, gg.data() + hd,
                             2 * hd, 0, np[t], hd, c.scale, sc.data(), part.data());
                head_merge(1, hd, part.data(), outA.data() + (t * (size_t) nh + (size_t) h) * hd);
            }
        }
        const Diff dr = diff(outA, kqv);
        CHECK(dr.rel() <= bar, "%s blk.%d: the f32 core is %.3g off ref.py's kqv (bar %.0e)", lay.c_str(), il,
              dr.rel(), bar);
        const Diff dl = diff(outA, lkqv);
        CHECK(dl.rel() <= bar, "%s blk.%d: the f32 core is %.3g off llama.cpp's kqv_out (bar %.0e)", lay.c_str(), il,
              dl.rel(), bar);

        // the int8 store through mqa_decode: the NC BAR's 1.5e-2 over both references, the splits' parity tight
        const Store st = build_store(K.data(), V.data(), (int) T, hd);
        std::vector<float> outB((size_t) T * nh * hd), outB3((size_t) T * nh * hd), outB8((size_t) T * nh * hd);
        mqa_decode(q.data(), st.code.data(), 2 * hd, st.scale.data(), 2 * st.nb, picks.data(), topk, np.data(),
                   (int) T, c, 1, outB.data());
        mqa_decode(q.data(), st.code.data(), 2 * hd, st.scale.data(), 2 * st.nb, picks.data(), topk, np.data(),
                   (int) T, c, 3, outB3.data());
        mqa_decode(q.data(), st.code.data(), 2 * hd, st.scale.data(), 2 * st.nb, picks.data(), topk, np.data(),
                   (int) T, c, 8, outB8.data());
        const Diff sr = diff(outB, kqv);
        CHECK(sr.rel() <= 1.5e-2, "%s blk.%d: the int8 store path is %.3g off ref.py's kqv (NC BAR 1.5e-2)",
              lay.c_str(), il, sr.rel());
        const Diff sl = diff(outB, lkqv);
        CHECK(sl.rel() <= 1.5e-2, "%s blk.%d: the int8 store path is %.3g off llama.cpp's kqv_out (NC BAR 1.5e-2)",
              lay.c_str(), il, sl.rel());
        const Diff p3 = diff(outB3.data(), outB.data(), outB.size());
        const Diff p8 = diff(outB8.data(), outB.data(), outB.size());
        CHECK(p3.rel() <= 1e-5 && p8.rel() <= 1e-5, "%s blk.%d: the splits move the answer by %.3g / %.3g",
              lay.c_str(), il, p3.rel(), p8.rel());

        // the plumbing: the core over the store's own dequantized rows IS mqa_decode's answer, bit for bit
        std::vector<float> Kd((size_t) T * hd), Vd((size_t) T * hd), outC((size_t) T * nh * hd);
        for (int t = 0; t < (int) T; ++t)
            dequant_kv_token(st.code.data() + (size_t) t * 2 * hd, st.scale.data() + (size_t) t * 2 * st.nb, hd,
                             Kd.data() + (size_t) t * hd, Vd.data() + (size_t) t * hd);
        for (size_t t = 0; t < T; ++t) {
            gather_f32(Kd.data(), Vd.data(), hd, hd, picks.data() + t * (size_t) topk, np[t], hd, gg);
            for (int h = 0; h < nh; ++h)
                core_head(q.data() + (t * (size_t) nh + (size_t) h) * hd, gg, np[t], hd, c.scale, 1,
                          outC.data() + (t * (size_t) nh + (size_t) h) * hd);
        }
        CHECK(outC == outB, "%s blk.%d: the store path is not the core's own arithmetic", lay.c_str(), il);
        std::printf("%s blk.%d: f32 core rel ref %.2e llama %.2e, int8 store rel ref %.2e llama %.2e, "
                    "splits %.2e/%.2e\n",
                    lay.c_str(), il, dr.rel(), dl.rel(), sr.rel(), sl.rel(), p3.rel(), p8.rel());
    }
}

// ---- the core's contracts past the fixtures: the split ranges, the empty partial, the workspace
static void synth_contracts() {
    for (int np : {1, 5, 64, 2047})
        for (int splits : {1, 3, 8, 64}) {
            int covered = 0;
            for (int s = 0; s < splits; ++s) {
                int lo = 0, hi = 0;
                split_range(np, splits, s, &lo, &hi);
                CHECK(lo >= 0 && lo <= hi && hi <= np, "np=%d splits=%d s=%d: range [%d,%d)", np, splits, s, lo, hi);
                covered += hi - lo;
                if (s + 1 < splits) {
                    int nlo = 0, nhi = 0;
                    split_range(np, splits, s + 1, &nlo, &nhi);
                    CHECK(nlo == hi, "np=%d splits=%d: the ranges do not tile", np, splits);
                }
            }
            CHECK(covered == np, "np=%d splits=%d: the ranges cover %d of %d", np, splits, covered, np);
        }
    double part[2 + 4] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    head_partial(nullptr, nullptr, 0, nullptr, 0, 3, 3, 4, 1.0f, nullptr, part);
    CHECK(part[0] == -HUGE_VAL && part[1] == 0.0 && part[2] == 0.0 && part[3] == 0.0 && part[4] == 0.0 &&
              part[5] == 0.0,
          "the empty partial is not (-inf, 0, 0...)");
    const Layout l = ws_layout(4, 16, 256, 2048, 8);
    CHECK(l.bytes == l.gathered + l.partials + l.scratch && l.gathered == (size_t) 4 * 2048 * 2 * 256 * 4 &&
              l.partials == (size_t) 4 * 16 * 8 * 258 * 8 && l.scratch == (size_t) 4 * 16 * 8 * 256 * 8,
          "the workspace layout: %zu + %zu + %zu != %zu", l.gathered, l.partials, l.scratch, l.bytes);
}

// ---- the synthetic battery on random data: the reference, the splits, the pins
static void synth_nano() {
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const Config c = kMqaNano;
    const int heads = c.heads, dim = c.dim;

    // the reference and the splits over rows of the nano geometry, on the store's own dequantized values
    const int rows = 5, n = 3000;
    const int nps[] = {1, 7, 33, 96, 2048};
    std::vector<float> K((size_t) n * dim), V((size_t) n * dim);
    for (float& v : K) v = nd(rng);
    for (float& v : V) v = nd(rng);
    const Store st = build_store(K.data(), V.data(), n, dim);
    std::vector<float> Kd((size_t) n * dim), Vd((size_t) n * dim);
    for (int t = 0; t < n; ++t)
        dequant_kv_token(st.code.data() + (size_t) t * 2 * dim, st.scale.data() + (size_t) t * 2 * st.nb, dim,
                         Kd.data() + (size_t) t * dim, Vd.data() + (size_t) t * dim);

    double worst_ref = 0.0, worst_split = 0.0, worst_store = 0.0;
    for (int np : nps) {
        std::vector<float> q((size_t) rows * heads * dim);
        for (float& v : q) v = nd(rng);
        std::vector<int> picks((size_t) rows * c.topk, -1), npv(rows, np);
        for (int r = 0; r < rows; ++r) random_picks(rng, n, np, picks, (size_t) r * c.topk);
        std::vector<float> out((size_t) rows * heads * dim), out2((size_t) rows * heads * dim);
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, npv.data(),
                   rows, c, 1, out.data());
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, npv.data(),
                   rows, c, 1, out2.data());
        CHECK(out == out2, "np=%d: the same run twice is not bitwise the same", np);
        for (int s : {2, 3, 5, 8, 17, 64}) {
            std::vector<float> outs((size_t) rows * heads * dim);
            mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk,
                       npv.data(), rows, c, s, outs.data());
            const Diff d = diff(outs.data(), out.data(), out.size());
            worst_split = std::fmax(worst_split, d.rel());
            CHECK(d.rel() <= 1e-6, "np=%d splits=%d: %.3g off the sequential path (bar 1e-6)", np, s, d.rel());
        }
        // the f64 reference over the gathered dequantized rows: the kernel's math, not the store's error
        std::vector<float> g, ref((size_t) rows * heads * dim);
        for (int r = 0; r < rows; ++r) {
            gather_f32(Kd.data(), Vd.data(), dim, dim, picks.data() + (size_t) r * c.topk, np, dim, g);
            for (int h = 0; h < heads; ++h)
                ref_attn(q.data() + ((size_t) r * heads + (size_t) h) * dim, g.data(), 2 * dim, g.data() + dim,
                         2 * dim, np, dim, ref.data() + ((size_t) r * heads + (size_t) h) * dim);
            const Diff dr = diff(out.data() + (size_t) r * heads * dim, ref.data() + (size_t) r * heads * dim,
                                 (size_t) heads * dim);
            worst_ref = std::fmax(worst_ref, dr.rel());
            CHECK(dr.rel() <= 1e-5, "np=%d row %d: %.3g off the f64 reference (bar 1e-5)", np, r, dr.rel());
        }
        // the store's fidelity: the reference over the unquantized rows must land within the NC BAR of the
        // quantized path
        std::vector<float> outr((size_t) rows * heads * dim);
        for (int r = 0; r < rows; ++r) {
            gather_f32(K.data(), V.data(), dim, dim, picks.data() + (size_t) r * c.topk, np, dim, g);
            for (int h = 0; h < heads; ++h)
                ref_attn(q.data() + ((size_t) r * heads + (size_t) h) * dim, g.data(), 2 * dim, g.data() + dim,
                         2 * dim, np, dim, outr.data() + ((size_t) r * heads + (size_t) h) * dim);
            const Diff d = diff(out.data() + (size_t) r * heads * dim, outr.data() + (size_t) r * heads * dim,
                                (size_t) heads * dim);
            worst_store = std::fmax(worst_store, d.rel());
            CHECK(d.rel() <= 1.5e-2, "np=%d row %d: the int8 store is %.3g off the f32 K/V (NC BAR 1.5e-2)", np, r,
                  d.rel());
        }
    }
    std::printf("synthetic: ref %.2e, splits %.2e, store %.2e\n", worst_ref, worst_split, worst_store);

    // the scale and the max-subtraction the checks must be able to see
    {
        const int np = 64;
        std::vector<float> q((size_t) heads * dim), g((size_t) 2 * np * dim), want((size_t) dim), got((size_t) dim);
        for (float& v : q) v = nd(rng);
        for (float& v : g) v = nd(rng);
        ref_attn(q.data(), g.data(), 2 * dim, g.data() + dim, 2 * dim, np, dim, want.data());
        // no scale: the scores 16x too large, the softmax a different shape - the check must see it
        std::vector<double> sc((size_t) np), part(2 + dim);
        head_partial(q.data(), g.data(), 2 * dim, g.data() + dim, 2 * dim, 0, np, dim, 1.0f, sc.data(), part.data());
        head_merge(1, dim, part.data(), got.data());
        const Diff noscale = diff(got.data(), want.data(), want.size());
        CHECK(noscale.rel() > 1e-3, "the scale is invisible (%.3g) - the checks would not catch its loss",
              noscale.rel());
        // the max-subtraction: one key's score at ~800 overflows exp without it
        std::vector<float> g2((size_t) 2 * np * dim);
        for (float& v : g2) v = nd(rng);
        for (int e = 0; e < dim; ++e) g2[e] = q[e] * 50.0f;   // row 0's dot = 50 * |q|^2, its score ~ 50 * 256 / 16
        std::vector<float> w2((size_t) dim), o2((size_t) dim);
        ref_attn(q.data(), g2.data(), 2 * dim, g2.data() + dim, 2 * dim, np, dim, w2.data());
        head_partial(q.data(), g2.data(), 2 * dim, g2.data() + dim, 2 * dim, 0, np, dim, c.scale, sc.data(),
                     part.data());
        head_merge(1, dim, part.data(), o2.data());
        const Diff d2 = diff(o2.data(), w2.data(), w2.size());
        bool finite = true;
        for (float v : o2) finite = finite && std::isfinite(v);
        CHECK(finite && d2.rel() <= 1e-5, "the max-subtraction case: finite=%d rel %.3g", (int) finite, d2.rel());
        // and without the subtraction the same row would overflow: the hazard the pin exists for
        double m = -HUGE_VAL;
        for (int i = 0; i < np; ++i) {
            double dot = 0.0;
            for (int e = 0; e < dim; ++e) dot += (double) q[e] * (double) g2[(size_t) i * 2 * dim + e];
            m = std::fmax(m, dot / std::sqrt((double) dim));
        }
        CHECK(m > 100.0, "the max-subtraction case's top score is only %.3g - it proves nothing", m);
        std::printf("the scale pin %.3g, the max-subtraction pin rel %.2e (top score %.3g)\n", noscale.rel(),
                    d2.rel(), m);
    }

    // the picks are respected: a sparse row differs from the same row read dense, and np = 0 writes zero
    {
        const int np = 33, n2 = 96;
        std::vector<float> q((size_t) heads * dim), K((size_t) n2 * dim), V((size_t) n2 * dim);
        for (float& v : q) v = nd(rng);
        for (float& v : K) v = nd(rng);
        for (float& v : V) v = nd(rng);
        const Store st = build_store(K.data(), V.data(), n2, dim);
        std::vector<int> picks((size_t) c.topk, -1), dense((size_t) c.topk, -1), npv = {np}, np_all = {n2};
        random_picks(rng, n2, np, picks, 0);
        std::iota(dense.begin(), dense.begin() + n2, 0);
        std::vector<float> sparse((size_t) heads * dim), dense_out((size_t) heads * dim), zero((size_t) heads * dim);
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, npv.data(),
                   1, c, 1, sparse.data());
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, dense.data(), c.topk,
                   np_all.data(), 1, c, 1, dense_out.data());
        const Diff dd = diff(sparse.data(), dense_out.data(), dense_out.size());
        CHECK(dd.rel() > 1e-3, "a %d-of-%d row reads dense (%.3g) - the picks would be invisible", np, n2, dd.rel());
        std::vector<int> none = {0};
        std::fill(sparse.begin(), sparse.end(), 7.0f);
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, none.data(),
                   1, c, 1, zero.data());
        bool all_zero = true;
        for (float v : zero) all_zero = all_zero && v == 0.0f;
        CHECK(all_zero, "an np = 0 row is not zero");
    }
}

// F4 (PLAN-nemochonk-flash 4F row N0.6): the same library at Flash's MQA geometry off the config - 32 query
// heads (nemochonk.attention.head_count) over the one 256-wide K/V head, top-2048 unchanged, the score scale
// mqa_scale(256) = 1 / sqrt(256) = 1/16 computed rather than spelled.  The references are the same f64
// transcription synth_nano uses, so a head count or a scale baked into the kernel fails here.
static void synth_flash() {
    const Config c = kMqaFlash;
    CHECK(c.heads == 32 && c.dim == 256 && c.topk == 2048, "flash mqa %d %d %d", c.heads, c.dim, c.topk);
    CHECK(c.scale == mqa_scale(256) && mqa_scale(256) == 0.0625f, "mqa_scale(256) = %g", (double) mqa_scale(256));
    CHECK(mqa_scale(64) == 0.125f && mqa_scale(128) != 0.0625f, "mqa_scale moves with the dim");
    CHECK(c.heads != kMqaNano.heads && c.scale == kMqaNano.scale,
          "the query heads moved with the config but the scale did not (both are the file's)");

    std::mt19937 rng(32256);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int heads = c.heads, dim = c.dim;
    const int rows = 3, n = 4200;
    const int nps[] = {1, 96, 2048};
    std::vector<float> K((size_t) n * dim), V((size_t) n * dim);
    for (float& v : K) v = nd(rng);
    for (float& v : V) v = nd(rng);
    const Store st = build_store(K.data(), V.data(), n, dim);
    std::vector<float> Kd((size_t) n * dim), Vd((size_t) n * dim);
    for (int t = 0; t < n; ++t)
        dequant_kv_token(st.code.data() + (size_t) t * 2 * dim, st.scale.data() + (size_t) t * 2 * st.nb, dim,
                         Kd.data() + (size_t) t * dim, Vd.data() + (size_t) t * dim);

    double worst_ref = 0.0, worst_split = 0.0;
    for (int np : nps) {
        std::vector<float> q((size_t) rows * heads * dim);
        for (float& v : q) v = nd(rng);
        std::vector<int> picks((size_t) rows * c.topk, -1), npv(rows, np);
        for (int r = 0; r < rows; ++r) random_picks(rng, n, np, picks, (size_t) r * c.topk);
        std::vector<float> out((size_t) rows * heads * dim);
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, npv.data(),
                   rows, c, 1, out.data());
        // the f64 reference over the gathered dequantized rows: the kernel's math, not the store's error
        std::vector<float> g, ref((size_t) rows * heads * dim);
        for (int r = 0; r < rows; ++r) {
            gather_f32(Kd.data(), Vd.data(), dim, dim, picks.data() + (size_t) r * c.topk, np, dim, g);
            for (int h = 0; h < heads; ++h)
                ref_attn(q.data() + ((size_t) r * heads + (size_t) h) * dim, g.data(), 2 * dim, g.data() + dim,
                         2 * dim, np, dim, ref.data() + ((size_t) r * heads + (size_t) h) * dim);
            const Diff dr = diff(out.data() + (size_t) r * heads * dim, ref.data() + (size_t) r * heads * dim,
                                 (size_t) heads * dim);
            worst_ref = std::fmax(worst_ref, dr.rel());
            CHECK(dr.rel() <= 1e-5, "flash np=%d row %d: %.3g off the f64 reference (bar 1e-5)", np, r, dr.rel());
        }
        // the split-K merges land on the sequential path
        for (int s : {2, 5, 17}) {
            std::vector<float> outs((size_t) rows * heads * dim);
            mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk,
                       npv.data(), rows, c, s, outs.data());
            const Diff d = diff(outs.data(), out.data(), out.size());
            worst_split = std::fmax(worst_split, d.rel());
            CHECK(d.rel() <= 1e-6, "flash np=%d splits=%d: %.3g off the sequential path (bar 1e-6)", np, s,
                  d.rel());
        }
        // and the head count is the config's: the same row read at Nano's 16 heads is a different answer
        Config nano = kMqaNano;
        std::vector<float> onano((size_t) heads * dim);
        const std::vector<int> npv1 = {np};
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk,
                   npv1.data(), 1, nano, 1, onano.data());
        const Diff dn = diff(onano.data(), out.data(), (size_t) heads * dim);
        CHECK(dn.rel() > 1e-3, "flash: 16 heads give the same answer as 32 (%.3g) - the head count is invisible",
              dn.rel());
        std::printf("flash mqa: %d heads x %d, np=%d, ref %.2e, splits %.2e\n", heads, dim, np, worst_ref,
                    worst_split);
    }
}

// ---- the rows dimension (#35129's class) and the prefill tiles: a row's answer depends on nothing but its own
// inputs, whatever the batch's shape
static void synth_ubatch() {
    std::mt19937 rng(35129);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const Config c = kMqaNano;
    const int heads = c.heads, dim = c.dim;

    auto setup = [&](int rows, int n, int np, std::vector<float>& q, Store& st, std::vector<int>& picks,
                     std::vector<int>& npv) {
        q.resize((size_t) rows * heads * dim);
        for (float& v : q) v = nd(rng);
        std::vector<float> K((size_t) n * dim), V((size_t) n * dim);
        for (float& v : K) v = nd(rng);
        for (float& v : V) v = nd(rng);
        st = build_store(K.data(), V.data(), n, dim);
        picks.resize((size_t) rows * c.topk, -1);
        npv.assign(rows, np);
        for (int r = 0; r < rows; ++r) random_picks(rng, n, np, picks, (size_t) r * c.topk);
    };
    auto decode = [&](const std::vector<float>& q, const Store& st, const std::vector<int>& picks,
                      const std::vector<int>& npv, int rows, int splits) {
        std::vector<float> out((size_t) rows * heads * dim);
        mqa_decode(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk, npv.data(),
                   rows, c, splits, out.data());
        return out;
    };

    // the batch and the single row, bit for bit: 64 against 65 against 129 rows, and 512 short ones
    for (auto [rows, np, splits] : {std::tuple{64, 96, 3}, std::tuple{65, 96, 3}, std::tuple{129, 96, 5},
                                    std::tuple{512, 17, 1}, std::tuple{65, 2048, 8}}) {
        std::vector<float> q;
        Store st;
        std::vector<int> picks, npv;
        setup(rows, np + 512, np, q, st, picks, npv);
        const std::vector<float> batch = decode(q, st, picks, npv, rows, splits);
        bool same = true;
        double worst = 0.0;
        for (int r = 0; r < rows; ++r) {   // every row alone, through the same entry
            const std::vector<float> q1(q.begin() + (size_t) r * heads * dim,
                                        q.begin() + (size_t) (r + 1) * heads * dim);
            const std::vector<int> p1(picks.begin() + (size_t) r * c.topk, picks.begin() + (size_t) (r + 1) * c.topk);
            const std::vector<int> n1 = {npv[r]};
            const std::vector<float> one = decode(q1, st, p1, n1, 1, splits);
            for (int i = 0; i < heads * dim; ++i) {
                const float a = one[(size_t) i], b = batch[(size_t) r * heads * dim + (size_t) i];
                if (a != b) same = false;
                worst = std::fmax(worst, std::fabs((double) a - (double) b));
            }
        }
        CHECK(same && worst == 0.0, "rows=%d np=%d splits=%d: a row moved in its batch (worst %.3g)", rows, np,
              splits, worst);
        std::printf("ubatch rows=%d np=%d splits=%d: %d rows bitwise the same alone and batched\n", rows, np, splits,
                    rows);
    }

    // the prefill tiles: the same answer at every tile, bit for bit, tiles across the 64-row line
    {
        const int rows = 130, np = 33;
        std::vector<float> q;
        Store st;
        std::vector<int> picks, npv;
        setup(rows, np + 64, np, q, st, picks, npv);
        const std::vector<float> seq = decode(q, st, picks, npv, rows, 1);
        for (int tile : {1, 7, 64, 65, 129, 256}) {
            std::vector<float> out((size_t) rows * heads * dim);
            mqa_prefill(q.data(), st.code.data(), 2 * dim, st.scale.data(), 2 * st.nb, picks.data(), c.topk,
                        npv.data(), rows, c, tile, out.data());
            CHECK(out == seq, "prefill tile=%d: not bitwise the sequential path", tile);
        }
        std::printf("prefill: 6 tiles of %d rows bitwise the sequential path\n", rows);
    }
}

// the launch shapes (N0.11): the table's size, the default being the kernels' own block, every entry a
// usable block (the shared reductions are sized kMqaBlock, so a block past it would overflow them), and
// the setter's clamp (the card batch cannot wedge the choice)
static void shape_table() {
    static_assert(kMqaNSHapes == 3, "the candidate table");
    static_assert(kMqaShapes[0].block == kMqaBlock, "constexpr");
    CHECK(kMqaShapes[0].block == kMqaBlock, "the default is the library's block");
    for (int i = 0; i < kMqaNSHapes; ++i)
        CHECK(kMqaShapes[i].block > 0 && kMqaShapes[i].block <= kMqaBlock, "the shapes are usable blocks");
    CHECK(mqa_shape().block == kMqaBlock, "the load-time default");
    mqa_set_shape(-1);
    CHECK(mqa_shape().block == kMqaBlock, "the setter clamps a negative index to the default");
    mqa_set_shape(kMqaNSHapes);
    CHECK(mqa_shape().block == kMqaBlock, "the setter clamps a past-the-table index to the default");
    mqa_set_shape(1);
    CHECK(mqa_shape().block == 128, "the setter selects");
    mqa_set_shape(0);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        shape_table();
        fixtures("f32", 1e-5);
        fixtures("mx", 1e-2);
        synth_contracts();
        synth_nano();
        synth_flash();
        synth_ubatch();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_mqa_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
