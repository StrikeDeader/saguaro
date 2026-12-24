// The per-token INT8 activation path against the committed goldens (GL0.10): the GEMV / MMQ variants on the
// tiny model and the 2-block slice, each projection held two ways - against the golden at the FORMAT's own
// error bar (the per-token path quantises the activation, so like gl0-4's q8_1 pass this sits above 1e-5 and
// proves only that the quantised path lands near the golden at all), and against an independent float model of
// the per-token quantise at a tight bar (the library's quantize_act_i8 re-derived here, so the comparison is a
// check of the library's quantise on the real post-norm activations, not a tautology).  mmq_i8 is held to
// gemv_q_i8 bit for bit on every projection.  On the slice the per-token and q8_1 paths are each run through
// the output head and their next-token KL recorded (not judged - the G2 bar is the manager's).
//
// The tiny GGUFs are F32, so this runs the per-token path's DEQUANT half (weights F32, activations per-token
// INT8) - the integer weight walk (Q4_K / Q5_K / Q6_K / Q8_0) is tests/act_int8_test.cpp's on synthetic blocks,
// and the real Q4_K slice is the manager's (GL0.1's REPORT).  The attention core between attn_norm and
// attn_o_proj is GL0.3a's, so attn_o_proj is fed the golden's own attn_gated, exactly as linear_fixture_test
// is - the KL therefore isolates the activation format's effect on the projections and the head.  The fused
// entries' quantise halves (sandwich_i8's preq, swiglu_i8's actq, qkv_gate_i8's one quantise) are
// tests/act_int8_test.cpp's composition checks; this file runs them for their norms and residual.
//
// Usage: act_int8_fixture_test [model.gguf] [golden.gld]  - the defaults are the committed tiny fixtures.
#include "glimmer/ref/fixture.hpp"

#include "saguaro/kernels/glimmer_linear.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace glimmer::ref;
using namespace maya::kernels;

static int g_fail = 0, g_checks = 0;
static double g_worst_golden = 0.0, g_worst_model = 0.0;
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

// The activation path a projection runs: 0 the per-token INT8 path (GL0.10), 1 llama.cpp's q8_1 (gl0-4).
static const int kPerToken = 0, kQ8_1 = 1;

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

static void seam(const Golden& g, const std::vector<float>& got, const std::string& name, double bar,
                 double& worst) {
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
    worst = std::fmax(worst, d.rel());
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", name.c_str(), d.rel(), bar);
}

// The per-token quantise re-derived independently of the library (the float model's half): the row's amax in
// index order, the f32 scale amax / 127, the codes dividing it IN DOUBLE rounded half to even and clamped, the
// all-zero row's codes zero - glimmer_linear_body.inc's rule written out again here, so comparing it to the library's
// quantize_act_i8 on the real activations is a check, not a tautology.
static void ref_quantize(const float* x, std::vector<int8_t>& codes, float& scale, int64_t n) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    scale = amax / 127.0f;
    codes.assign((size_t) n, 0);
    if (scale == 0.0f) return;
    for (int64_t i = 0; i < n; ++i) {
        int q = (int) std::nearbyint((double) x[i] / (double) scale);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        codes[(size_t) i] = (int8_t) q;
    }
}

// The float model of one projection on the per-token path: the activation quantised per token, the F32 weight
// row exact, the activation expanded code * scale, the products accumulated in double ascending k.  On the F32
// tiny fixtures this is gemv_q_i8's dequant half's exact reference (the two land on it bit for bit).
static std::vector<float> ref_proj_i8(const W& w, const float* x, int64_t rows) {
    CHECK(w.type == 0, "the float model reads F32 weights, got type %d", w.type);
    std::vector<float> y((size_t) rows * (size_t) w.n_out), xa((size_t) w.n_in);
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<int8_t> codes;
        float scale = 0.0f;
        ref_quantize(x + (size_t) r * (size_t) w.n_in, codes, scale, w.n_in);
        for (int64_t j = 0; j < w.n_in; ++j) xa[(size_t) j] = (float) codes[(size_t) j] * scale;
        for (int64_t o = 0; o < w.n_out; ++o) {
            const float* wrow = (const float*) (w.p + (std::size_t) o * (std::size_t) w.n_in * 4);
            double s = 0.0;
            for (int64_t k = 0; k < w.n_in; ++k) s += (double) wrow[k] * (double) xa[(std::size_t) k];
            y[(size_t) r * (size_t) w.n_out + (std::size_t) o] = (float) s;
        }
    }
    return y;
}

// One projection through the library: the activation quantised for the path (per-token once, mmq_i8 held to
// gemv_q_i8 bit for bit; q8_1 as gl0-4's), then the GEMV.
static std::vector<float> proj_path(const W& w, const float* x, int64_t rows, int path) {
    std::vector<float> y((size_t) rows * (size_t) w.n_out);
    if (path == kPerToken) {
        std::vector<uint8_t> xq(act_i8_bytes(w.n_in, rows));
        quantize_act_i8(x, xq.data(), w.n_in, rows, nullptr);
        gemv_q_i8(w.type, w.p, xq.data(), y.data(), w.n_in, w.n_out, rows, nullptr);
        std::vector<float> ym(y.size());
        mmq_i8(w.type, w.p, xq.data(), ym.data(), w.n_in, w.n_out, rows, nullptr);
        CHECK(std::memcmp(y.data(), ym.data(), y.size() * 4) == 0, "mmq_i8 != gemv_q_i8 (n_out %lld)",
              (long long) w.n_out);
    } else {
        std::vector<uint8_t> xq(q8_1_bytes(w.n_in, rows));
        quantize_q8_1(x, xq.data(), w.n_in, rows, nullptr);
        gemv_q(w.type, w.p, xq.data(), y.data(), w.n_in, w.n_out, rows, nullptr);
    }
    return y;
}

// One layer's linear path on one activation path, returning the final l_out.  With check, every seam it owns
// is held against the golden (format bar); the per-token path's projections are also held against the float
// model (tight bar).  The attention core is the golden's: attn_o_proj reads the golden's own attn_gated.
static std::vector<float> pipeline(const Model& m, const Golden& g, const std::vector<int32_t>& toks,
                                   int64_t layers, int path, bool check, double bar_golden,
                                   double bar_model) {
    const int64_t T = (int64_t) toks.size();
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t FF = (int64_t) m.u("muse-glimmer.feed_forward_length");
    const float eps = (float) m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
    const float post_eps = 1e-8f;  // muse-glimmer.cpp's fixed post_norm_eps

    // hold one projection: the library's output against the golden (when the seam exists) and, for the
    // per-token path, against the independent float model.
    auto hold = [&](const W& w, const float* x, int64_t rows, const std::vector<float>& got,
                    const std::string& golden_seam) {
        if (!check) return;
        if (!golden_seam.empty()) seam(g, got, golden_seam, bar_golden, g_worst_golden);
        if (path == kPerToken) {
            const std::vector<float> ref = ref_proj_i8(w, x, rows);
            const Diff d = diff(got.data(), ref.data(), got.size());
            g_worst_model = std::fmax(g_worst_model, d.rel());
            CHECK(d.rel() <= bar_model, "%s vs the float model: rel %.3g > %.3g",
                  golden_seam.empty() ? "proj" : golden_seam.c_str(), d.rel(), bar_model);
        }
    };

    std::vector<float> x((size_t) T * (size_t) E);
    embd_norm((int) m.type("token_embd.weight"), m.raw("token_embd.weight"), toks.data(), eps, E, T,
              x.data(), nullptr);
    if (check) seam(g, x, "embd_norm", bar_golden, g_worst_golden);

    for (int64_t il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const std::string sfx = "-" + std::to_string(il);
        const std::vector<float> xin = x;

        std::vector<float> cur((size_t) T * (size_t) E);
        const std::vector<float> attn_norm_w = m.f32(p + "attn_norm.weight");
        rms_norm(x.data(), attn_norm_w.data(), eps, E, T, cur.data(), nullptr);
        if (check) seam(g, cur, "attn_norm" + sfx, bar_golden, g_worst_golden);

        const W wg = tw(m, p + "attn_gate.weight");
        const std::vector<float> gate = proj_path(wg, cur.data(), T, path);
        hold(wg, cur.data(), T, gate, "attn_gate_proj" + sfx);

        const std::vector<float> gated = g.at("llama.attn_gated" + sfx).f;
        const W wo = tw(m, p + "attn_output.weight");
        const std::vector<float> y = proj_path(wo, gated.data(), T, path);
        hold(wo, gated.data(), T, y, "attn_o_proj" + sfx);

        std::vector<float> pa((size_t) T * (size_t) E);
        const std::vector<float> post_attn_w = m.f32(p + "post_attention_norm.weight");
        rms_norm(y.data(), post_attn_w.data(), post_eps, E, T, pa.data(), nullptr);
        if (check) seam(g, pa, "attn_post_norm" + sfx, bar_golden, g_worst_golden);

        std::vector<float> res((size_t) T * (size_t) E), pn((size_t) T * (size_t) E);
        const std::vector<float> ffn_norm_w = m.f32(p + "ffn_norm.weight");
        if (path == kPerToken)
            sandwich_i8(y.data(), xin.data(), post_attn_w.data(), ffn_norm_w.data(), post_eps, eps,
                        res.data(), pn.data(), nullptr, E, T, nullptr);
        else
            sandwich(y.data(), xin.data(), post_attn_w.data(), ffn_norm_w.data(), post_eps, eps, res.data(),
                     pn.data(), nullptr, E, T, nullptr);
        if (check) {
            seam(g, res, "ffn_inp" + sfx, bar_golden, g_worst_golden);
            seam(g, pn, "ffn_norm" + sfx, bar_golden, g_worst_golden);
        }

        const W wu = tw(m, p + "ffn_up.weight"), wgt = tw(m, p + "ffn_gate.weight");
        const std::vector<float> up = proj_path(wu, pn.data(), T, path);
        const std::vector<float> gt = proj_path(wgt, pn.data(), T, path);
        hold(wu, pn.data(), T, up, "");
        hold(wgt, pn.data(), T, gt, "");
        std::vector<float> act((size_t) T * (size_t) FF);
        if (path == kPerToken)
            swiglu_i8(gt.data(), up.data(), act.data(), nullptr, FF, T, nullptr);
        else
            swiglu(gt.data(), up.data(), act.data(), nullptr, FF, T, nullptr);
        const W wd = tw(m, p + "ffn_down.weight");
        const std::vector<float> down = proj_path(wd, act.data(), T, path);
        hold(wd, act.data(), T, down, "ffn_out" + sfx);

        std::vector<float> pf((size_t) T * (size_t) E);
        const std::vector<float> post_ffw_w = m.f32(p + "post_ffw_norm.weight");
        rms_norm(down.data(), post_ffw_w.data(), post_eps, E, T, pf.data(), nullptr);
        if (check) seam(g, pf, "ffn_post_norm" + sfx, bar_golden, g_worst_golden);

        std::vector<float> lout((size_t) T * (size_t) E), discard((size_t) T * (size_t) E);
        if (path == kPerToken)
            sandwich_i8(down.data(), res.data(), post_ffw_w.data(), nullptr, post_eps, eps, lout.data(),
                        discard.data(), nullptr, E, T, nullptr);
        else
            sandwich(down.data(), res.data(), post_ffw_w.data(), nullptr, post_eps, eps, lout.data(),
                     discard.data(), nullptr, E, T, nullptr);
        if (check) seam(g, lout, "l_out" + sfx, bar_golden, g_worst_golden);
        x = lout;
    }
    return x;
}

// The output head: the final l_out through the weightless-shaped output norm and the vocab projection, then
// ref.py's logit_scale and softcap (tanh in double, as ref.py's head chain has it).  The head runs the same
// activation path as the rest, so the two paths' logits differ only by the activation format.
static std::vector<float> output_logits(const Model& m, const std::vector<float>& l_out, int64_t T,
                                        int path) {
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const float eps = (float) m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
    const float logit_scale = (float) m.f("muse-glimmer.logit_scale");
    const float softcap = (float) m.f("muse-glimmer.final_logit_softcapping");
    std::vector<float> norm((size_t) T * (size_t) E);
    const std::vector<float> out_norm_w = m.f32("output_norm.weight");
    rms_norm(l_out.data(), out_norm_w.data(), eps, E, T, norm.data(), nullptr);
    const W wout = tw(m, "output.weight");
    const std::vector<float> head = proj_path(wout, norm.data(), T, path);
    std::vector<float> logits(head.size());
    for (size_t i = 0; i < head.size(); ++i) {
        const float ls = head[i] * logit_scale;
        logits[i] = softcap > 0.0f ? (float) std::tanh((double) (ls * (1.0f / softcap))) * softcap : ls;
    }
    return logits;
}

// The mean per-token KL(softmax(per-token) || softmax(q8_1)) over the slice's tokens - how far the two
// activation formats move the next-token distribution.  Recorded, not judged (the G2 bar is the manager's).
static double kl_per_token(const std::vector<float>& p, const std::vector<float>& q, int64_t T,
                           int64_t V) {
    double total = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        const float* pr = p.data() + (size_t) t * (size_t) V;
        const float* qr = q.data() + (size_t) t * (size_t) V;
        double mp = -INFINITY, mq = -INFINITY;
        for (int64_t v = 0; v < V; ++v) {
            mp = std::fmax(mp, pr[v]);
            mq = std::fmax(mq, qr[v]);
        }
        double sp = 0.0, sq = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            sp += std::exp((double) pr[v] - mp);
            sq += std::exp((double) qr[v] - mq);
        }
        double kl = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double pp = std::exp((double) pr[v] - mp) / sp;
            const double qq = std::exp((double) qr[v] - mq) / sq;
            if (pp > 0.0) kl += pp * std::log(pp / qq);
        }
        total += kl;
    }
    return total / (double) T;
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
        const Golden g(gold_path);
        const Model m(model_path);
        const auto toks = g.tokens();
        const int64_t T = (int64_t) toks.size();
        const int64_t nb = (int64_t) m.u("muse-glimmer.block_count");

        // the tiny trunk: the per-token path's seams against the golden at the format bar and against the
        // float model at the tight bar
        pipeline(m, g, toks, nb, kPerToken, true, 0.1, 1e-6);
        std::printf("glimmer_act_int8_fixture_test: %s, %lld layers, golden worst rel %.3g (bar 0.1), "
                    "float-model worst rel %.3g (bar 1e-6)\n",
                    model_path.c_str(), (long long) nb, g_worst_golden, g_worst_model);

        if (argc < 2) {
            g_worst_golden = 0.0;
            g_worst_model = 0.0;
            const Model cut(fixture("tiny-glimmer.slice.gguf"));
            const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
            CHECK(cnb == 2, "slice block_count %lld", (long long) cnb);
            const std::vector<float> l_pt = pipeline(cut, g, toks, cnb, kPerToken, true, 0.1, 1e-6);
            std::printf("glimmer_act_int8_fixture_test: %s, %lld layers, golden worst rel %.3g (bar 0.1), "
                        "float-model worst rel %.3g (bar 1e-6)\n",
                        "tiny-glimmer.slice.gguf", (long long) cnb, g_worst_golden, g_worst_model);

            // the KL against the q8_1 path on the slice: both paths through the output head, the next-token
            // distribution's KL.  Recorded for the report; the G2 bar is the manager's.
            const int64_t V = (int64_t) cut.shape("output.weight")[1];
            const std::vector<float> l_q8 = pipeline(cut, g, toks, cnb, kQ8_1, false, 0.1, 1e-6);
            const std::vector<float> lg_pt = output_logits(cut, l_pt, T, kPerToken);
            const std::vector<float> lg_q8 = output_logits(cut, l_q8, T, kQ8_1);
            const double kl = kl_per_token(lg_pt, lg_q8, T, V);
            double worst_logit = 0.0;
            for (size_t i = 0; i < lg_pt.size(); ++i)
                worst_logit = std::fmax(worst_logit, std::fabs((double) lg_pt[i] - lg_q8[i]));
            std::printf("glimmer_act_int8_fixture_test: slice KL(per-token || q8_1) %.3g nats over %lld "
                        "tokens, worst |logit diff| %.3g (recorded, not judged)\n",
                        kl, (long long) T, worst_logit);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_act_int8_fixture_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}