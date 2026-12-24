// The GDP kernel library against the tiny goldens (N0.3): every GDP block of the tiny model run through
// the library's kernels, driven by the golden's recorded inputs (ref.gdp_qkv / q / k / v / beta / g /
// gate / core) and the tiny GGUF's own weights, compared against the goldens' ref.* seams (ref.py, held
// to llama.cpp 3ea58b12 at every seam by nemochonk_ref_test) and llama.cpp's own new_state.
//
// The step runs on the golden's q/k/v/beta/g directly, so its bars measure the kernel's f32 recurrence
// against ref.py's f64 one; the front-end checks (conv, l2, beta gate, decay prep, gated norm + wo)
// carry the projection drift too and use the layout's bar for the llama.cpp comparisons.
#include "nemochonk/ref/fixture.hpp"
#include "nemochonk/kernels/gdp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::ref;
using namespace nemochonk::kernels;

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

static double g_worst = 0;
static void worst(double& slot, double v) { if (v > slot) slot = v; }

// x (T, in) times W (out, in) with W's activation rounding: llama.cpp's mul_mat on the CPU
// (the same helper ref_fixture_test.cpp uses)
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
            for (size_t k = 0; k < in; ++k) s += (double) W[o * in + k] * xr[r * in + k];
            y[r * out + o] = (float) s;
        }
    return y;
}

// the golden's state (h, v, d) -> the library's (d, h, v), v fastest
static void state_to_ours(const std::vector<float>& want, std::vector<float>& got, int64_t h, int64_t v,
                          int64_t d) {
    got.resize((size_t) d * h * v);
    for (int64_t hh = 0; hh < h; ++hh)
        for (int64_t j = 0; j < v; ++j)
            for (int64_t i = 0; i < d; ++i)
                got[(size_t) (i * h + hh) * v + j] = want[(size_t) (hh * v + j) * d + i];
}

static void seam(const std::vector<float>& got, const Array& want, double bar, const char* what,
                 double& worst_slot) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    const Diff d = diff(got.data(), want.f.data(), got.size());
    CHECK(!d.finite_mismatch && d.rel() <= bar, "%s: rel %.3g > %.3g", what, d.rel(), bar);
    worst(worst_slot, d.rel());
}

static void layout(const std::string& lay) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();

    const int64_t h = (int64_t) m.u("nemochonk.ssm.group_count");
    const int64_t d = (int64_t) m.u("nemochonk.ssm.state_size");
    const int64_t v = (int64_t) m.u("nemochonk.ssm.inner_size") / h;
    const int64_t conv = (int64_t) m.u("nemochonk.ssm.conv_kernel");
    const int64_t r = 3;   // the plan pins num_householder = 3; geometry.from_params rejects any other
    const GdpShapes sh{d, h, v, r, conv};
    const int64_t C = gdp_channels(sh);
    const double eps = m.f("nemochonk.attention.layer_norm_rms_epsilon");
    double lo = 0.0;
    bool has_floor = false;
    try {
        lo = m.f("nemochonk.ssm.decay_min");   // f() throws when the key is absent
        has_floor = lo < 0.0;                  // ref.py clips only when the bound is negative
    } catch (const std::exception&) {
    }
    CHECK(h == 2 && d == 128 && v == 64 && conv == 4 && C == 1408,
          "%s: geometry h=%lld d=%lld v=%lld conv=%lld C=%lld", lay.c_str(), (long long) h,
          (long long) d, (long long) v, (long long) conv, (long long) C);

    double w_conv = 0, w_qk = 0, w_step = 0, w_state = 0, w_llama = 0, w_norm = 0;
    const int blocks[] = {0, 1, 3, 4, 6};   // the tiny model's GDP blocks
    for (const int il : blocks) {
        const std::string s = "-" + std::to_string(il);
        // ---- the conv front end: the golden's qkv columns through conv_step + silu
        const std::vector<float> qkv = g.at("ref.gdp_qkv" + s).f;
        const std::vector<float> kW = m.f32("blk." + std::to_string(il) + ".ssm_conv1d.weight");
        std::vector<float> cs((size_t) (conv - 1) * C, 0.0f), mixed(T * C), cout((size_t) C);
        for (size_t t = 0; t < T; ++t) {
            gdp_conv_step(cs.data(), qkv.data() + t * C, kW.data(), cout.data(), 1, C, conv, nullptr);
            gdp_silu_inplace(cout.data(), C, nullptr);
            std::memcpy(mixed.data() + t * C, cout.data(), C * sizeof(float));
        }
        seam(mixed, g.at("ref.gdp_mixed" + s), 1e-5, ("gdp_mixed" + s).c_str(), w_conv);
        // the final conv state is the last conv-1 qkv rows, copied: bitwise
        {
            std::vector<float> want((size_t) (conv - 1) * C);
            for (int64_t i = 0; i < conv - 1; ++i)
                for (int64_t c = 0; c < C; ++c)
                    want[i * C + c] = qkv[(T - (conv - 1) + i) * C + c];
            CHECK(std::equal(cs.begin(), cs.end(), want.begin()),
                  "%s: gdp_conv_state%s is not the last %lld qkv rows, bitwise", lay.c_str(), s.c_str(),
                  (long long) (conv - 1));
        }

        // ---- q / k / v out of the mixed columns: the l2 norms against the golden's
        std::vector<float> q(T * h * d), k(T * r * h * d), vv(T * r * h * v);
        for (size_t t = 0; t < T; ++t) {
            std::memcpy(q.data() + t * h * d, mixed.data() + t * C, (size_t) h * d * sizeof(float));
            std::memcpy(k.data() + t * r * h * d, mixed.data() + t * C + h * d,
                        (size_t) r * h * d * sizeof(float));
            std::memcpy(vv.data() + t * r * h * v, mixed.data() + t * C + h * d * (1 + r),
                        (size_t) r * h * v * sizeof(float));
        }
        gdp_l2_norm(q.data(), T * h, d, 1e-6, nullptr);
        gdp_l2_norm(k.data(), T * r * h, d, 1e-6, nullptr);
        seam(q, g.at("ref.gdp_q" + s), 1e-5, ("gdp_q" + s).c_str(), w_qk);
        seam(k, g.at("ref.gdp_k" + s), 1e-5, ("gdp_k" + s).c_str(), w_qk);
        seam(vv, g.at("ref.gdp_v" + s), 1e-5, ("gdp_v" + s).c_str(), w_qk);

        // ---- beta and the decay's pre-exp value: the projections from the golden attn_norm
        const std::vector<float> x = g.at("ref.attn_norm" + s).f;
        {
            std::vector<float> braw = mm(m, "blk." + std::to_string(il) + ".ssm_beta.weight", x, T);
            gdp_beta_gate(braw.data(), braw.size(), nullptr);
            seam(braw, g.at("ref.gdp_beta" + s), 1e-5, ("gdp_beta" + s).c_str(), w_qk);
        }
        std::vector<float> gg(T * h);
        {
            std::vector<float> raw = mm(m, "blk." + std::to_string(il) + ".ssm_alpha.weight", x, T);
            const std::vector<float> bias = m.f32("blk." + std::to_string(il) + ".ssm_dt.bias");
            const std::vector<float> alog = m.f32("blk." + std::to_string(il) + ".ssm_a.weight");
            gdp_decay_prep(gg.data(), raw.data(), bias.data(), alog.data(), T, h, lo, has_floor,
                           nullptr);
            seam(gg, g.at("ref.gdp_g" + s), 1e-5, ("gdp_g" + s).c_str(), w_qk);
        }

        // ---- the step: T tokens on the golden's own q / k / v / beta / g, per-token core and the
        // final state against ref.gdp_state and llama.cpp's new_state
        const std::vector<float> gq = g.at("ref.gdp_q" + s).f;      // already L2-normalised
        const std::vector<float> gk = g.at("ref.gdp_k" + s).f;
        const std::vector<float> gv = g.at("ref.gdp_v" + s).f;
        const std::vector<float> gb = g.at("ref.gdp_beta" + s).f;
        const std::vector<float> ggld = g.at("ref.gdp_g" + s).f;
        std::vector<float> state((size_t) d * h * v, 0.0f), o((size_t) h * v), ours,
            cores(T * h * v);
        for (size_t t = 0; t < T; ++t) {
            gdp_step(state.data(), gq.data() + t * h * d, gk.data() + t * r * h * d,
                     gv.data() + t * r * h * v, ggld.data() + t * h, gb.data() + t * r * h, o.data(),
                     sh, 1, nullptr, 0, nullptr);
            std::memcpy(cores.data() + t * h * v, o.data(), (size_t) h * v * sizeof(float));
        }
        seam(cores, g.at("ref.gdp_core" + s), 1e-5, ("gdp_core" + s).c_str(), w_step);
        state_to_ours(state, ours, h, v, d);
        seam(ours, g.at("ref.gdp_state" + s), 1e-5, ("gdp_state" + s).c_str(), w_state);
        seam(ours, g.at("llama.new_state" + s), lay == "f32" ? 1e-5 : 1e-2,
             ("llama.new_state" + s).c_str(), w_llama);

        // ---- the gated norm + wo: the golden's core and gate through out_norm, then the projection
        const std::vector<float> norm_w = m.f32("blk." + std::to_string(il) + ".ssm_norm.weight");
        std::vector<float> normed(T * h * v);
        gdp_out_norm(g.at("ref.gdp_core" + s).f.data(), g.at("ref.gdp_gate" + s).f.data(), norm_w.data(),
                     normed.data(), T, sh, (float) eps, nullptr);
        const std::vector<float> y =
            mm(m, "blk." + std::to_string(il) + ".attn_output.weight", normed, T);
        seam(y, g.at("ref.mixer_out" + s), lay == "f32" ? 1e-5 : 1e-2,
             ("mixer_out" + s).c_str(), w_norm);
    }

    worst(g_worst, std::fmax(w_conv, std::fmax(w_qk, std::fmax(w_step, std::fmax(w_state,
                                                             std::fmax(w_llama, w_norm))))));
    std::printf("%s: gdp conv %.2g qkv %.2g step %.2g state %.2g vs-llama %.2g norm+wo %.2g\n", lay.c_str(),
                w_conv, w_qk, w_step, w_state, w_llama, w_norm);
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        layout("f32");
        layout("mx");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_gdp_fixture_test: %d checks, %d failed, worst rel %.3g\n", g_checks, g_fail,
                g_worst);
    return g_fail ? 1 : 0;
}