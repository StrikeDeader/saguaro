// The chunked WY prefill against the tiny goldens (N0.4): every GDP block of the tiny model run through
// gdp_chunk_prefill in ONE call (T = 40 tokens = 16 + 16 + 8 chunks), driven by the golden's recorded
// inputs (ref.gdp_q / gdp_k / gdp_v / gdp_beta / gdp_g - the same seams nemochonk_gdp_fixture_test steps
// on), every token's core against ref.gdp_core and the final state against ref.gdp_state and llama.cpp
// 3ea58b12's own new_state.  The chunk form regrouped the recurrence, so this is the golden-level proof
// that the regrouping kept the math: the bars are the layouts' (the step test's core bar, 1e-5, and
// new_state's layout bar).
#include "nemochonk/ref/fixture.hpp"
#include "nemochonk/kernels/gdp_chunk.hpp"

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

// the golden's state (h, v, d) -> the library's (d, h, v), v fastest (gdp_fixture_test's helper)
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
    CHECK(h == 2 && d == 128 && v == 64 && conv == 4, "%s: geometry h=%lld d=%lld v=%lld conv=%lld",
          lay.c_str(), (long long) h, (long long) d, (long long) v, (long long) conv);
    CHECK(T == 40, "%s: the tiny goldens carry %zu tokens, expected 40", lay.c_str(), T);

    double w_core = 0, w_state = 0, w_llama = 0;
    const int blocks[] = {0, 1, 3, 4, 6};   // the tiny model's GDP blocks
    for (const int il : blocks) {
        const std::string s = "-" + std::to_string(il);
        // the golden's own inputs, in the library's (T, rows = 1, ...) layouts - the records are already
        // (T, h, d) / (T, r, h, d) / (T, r, h, v) / (T, r, h) / (T, h)
        const std::vector<float> gq = g.at("ref.gdp_q" + s).f;
        const std::vector<float> gk = g.at("ref.gdp_k" + s).f;
        const std::vector<float> gv = g.at("ref.gdp_v" + s).f;
        const std::vector<float> gb = g.at("ref.gdp_beta" + s).f;
        const std::vector<float> gg = g.at("ref.gdp_g" + s).f;
        CHECK(gq.size() == T * h * d && gk.size() == T * r * h * d && gv.size() == T * r * h * v &&
                  gb.size() == T * r * h && gg.size() == T * h,
              "%s%s: input record sizes", lay.c_str(), s.c_str());

        std::vector<float> state((size_t) d * h * v, 0.0f), o(T * h * v, 0.0f), ours;
        gdp_chunk_prefill(state.data(), gq.data(), gk.data(), gv.data(), gg.data(), gb.data(), o.data(),
                          sh, 1, (int64_t) T, GdpChunkTier::Fma, nullptr);
        seam(o, g.at("ref.gdp_core" + s), 1e-5, ("gdp_core" + s).c_str(), w_core);
        state_to_ours(state, ours, h, v, d);
        seam(ours, g.at("ref.gdp_state" + s), 1e-5, ("gdp_state" + s).c_str(), w_state);
        seam(ours, g.at("llama.new_state" + s), lay == "f32" ? 1e-5 : 1e-2,
             ("llama.new_state" + s).c_str(), w_llama);
    }

    worst(g_worst, std::fmax(w_core, std::fmax(w_state, w_llama)));
    std::printf("%s: chunked core %.2g state %.2g vs-llama %.2g\n", lay.c_str(), w_core, w_state, w_llama);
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
    std::printf("nemochonk_gdp_chunk_fixture_test: %d checks, %d failed, worst rel %.3g\n", g_checks,
                g_fail, g_worst);
    return g_fail ? 1 : 0;
}