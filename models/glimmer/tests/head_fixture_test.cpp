// The head against the committed goldens: the golden's own result_norm through the head, at every
// seam of ref.py's head chain, on the tiny model and on the 2-block slice, at the 1e-5 bar the
// goldens are held to - logits_head (before the epilogue), logits_scaled (after the scale),
// logits / result_output (after the softcap) - plus the vocab split concatenated bitwise to the
// unsplit head and the runtime's sampler picking identically either way.
//
// The tiny GGUFs are F32, so this runs the f32-activation path (head) - the path ref.py's matmul is
// the reference for.  The q8_1 path runs at the format's own error, as linear_fixture_test's does.
// And the float accumulator path - the Metal contract (glimmer_linear_body.inc's GL_ACC at float): the
// dot and the tanh at float, held to the same 1e-5 bar on the tiny goldens.
//
// Usage: head_fixture_test [model.gguf] [golden.gld]  - the defaults are the committed tiny fixtures.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/kernels/head.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "saguaro/sample/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// gl0-4-shared moved the linear body's detail to maya::kernels::detail; the head's detail:: calls
// stay as the job wrote them.
namespace glimmer::kernels::detail {
using maya::kernels::detail::dot_f32_act;
using maya::kernels::detail::head_epilogue;
}  // namespace glimmer::kernels::detail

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

// One head run over the golden's result_norm: (rows, n_in) in, the window's cell-0 rows out.  The
// shard's weight pointer is advanced to its first row (head.hpp's contract: w is the member's rows,
// vocab_off places them in the window).
static std::vector<float> head_run(const Model& m, const std::vector<float>& x, int64_t rows,
                                   int64_t vocab_off, int64_t vocab_len, int64_t width, float scale,
                                   float cap) {
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t V = (int64_t) m.u("muse-glimmer.vocab_size");
    const int type = (int) m.type("output.weight");
    const std::size_t wr = weight_bytes(type, E, 1);
    const uint8_t* w = (const uint8_t*) m.raw("output.weight") + (std::size_t) vocab_off * wr;
    std::vector<float> win((size_t) rows * (size_t) width * (size_t) V, 0.0f);
    head(type, w, x.data(), win.data(), E, V, rows, width, vocab_off, vocab_len, scale, cap, nullptr);
    return win;
}

static void run(const Model& m, const Golden& g, const std::vector<int32_t>& toks, double bar,
                bool quant) {
    const int64_t T = (int64_t) toks.size();
    const int64_t V = (int64_t) m.u("muse-glimmer.vocab_size");
    const float scale = (float) m.f("muse-glimmer.logit_scale");
    const float cap = (float) m.f("muse-glimmer.final_logit_softcapping");
    CHECK(scale > 0.0f && cap > 0.0f, "the tiny model's head parameters: scale %g cap %g", scale, cap);

    const std::vector<float> x = g.at("llama.result_norm").f;
    CHECK(x.size() == (size_t) T * (size_t) m.u("muse-glimmer.embedding_length"), "result_norm's shape");

    if (!quant) {
        // before the epilogue: scale 1, cap off - the raw head output (logits_head)
        seam(g, head_run(m, x, T, 0, V, 1, 1.0f, 0.0f), "logits_head", bar);
        // after the scale, cap still off (logits_scaled)
        seam(g, head_run(m, x, T, 0, V, 1, scale, 0.0f), "logits_scaled", bar);
        // the full head (logits == result_output)
        const std::vector<float> full = head_run(m, x, T, 0, V, 1, scale, cap);
        seam(g, full, "logits", bar);
        seam(g, full, "result_output", bar);

        // the vocab TP split: 2-way and 4-way, each member's shard into the one window, concatenated
        // bitwise to the unsplit head.  A shard run writes its logits at [off, off + len) of each
        // row's V-sized span, so the copy takes them from there.
        for (int nsh : {2, 4}) {
            std::vector<float> split((size_t) T * (size_t) V, 0.0f);
            for (int s = 0; s < nsh; ++s) {
                const int64_t off = V * s / nsh, len = V * (s + 1) / nsh - off;
                const std::vector<float> part = head_run(m, x, T, off, len, 1, scale, cap);
                for (int64_t r = 0; r < T; ++r)
                    std::memcpy(split.data() + ((size_t) r * (size_t) V + (size_t) off),
                                part.data() + ((size_t) r * (size_t) V + (size_t) off), (size_t) len * 4);
            }
            CHECK(std::memcmp(full.data(), split.data(), full.size() * 4) == 0,
                  "the %d-way split does not concatenate bitwise", nsh);
        }

        // the runtime's sampler over a real LogitsWindow: identical picks either way, greedy and
        // sampled (top_k 64, temperature 1.0, seeded)
        saguaro::sample::LogitsWindow win{full.data(), (int) T, 1, (int) V, saguaro::sample::Where::kHost};
        saguaro::sample::Sampler sampler;
        std::vector<int32_t> pick((size_t) T);
        saguaro::sample::Params greedy;
        greedy.greedy = true;
        sampler.sample(win, {&greedy, 1}, nullptr, 0, pick);
        std::vector<int32_t> greedy_picks = pick;

        // the same window's logits re-run one row at a time (rows 1): the decode shape, same picks
        const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
        std::vector<int32_t> one_picks((size_t) T);
        for (int64_t r = 0; r < T; ++r) {
            const std::vector<float> row(x.data() + (size_t) r * (size_t) E,
                                         x.data() + (size_t) (r + 1) * (size_t) E);
            const std::vector<float> one = head_run(m, row, 1, 0, V, 1, scale, cap);
            saguaro::sample::LogitsWindow w1{one.data(), 1, 1, (int) V, saguaro::sample::Where::kHost};
            const std::span<int32_t> out1(one_picks.data() + r, 1);
            sampler.sample(w1, {&greedy, 1}, nullptr, 0, out1);
            CHECK(one_picks[(size_t) r] == greedy_picks[(size_t) r], "row %d: rows-1 pick differs",
                  (int) r);
        }

        saguaro::sample::Params sampled;
        sampled.temperature = 1.0f;
        sampled.top_k = 64;
        sampled.seed = 42;
        sampler.sample(win, {&sampled, 1}, nullptr, 0, pick);
        // the split-written window must sample identically: rebuild it through the library and sample
        std::vector<float> split((size_t) T * (size_t) V, 0.0f);
        for (int s = 0; s < 2; ++s) {
            const int64_t off = V * s / 2, len = V * (s + 1) / 2 - off;
            const std::vector<float> part = head_run(m, x, T, off, len, 1, scale, cap);
            for (int64_t r = 0; r < T; ++r)
                std::memcpy(split.data() + ((size_t) r * (size_t) V + (size_t) off),
                            part.data() + ((size_t) r * (size_t) V + (size_t) off), (size_t) len * 4);
        }
        saguaro::sample::LogitsWindow win_split{split.data(), (int) T, 1, (int) V,
                                                saguaro::sample::Where::kHost};
        std::vector<int32_t> split_picks((size_t) T);
        sampler.sample(win_split, {&sampled, 1}, nullptr, 0, split_picks);
        CHECK(pick == split_picks, "the sampled picks differ between the unsplit and split windows");
    } else {
        // the q8_1 activation path at the format's own error: quantise the golden's result_norm,
        // run the full head, and hold it to the softcapped golden
        const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
        std::vector<uint8_t> xq(q8_1_bytes(E, T));
        quantize_q8_1(x.data(), xq.data(), E, T, nullptr);
        std::vector<float> win((size_t) T * (size_t) V);
        head_q((int) m.type("output.weight"), m.raw("output.weight"), xq.data(), win.data(), E, V, T,
               1, 0, V, scale, cap, nullptr);
        seam(g, win, "logits", 0.1);
    }
}

// The float accumulator path - the Metal contract: the body's dot and the epilogue's tanh at float
// (what a build without a usable double picks), held to the goldens' 1e-5 bar on the tiny goldens.
// The body's templates instantiated at float - the very functions the default (double) build runs,
// one accumulator narrower.  The tiny model's head is F32, so this is the f32-activation path.
static void run_f32acc(const Model& m, const Golden& g, const std::vector<int32_t>& toks) {
    const int64_t T = (int64_t) toks.size();
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t V = (int64_t) m.u("muse-glimmer.vocab_size");
    const float scale = (float) m.f("muse-glimmer.logit_scale");
    const float cap = (float) m.f("muse-glimmer.final_logit_softcapping");
    const int type = (int) m.type("output.weight");
    if (type != 0) {
        // a quantised head's goldens do not exist yet (GL0.1's F1); the case is the F32 path's
        std::printf("glimmer_head_fixture_test: float accumulator skipped (head type %d, not F32)\n", type);
        return;
    }
    const std::vector<float> x = g.at("llama.result_norm").f;
    CHECK(x.size() == (size_t) T * (size_t) E, "result_norm's shape");

    const std::size_t wr = weight_bytes(type, E, 1);
    const uint8_t* w = m.raw("output.weight");
    const float inv_cap = head_inv_cap(cap);

    // logits_head: the raw dot (scale 1, cap off) - the float accumulator on its own
    std::vector<float> raw((size_t) T * (size_t) V);
    // the full head: the float dot and the float tanh (the model's own scale + cap)
    std::vector<float> full((size_t) T * (size_t) V);
    for (int64_t r = 0; r < T; ++r) {
        for (int64_t o = 0; o < V; ++o) {
            const float s = detail::dot_f32_act<float>(type, w + (size_t) o * wr, E,
                                                       x.data() + (size_t) r * E);
            raw[(size_t) r * (size_t) V + (size_t) o] =
                detail::head_epilogue<float>(s, 1.0f, 0.0f, 0.0f);
            full[(size_t) r * (size_t) V + (size_t) o] =
                detail::head_epilogue<float>(s, scale, cap, inv_cap);
        }
    }
    seam(g, raw, "logits_head", 1e-5);
    seam(g, full, "logits", 1e-5);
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
        run(m, g, toks, bar, false);
        std::printf("glimmer_head_fixture_test: %s, worst rel %.3g\n", model_path.c_str(), g_worst);

        // the float accumulator path (the Metal contract) at the same 1e-5 bar
        g_worst = 0.0;
        run_f32acc(m, g, toks);
        std::printf("glimmer_head_fixture_test: float accumulator, worst rel %.3g (bar 1e-5)\n", g_worst);

        // the same seams through the q8_1 activation path, at the format's own error
        g_worst = 0.0;
        run(m, g, toks, 0.1, true);
        std::printf("glimmer_head_fixture_test: q8_1 activations, worst rel %.3g (bar 0.1)\n", g_worst);

        // the committed 2-block slice: the head tensors are the trunk's, so the same goldens hold
        if (argc < 2) {
            g_worst = 0.0;
            const Model cut(fixture("tiny-glimmer.slice.gguf"));
            const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
            CHECK(cnb == 2, "slice block_count %lld", (long long) cnb);
            run(cut, g, toks, bar, false);
            std::printf("glimmer_head_fixture_test: %s, worst rel %.3g\n", "tiny-glimmer.slice.gguf",
                        g_worst);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_head_fixture_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
