// models/nemochonk/tests/model_seams.cpp - nemochonk_model_seams: G1's bisection on a card.  One read of a tiny
// golden's prompt through the Model with the seam tap on; every seam the golden carries (ref.<name>, else
// llama.<name>) compared row-wise, printed in pass order: the first seam past the bar is the broken op.
//   nemochonk_model_seams <pack.gguf> <golden.ncg> [bar]
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: nemochonk_model_seams <pack.gguf> <golden.ncg> [bar]\n");
        return 2;
    }
    const double bar = argc > 3 ? std::atof(argv[3]) : 0.01;
    const nemochonk::ref::Golden g(argv[2]);
    const std::vector<int32_t> tok = g.tokens();
    sm::ModelConfig cfg;
    cfg.pack = argv[1];
    NcOptions opt;
    opt.kv_f32_ref = !std::getenv("NC_SEAMS_I8");
    opt.keys_f32_ref = std::getenv("NC_SEAMS_I8") && std::getenv("NC_SEAMS_F32_KEYS");
    // the bisection's switches: NC_SEAMS_NO_CHUNK=1 (token-step GDP recurrence), NC_SEAMS_NO_SEQCONV=1 (token-step conv)
    if (const char* e = std::getenv("NC_SEAMS_NO_CHUNK")) opt.gdp_chunk = *e != '1';
    if (const char* e = std::getenv("NC_SEAMS_VRAM_EXPERTS")) opt.residency = true, opt.res.vram_experts = std::atoll(e);
    if (const char* e = std::getenv("NC_SEAMS_GDP_TIER")) opt.gdp_tier = std::atoi(e);
    if (const char* e = std::getenv("NC_SEAMS_NO_SEQCONV")) opt.seq_conv = *e != '1';
    NcModel m(cfg, opt);
    sm::Status st = m.bind({});
    if (!st.ok) {
        std::fprintf(stderr, "bind: %s\n", st.message.c_str());
        return 1;
    }
    int bad = 0, first = 1;
    m.set_tap([&](const std::string& name, const float* p, size_t n) {
        std::string key = g.has("ref." + name) ? "ref." + name : g.has("llama." + name) ? "llama." + name : "";
        if (key.empty()) return;
        const auto& w = g.at(key).f;
        std::vector<float> h(n);
        dev::d2h(h.data(), p, n * 4);
        if (g.at(key).is_int) {   // the picks: each row's set against the golden's
            const auto& wi = g.at(key).i;
            const size_t rows = (size_t) g.at(key).dims[0], k = wi.size() / std::max<size_t>(rows, 1);
            size_t diff = 0, first_row = rows;
            for (size_t r = 0; r < rows && r * k < n; ++r) {
                std::vector<int> a, b2;
                for (size_t j = 0; j < k; ++j) {
                    if (h[r * k + j] >= 0) a.push_back((int) h[r * k + j]);
                    if (wi[r * k + j] >= 0) b2.push_back(wi[r * k + j]);
                }
                std::sort(a.begin(), a.end());
                std::sort(b2.begin(), b2.end());
                if (a != b2) diff++, first_row = std::min(first_row, r);
            }
            std::printf("%-28s %zu of %zu rows pick another set (first row %zu)\n", name.c_str(), diff, rows, first_row);
            bad += diff > 0;
            return;
        }
        if (w.size() != n) {
            std::printf("%-28s size %zu vs golden %zu\n", name.c_str(), n, w.size());
            return;
        }
        const size_t rows = (size_t) g.at(key).dims[0], cols = n / rows;
        double worst = 0;
        size_t wr = 0;
        for (size_t r = 0; r < rows; ++r) {
            double num = 0, den = 0;
            for (size_t c = 0; c < cols; ++c) {
                const double d = (double) h[r * cols + c] - w[r * cols + c];
                num += d * d;
                den += (double) w[r * cols + c] * w[r * cols + c];
            }
            double rel = std::sqrt(num / std::max(den, 1e-30));
            if (rel != rel) rel = 1e30;   // a NaN row
            if (rel > worst) worst = rel, wr = r;
        }
        if (std::getenv("NC_SEAMS_ROWS") && name == std::getenv("NC_SEAMS_ROWS"))
            for (size_t r = 0; r < rows; ++r) {
                double num = 0, den = 0;
                for (size_t c = 0; c < cols; ++c) {
                    const double d = (double) h[r * cols + c] - w[r * cols + c];
                    num += d * d, den += (double) w[r * cols + c] * w[r * cols + c];
                }
                std::printf("  row %zu rel %.3g\n", r, std::sqrt(num / std::max(den, 1e-30)));
            }
        const bool b = worst > bar;
        bad += b;
        std::printf("%-28s rel %.3g (row %zu)%s\n", name.c_str(), worst, wr, b && first ? "   <- first past the bar" : "");
        if (b) first = 0;
    });
    std::vector<float> lg;
    st = m.prefill_logits(
        [&] {
            sm::SeqView v;
            static PartArena a;
            a.alloc(m.layout(), (int64_t) tok.size() + 8);
            v.conv = 1;
            v.kv = a.kv();
            return v;
        }(),
        tok, lg);
    if (!st.ok) {
        std::fprintf(stderr, "prefill: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("%d seams past %.3g\n", bad, bar);
    return bad ? 1 : 0;
}
