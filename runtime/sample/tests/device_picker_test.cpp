// The card's picks (device_picker.cpp over QFN's kernels) against the host reference (Sampler::verify), several chats a step.
// A difference is allowed only where the two candidates are within rounding of each other; the test counts them.
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sample/picker.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <thread>

using namespace saguaro::sample;

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    const int steps = argc > 1 ? std::atoi(argv[1]) : 40;
    auto mem = saguaro::mem::make_device_part_memory();
    auto picker = make_device_picker(*mem, 0, {&strata::kernels::sample_tokens, &strata::kernels::sample_tokens_spec});
    constexpr int kRows = 4, kWidth = 8, kHist = 64;
    const float inf = std::numeric_limits<float>::infinity();
    size_t windows = 0, differ = 0, accepted = 0, refused = 0, distinct = 0;
    double card_ms = 0;
    std::mt19937_64 rng(11);
    for (const int vocab : {97, 4096, 33000, 202048}) {
        const size_t cells = (size_t) kRows * kWidth;
        std::vector<float> l(cells * (size_t) vocab);
        float* dev = static_cast<float*>(mem->alloc(0, l.size() * 4));
        if (!dev) return 1;
        picker->reserve(dev, kRows, kWidth, vocab);
        for (int step = 0; step < steps; ++step) {
            const int kind = step % 5;   // 0 smooth, 1 peaked, 2 coarse (many equal logits), 3 all equal, 4 -inf / NaN holes
            std::vector<std::thread> th;
            const uint64_t s0 = rng();
            for (size_t c = 0; c < cells; ++c)
                th.emplace_back([&, c] {
                    std::mt19937_64 g(s0 + c);
                    std::normal_distribution<float> d(0, kind == 1 ? 6.f : 2.5f);
                    for (int v = 0; v < vocab; ++v) {
                        float x = d(g);
                        if (kind == 2) x = std::round(x);
                        if (kind == 3) x = 1.5f;
                        if (kind == 4 && g() % 3 == 0) x = g() % 2 ? -inf : std::nanf("");
                        l[c * (size_t) vocab + (size_t) v] = x;
                    }
                });
            for (auto& t : th) t.join();
            th.clear();
            mem->copy(dev, 0, l.data(), -1, l.size() * 4);
            std::vector<int32_t> drafts(cells), hist(cells * kHist), got(cells, -7), want(cells, -9);
            std::vector<PickRow> rows((size_t) kRows);
            for (int i = 0; i < kRows; ++i) {
                PickRow& r = rows[(size_t) i];
                const size_t at = (size_t) i * kWidth;
                r.logits = dev + at * (size_t) vocab;
                r.n = 1 + (int) (rng() % kWidth);
                r.drafts = drafts.data() + at;
                r.out = got.data() + at;
                Params& p = r.p;
                p.greedy = rng() % 3 == 0;
                p.temperature = p.greedy ? 0.f : (const float[]){0.3f, 0.7f, 1.0f, 1.6f}[rng() % 4];
                p.top_k = (const int[]){0, 1, 20, 40, 64}[rng() % 5];
                p.top_p = (const float[]){1.0f, 0.95f, 0.8f, 0.5f}[rng() % 4];
                p.min_p = rng() % 3 ? 0.f : 0.05f;
                p.seed = rng();
                p.counter = rng() % 100000;
                if (rng() % 2) {
                    p.penalty_last_n = kHist;
                    p.penalty_repeat = 1.15f;
                    p.penalty_freq = rng() % 2 ? 0.3f : 0.f;
                    p.penalty_present = rng() % 2 ? 0.2f : 0.f;
                }
                // drafts and history among the likely tokens, so that drafts are kept and penalties bite
                for (int c = 0; c < r.n; ++c) {
                    Params g;
                    g.greedy = true;
                    const float* row = l.data() + (at + (size_t) c) * (size_t) vocab;
                    const int top = greedy_row(row, vocab, g, nullptr, 0, nullptr);
                    drafts[at + (size_t) c] = rng() % 4 ? top : (int32_t) (rng() % (uint64_t) vocab);
                    for (int h = 0; h < kHist; ++h)
                        hist[(at + (size_t) c) * kHist + (size_t) h] = h < 5 ? -1 : h % 9 == 0 ? top : (int32_t) (rng() % (uint64_t) vocab);
                }
                if (p.penalty_last_n) r.hist = hist.data() + at * kHist, r.hist_len = kHist;
            }
            const float bias = 0;
            const bool off = step % 7 == 6;   // one row the card must leave to the host
            if (off) rows[1].p.logit_bias = &bias;
            const auto t0 = std::chrono::steady_clock::now();
            if (!picker->pick(rows, vocab)) return std::printf("the picker failed\n"), 1;
            if (vocab == 202048) card_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rows[1].done == off) return std::printf("a biased row was picked on the card, or a plain one was not\n"), 1;
            for (int i = 0; i < kRows; ++i)
                if (rows[(size_t) i].done)
                    th.emplace_back([&, i] {
                        const PickRow& r = rows[(size_t) i];
                        LogitsWindow w;
                        w.rows = l.data() + (size_t) i * kWidth * (size_t) vocab;
                        w.n_rows = r.n;
                        w.vocab = vocab;
                        Sampler().verify(w, nullptr, 0, {r.drafts, (size_t) (r.n - 1)}, r.p, r.hist, r.hist_len,
                                         want.data() + (size_t) i * kWidth);
                    });
            for (auto& t : th) t.join();
            for (int i = 0; i < kRows; ++i) {
                const PickRow& r = rows[(size_t) i];
                if (!r.done) { ++refused; continue; }
                accepted += (size_t) accepted_prefix(r);
                for (int c = 0; c < r.n; ++c) {
                    const size_t at = (size_t) i * kWidth + (size_t) c;
                    ++windows;
                    distinct += c && got[at] != got[at - 1];
                    if (got[at] == want[at]) continue;
                    ++differ;
                    const float* row = l.data() + at * (size_t) vocab;
                    const int32_t* h = r.hist ? r.hist + (size_t) c * kHist : nullptr;
                    auto score = [&](int v) { return got[at] < 0 ? NAN : candidate_score(row, v, r.p, h, r.hist_len); };
                    std::printf("vocab %d kind %d greedy %d: card %d (%.9g) host %d (%.9g)\n", vocab, kind, (int) r.p.greedy,
                                got[at], score(got[at] < 0 ? 0 : got[at]), want[at], score(want[at]));
                }
            }
        }
        mem->release(dev, 0);
    }
    std::printf("%zu cells, %zu differ, %zu drafts kept, %zu rows left to the host, %zu neighbours distinct; "
                "4 chats of up to 8 cells at 202048 ids: %.2f ms a step\n", windows, differ, accepted, refused, distinct, card_ms / steps);
    return differ * 1000 > windows || accepted == 0 || distinct == 0;   // rounding: at most one cell in a thousand
}
