// tests/core/slot_logit_bias_test.cpp - batch-logit-bias: a batch slot's logit_bias, CPU only (header-only).
//   * the slot's key parse (saguaro_qfn/core/logit_bias.hpp parse_slot_logit_bias): the vocabulary is the bound (n_vocab
//     entries taken, n_vocab + 1 refused with both named - never truncated), ids validated against the vocabulary,
//     duplicates and bad values refused, -100 a ban (-inf), a ban of every id refused, a 100K-entry ban timed;
//   * the row decision both backends' batch samplers ask (host_sampler.hpp slot_row_redraw): a greedy slot with no bias
//     and no penalties keeps the window's pick - today's path, byte for byte - and a biased greedy row is drawn again;
//   * the bias's application through RowSampler::pick (Metal's batch rows, and CUDA's host fallback; CUDA's kernels
//     are pinned to the same mirror by sampler_parity): a ban takes the next best, +100 forces a token, the bias is
//     added BEFORE the penalties, a sampled row never draws a banned token, and one slot's bias leaves another's
//     row alone.
#include "saguaro_qfn/core/logit_bias.hpp"
#include "saguaro_qfn/kernels/host_sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace hs = strata::kernels::host_sampler;
using strata::kernels::SamplerParams;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
    if (!ok && ++fails <= 30) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

std::string key_of(int n, int first, const char* bias) {
    std::string s;
    for (int i = 0; i < n; ++i) {
        if (i) s += ',';
        s += std::to_string(first + i) + ":" + bias;
    }
    return s;
}

SamplerParams greedy() {
    SamplerParams p;
    p.greedy = true;
    p.temperature = 0.0f;
    return p;
}

int argmax(const std::vector<float>& l, const float* bias) {
    int best = -1;
    float bv = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < (int) l.size(); ++v) {
        const float s = bias ? l[(size_t) v] + bias[v] : l[(size_t) v];
        if (s > bv) { bv = s; best = v; }   // (ascending, strict: the lowest id wins a tie, as the kernels)
    }
    return best;
}

void test_parse() {
    const int nv = 4096;
    std::vector<float> b;
    std::string err;
    // the bound is the vocabulary: n_vocab entries (one per id, every id but one banned) taken; n_vocab + 1 refused by
    // the count (before anything is allocated), naming both; a duplicate refused - out left empty (never truncated)
    std::string all;
    for (int i = 0; i < nv; ++i) {
        if (i) all += ',';
        all += std::to_string(i) + (i == 17 ? ":2.5" : ":-100");
    }
    expect(strata::core::parse_slot_logit_bias(all, nv, b, err), "n_vocab entries are taken: " + err);
    expect(b.size() == (size_t) nv && std::isinf(b[0]) && b[0] < 0 && std::isinf(b[nv - 1]) && b[17] == 2.5f,
           "n_vocab entries land densely");
    err.clear();
    expect(!strata::core::parse_slot_logit_bias(all + ",5:1", nv, b, err), "n_vocab + 1 entries are refused");
    expect(b.empty(), "a refused list leaves no bias (never truncated)");
    expect(err.find(std::to_string(nv + 1) + " entries") != std::string::npos &&
           err.find(std::to_string(nv)) != std::string::npos, "the refusal names the count and the vocabulary: " + err);
    err.clear();
    expect(!strata::core::parse_slot_logit_bias(key_of(10, 0, "1") + ",3:2", nv, b, err) && b.empty() && !err.empty(),
           "a duplicate id is refused");
    // the engine's vocabulary (248,320) with a 100K-entry standing ban: parsed, and timed (the serve thread parses it
    // at intake; the report quotes this figure)
    {
        const int big = 248320, n = 100000;
        const std::string ban = key_of(n, 0, "-100");
        const auto t0 = std::chrono::steady_clock::now();
        const int reps = 5;
        bool ok = true;
        for (int r = 0; r < reps; ++r) ok = ok && strata::core::parse_slot_logit_bias(ban, big, b, err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        expect(ok && b.size() == (size_t) big && std::isinf(b[n - 1]) && b[n] == 0.0f, "a 100K-entry ban parses: " + err);
        expect(ms < 250.0, "a 100K-entry parse stays well under a quarter second");
        std::printf("slot_logit_bias_test: %d-entry ban (%.2f MB of key) over a %d vocabulary: %.2f ms a parse\n", n,
                    (double) ban.size() / 1e6, big, ms);
    }
    // ids against the vocabulary, duplicates, values; -100 a ban, -99.99999 a heavy (finite) suppression
    for (const std::string& bad : std::vector<std::string>{std::to_string(nv) + ":1", "4095:1,4095:2", "-1:1", "x:1", "1:101", "1:-101", "1:nan",
                                  "1:inf", "1:-inf", "1:", "", "1:1,"}) {
        err.clear();
        expect(!strata::core::parse_slot_logit_bias(bad, nv, b, err) && b.empty() && !err.empty(),
               "refused with a reason: '" + bad + "'");
    }
    expect(strata::core::parse_slot_logit_bias("7:-100,9:-99.99999,4095:100", nv, b, err), "a mixed key parses");
    expect(std::isinf(b[7]) && b[7] < 0, "-100 is the -inf ban");
    expect(std::isfinite(b[9]) && b[9] < -99.0f, "-99.99999 stays a finite suppression (the %.9g key)");
    expect(b[4095] == 100.0f, "the vocabulary's last id is inside it");
    expect(!strata::core::parse_slot_logit_bias("0:-100,1:-100,2:-100", 3, b, err), "banning every id is refused");
}

void test_redraw_table() {
    SamplerParams g = greedy();
    // no bias, no penalties: the window's pick stays (the unchanged path) - also for #9485's NaN and tiny temperatures
    expect(!hs::slot_row_redraw(g, false, false), "greedy, unbiased, unpenalised: the window's pick");
    SamplerParams n = g;
    n.greedy = false;
    n.temperature = std::numeric_limits<float>::quiet_NaN();
    expect(!hs::slot_row_redraw(n, false, false), "a NaN temperature is greedy: the window's pick");
    n.temperature = std::numeric_limits<float>::denorm_min();
    expect(!hs::slot_row_redraw(n, false, false), "a subnormal temperature is greedy: the window's pick");
    // a bias moves the argmax: a biased greedy row is drawn again; penalties (Metal) and sampling as before
    expect(hs::slot_row_redraw(g, false, true), "greedy + bias: the biased argmax");
    expect(hs::slot_row_redraw(g, true, false), "greedy + penalties: drawn again (as before)");
    SamplerParams s = g;
    s.greedy = false;
    s.temperature = 0.7f;
    expect(hs::slot_row_redraw(s, false, false) && hs::slot_row_redraw(s, false, true), "a sampled row is drawn");
}

void test_application() {
    const int nv = 1000;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> l((size_t) nv);
    for (float& x : l) x = nd(rng);
    hs::RowSampler rs;
    const SamplerParams g = greedy();
    const int top = argmax(l, nullptr);

    // no bias: the pick is the plain argmax, the window's own (nothing the slot's bias could have changed)
    expect(rs.pick(l.data(), nv, nullptr, 0, nullptr, g, 0) == top, "unbiased greedy pick = the argmax");
    // ban the argmax: the next best; force a weak token: it
    std::vector<float> ban((size_t) nv, 0.0f);
    ban[(size_t) top] = -std::numeric_limits<float>::infinity();
    const int second = argmax(l, ban.data());
    expect(second != top && rs.pick(l.data(), nv, nullptr, 0, ban.data(), g, 0) == second, "a ban takes the next best");
    int weak = 0;
    for (int v = 0; v < nv; ++v)
        if (l[(size_t) v] < l[(size_t) weak]) weak = v;
    std::vector<float> force((size_t) nv, 0.0f);
    force[(size_t) weak] = 100.0f;
    expect(rs.pick(l.data(), nv, nullptr, 0, force.data(), g, 0) == weak, "+100 forces the weakest token");
    // two slots, two biases: slot B's row (no bias) is not moved by slot A's ban
    expect(rs.pick(l.data(), nv, nullptr, 0, ban.data(), g, 0) == second &&
           rs.pick(l.data(), nv, nullptr, 0, nullptr, g, 0) == top, "one slot's bias leaves another's row alone");

    // bias BEFORE the penalties: token 0 (logit 1.0, repeated, repeat penalty 2) with +1 bias scores (1+1)/2 = 1.0 and
    // loses to token 1 (1.4); penalties first would score 0.5+1 = 1.5 and win
    {
        std::vector<float> l4 = {1.0f, 1.4f, 0.0f, 0.0f};
        std::vector<float> b4 = {1.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<int32_t> hist = {-1, -1, -1, 0};
        SamplerParams p = greedy();
        p.penalty_last_n = 4;
        p.penalty_repeat = 2.0f;
        expect(rs.pick(l4.data(), 4, hist.data(), 4, b4.data(), p, 0) == 1, "the bias is added before the penalties");
        expect(rs.pick(l4.data(), 4, hist.data(), 4, nullptr, p, 0) == 1 &&
               rs.pick(l4.data(), 4, nullptr, 0, b4.data(), greedy(), 0) == 0, "(the case separates the two orders)");
    }

    // a sampled row never draws a banned token, and a +100 one always wins (temperature 1, every candidate kept)
    {
        SamplerParams p;
        p.greedy = false;
        p.temperature = 1.0f;
        p.top_k = 0;
        p.top_p = 1.0f;
        p.seed = 99;
        std::vector<float> flat((size_t) nv, 0.0f);
        std::vector<float> b((size_t) nv, 0.0f);
        for (int v = 0; v < nv; v += 2) b[(size_t) v] = -std::numeric_limits<float>::infinity();   // every even id banned
        int banned_hits = 0;
        for (int c = 0; c < 500; ++c) {
            p.counter = (uint64_t) c;
            banned_hits += rs.pick(flat.data(), nv, nullptr, 0, b.data(), p, 0) % 2 == 0;
        }
        expect(banned_hits == 0, "a sampled row never draws a banned token");
        std::vector<float> f((size_t) nv, 0.0f);
        f[321] = 100.0f;
        int forced = 0;
        for (int c = 0; c < 200; ++c) {
            p.counter = (uint64_t) c;
            forced += rs.pick(l.data(), nv, nullptr, 0, f.data(), p, 0) == 321;
        }
        expect(forced == 200, "a sampled row takes a +100 token");
    }
}

// live test 1 (12-19): the stage that keeps the bias.  The Metal window's verifier has le -1 ("to the last layer");
// last_stage() read that as "not last" and the bias was dropped there - every biased Metal slot answered unbiased.
void test_sampling_stage() {
    expect(strata::core::slot_bias_stage(-1, 48), "le -1 (Metal's window, an unsplit stage) keeps the bias");
    expect(strata::core::slot_bias_stage(48, 48), "the last stage of a split keeps the bias");
    expect(!strata::core::slot_bias_stage(24, 48), "an earlier stage of a split passes it on");
}

}  // namespace

int main() {
    test_sampling_stage();
    test_parse();
    test_redraw_table();
    test_application();
    if (fails) {
        std::fprintf(stderr, "slot_logit_bias_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("slot_logit_bias_test: passed (bound n_vocab, ids, bans, the redraw table, bias before penalties)");
    return 0;
}
