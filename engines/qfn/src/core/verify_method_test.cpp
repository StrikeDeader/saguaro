// src/core/verify_method_test.cpp - the one temperature table (include/saguaro_qfn/core/verify_method.hpp) and the
// greedy band's token identity, no GPU.
//
// THE TABLE (SPEC DRAFT-1: "The engine picks the method by temperature ... there is no user switch"):
//   * the table is the two bands DRAFT-1 names - temperature 0 (the sampler's greedy band: <= 0, NaN, subnormal,
//     the one floor test in saguaro_qfn/kernels/sampler.hpp) verifies by greedy match, every usefully positive
//     temperature verifies by rejection sampling;
//   * the bands' edges: the floor itself is greedy (the test is `>`), the first float above it is rejection;
//   * the request form honours the sampler's own greedy flag;
//   * the table's activation set equals the gate it replaced at that gate's default (the old SAGUARO_SPEC_MIN_TEMP
//     read 0: `!sampler_greedy_request(sp) && temperature >= 0`), over a grid of temperatures - so routing the
//     verify paths through the table changes no request's method at the defaults, and the two env switches the
//     table replaced (SAGUARO_SPEC_PROB, SAGUARO_SPEC_MIN_TEMP) leave no decision behind.
//
// GREEDY IDENTITY (the plan's item 3: drafting on/off token-identical on a fixture): the engine's greedy verify
// rule, host-side, over a fixture model - a window's row t argmax IS the pick plain greedy decode would produce
// at that position (verify.hpp's bit-for-bit invariant, which the fixture's deterministic per-token model holds
// by construction), and the accepted prefix is the engine's own loop (generate.cpp: `while (a < T - 1 &&
// window[a + 1] == outv[a]) ++a`).  Four drafters - the exact oracle, a spec_corrupt-style corruption of it,
// fixed-seed random tokens, and drafts that are never the argmax - over every window size and every start
// token: the emitted sequence equals plain greedy's, token for token.  The card-side counterpart (G1, the
// fixed prompt set on the real model) is the manager's; this pins the rule the window runs on the host.
#include "saguaro_qfn/core/verify_method.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {

int g_fail = 0;
int g_cases = 0;

void check(bool ok, const char* what) {
    ++g_cases;
    if (!ok) ++g_fail;
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
}

void check_method(VerifyMethod got, VerifyMethod want, const char* what) {
    ++g_cases;
    const bool ok = got == want;
    if (!ok) ++g_fail;
    std::printf("  %-4s %s (%s)\n", ok ? "ok" : "FAIL", what, verify_method_name(got));
}

// ---- the fixture model: one deterministic row of logits per token; its argmax is a permutation's step, so plain
// greedy decode cycles through the vocabulary and every row's pick is a function of the row's token alone.
constexpr int V = 16;

std::vector<float> model_row(int tok) {
    static const int perm[V] = {13, 7, 2, 15, 9, 4, 11, 6, 1, 12, 8, 3, 14, 5, 10, 0};
    std::vector<float> row(V);
    for (int v = 0; v < V; ++v) row[v] = (float) ((tok * 31 + v * 17) % 11);
    row[perm[tok]] = 100.0f;   // the unique argmax, no ties
    return row;
}

int model_argmax(int tok) {
    const std::vector<float> row = model_row(tok);
    int best = 0;
    for (int v = 1; v < V; ++v)
        if (row[v] > row[best]) best = v;
    return best;
}

// plain greedy decode (the drafting-off arm): the engine's own no-draft loop is windows of one token - each emits
// its row's pick and feeds it back - so L tokens from `start` are f^1(start) .. f^L(start)
std::vector<int> greedy_decode(int start, int L) {
    std::vector<int> out;
    int x = start;
    for (int i = 0; i < L; ++i) {
        x = model_argmax(x);
        out.push_back(x);
    }
    return out;
}

// The engine's greedy verify, host-side (generate.cpp's spec loop, mirrored line for line): one window of T
// tokens (window[0] = the fed-back token at position p, window[1..T) the drafts at p+1..), the rows' picks from
// the fixture model - row t's pick IS the pick plain greedy produces after row t's token, the bit-for-bit
// invariant verify.hpp's header states, which the fixture's per-token model holds by construction - then
// generate.cpp's own accept-prefix loop, then its emit loop (outv[0..a], the max_new cut included) and its
// `x = outv[a]; p += a + 1` hand-over to the next window.
std::vector<int> drafted_decode(int start, int L, int T, std::vector<int> (*drafts)(int, int, std::mt19937_64&),
                                std::mt19937_64& g) {
    std::vector<int> out;
    int x = start;
    while ((int) out.size() < L) {
        std::vector<int> window((size_t) T);
        window[0] = x;
        const std::vector<int> d = drafts(x, T - 1, g);
        for (int i = 1; i < T; ++i) window[(size_t) i] = d[(size_t) (i - 1)];
        int outv[8];
        for (int t = 0; t < T; ++t) outv[t] = model_argmax(window[(size_t) t]);
        int a = 0;
        while (a < T - 1 && window[(size_t) (a + 1)] == outv[a]) ++a;   // generate.cpp's accept-prefix rule
        for (int i = 0; i <= a && (int) out.size() < L; ++i) out.push_back(outv[(size_t) i]);   // generate.cpp's emit loop
        x = outv[a];   // generate.cpp's hand-over: the next window's row 0
    }
    return out;
}

// the four drafters
std::vector<int> drafts_oracle(int x, int n, std::mt19937_64&) {
    std::vector<int> d((size_t) n);
    for (int i = 0; i < n; ++i) { x = model_argmax(x); d[(size_t) i] = x; }
    return d;
}

std::vector<int> drafts_corrupt(int x, int n, std::mt19937_64&) {
    std::mt19937_64 unused(0);
    std::vector<int> d = drafts_oracle(x, n, unused);
    for (size_t i = 0; i < d.size(); ++i)
        if ((i % 3) == 2) d[i] = (d[i] + 1) % V;   // --spec-corrupt 3's shape: every 3rd draft wrong
    return d;
}

std::vector<int> drafts_random(int, int n, std::mt19937_64& g) {
    std::vector<int> d((size_t) n);
    for (int i = 0; i < n; ++i) d[(size_t) i] = (int) (g() % (uint64_t) V);
    return d;
}

std::vector<int> drafts_never(int x, int n, std::mt19937_64&) {
    const int top = model_argmax(x);
    std::vector<int> d((size_t) n);
    for (int i = 0; i < n; ++i) d[(size_t) i] = (top + 1 + i) % V;   // never the row's pick
    return d;
}

}  // namespace

int main() {
    // ---- the table itself
    std::printf("verify_method_test: the temperature table\n");
    check((int) (sizeof(kVerifyTempTable) / sizeof(kVerifyTempTable[0])) == 2, "the table is the two bands DRAFT-1 names");
    check(kVerifyTempTable[0].greedy && kVerifyTempTable[0].method == VerifyMethod::kGreedyMatch,
          "the first row is the greedy band -> greedy match");
    check(!kVerifyTempTable[1].greedy && kVerifyTempTable[1].method == VerifyMethod::kRejection,
          "the second row is the sampled band -> rejection sampling");

    check_method(verify_method_for_temp(0.0f), VerifyMethod::kGreedyMatch, "temperature 0");
    check_method(verify_method_for_temp(-1.0f), VerifyMethod::kGreedyMatch, "negative temperature");
    const float nan_t = std::nanf("");
    check_method(verify_method_for_temp(nan_t), VerifyMethod::kGreedyMatch, "NaN temperature (the greedy band, as everywhere)");
    check_method(verify_method_for_temp(1e-42f), VerifyMethod::kGreedyMatch, "subnormal temperature");
    check_method(verify_method_for_temp(kSampleTempFloor), VerifyMethod::kGreedyMatch, "the floor itself is greedy (the test is >)");
    check_method(verify_method_for_temp(std::nextafter(kSampleTempFloor, 1.0f)), VerifyMethod::kRejection,
                 "the first float above the floor verifies by rejection");
    for (const float t : {0.3f, 0.7f, 1.0f, 1.5f}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "temperature %.1f", t);
        check_method(verify_method_for_temp(t), VerifyMethod::kRejection, nm);
    }

    SamplerParams sp;
    sp.greedy = true; sp.temperature = 1.0f;
    check_method(verify_method_for_request(sp), VerifyMethod::kGreedyMatch, "the greedy flag with a positive temperature");
    sp.greedy = false; sp.temperature = 0.0f;
    check_method(verify_method_for_request(sp), VerifyMethod::kGreedyMatch, "a greedy request");
    sp.temperature = nan_t;
    check_method(verify_method_for_request(sp), VerifyMethod::kGreedyMatch, "a NaN-temperature request");
    sp.temperature = 1.0f;
    check_method(verify_method_for_request(sp), VerifyMethod::kRejection, "a sampled request");

    // the activation set the table replaced: the old gate at its default (SAGUARO_SPEC_MIN_TEMP read 0)
    {
        const float temps[] = {-2.0f, -0.5f, 0.0f, 1e-42f, kSampleTempFloor,
                               std::nextafter(kSampleTempFloor, 1.0f), 0.001f, 0.3f, 0.7f, 1.0f, 1.5f, nan_t};
        bool same = true;
        for (const float t : temps) {
            for (const bool flag : {false, true}) {
                SamplerParams p;
                p.greedy = flag;
                p.temperature = t;
                const bool old_on = !sampler_greedy_request(p) && p.temperature >= 0.0f;   // the gate as it read at the default
                const bool new_on = verify_method_for_request(p) == VerifyMethod::kRejection;
                if (old_on != new_on) same = false;
            }
        }
        check(same, "the table's activation set equals the replaced gate's at its default, over the grid (flag and temperature)");
    }

    // ---- the greedy band's token identity, on the fixture
    std::printf("greedy drafting on/off token-identical (the fixture)\n");
    const int L = 200;
    struct Drafter { const char* name; std::vector<int> (*fn)(int, int, std::mt19937_64&); };
    const Drafter drafters[] = {{"the exact oracle", drafts_oracle}, {"spec_corrupt-3 drafts", drafts_corrupt},
                                {"fixed-seed random drafts", drafts_random}, {"never-the-argmax drafts", drafts_never}};
    std::mt19937_64 g(20261217);
    for (const Drafter& d : drafters) {
        bool identical = true;
        for (int T = 2; T <= 8; ++T) {
            for (int start = 0; start < V && identical; ++start) {
                const std::vector<int> want = greedy_decode(start, L);
                const std::vector<int> got = drafted_decode(start, L, T, d.fn, g);
                if (got != want) identical = false;
            }
        }
        char nm[128];
        std::snprintf(nm, sizeof nm, "%s: %d tokens from every start, windows 2..8, identical to plain greedy", d.name, L);
        check(identical, nm);
    }
    // the oracle's drafts are all kept (greedy match keeps exactly what greedy would produce)
    {
        bool all_kept = true;
        for (int T = 2; T <= 8; ++T) {
            int x = 5;
            for (int w = 0; w < 20; ++w) {
                const std::vector<int> d = drafts_oracle(x, T - 1, g);
                int a = 0;
                std::vector<int> window((size_t) T);
                window[0] = x;
                for (int i = 1; i < T; ++i) window[(size_t) i] = d[(size_t) (i - 1)];
                while (a < T - 1 && window[(size_t) (a + 1)] == model_argmax(window[(size_t) a])) ++a;
                if (a != T - 1) all_kept = false;
                x = model_argmax(window[(size_t) a]);
            }
        }
        check(all_kept, "the oracle drafter's every draft is accepted (a == T - 1 over 20 windows x 7 sizes)");
    }

    std::printf("verify_method_test: %d cases, %d failed\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}