// runtime/sample/tests/record_logits_gen.cpp - the P8 bit-identity recorder (PLAN-migration P8 item 1).
//
// It records what the REFERENCE ENGINE'S MATH answers today, so the new runtime/sample chain can be held to
// it bit for bit: for every fixture and every parameter set it runs BOTH
//
//   - the old side: the tree's own host mirrors of the kernels, extracted verbatim from
//     engines/qfn/src/kernels/sampler_parity.cpp (`host_philox_uniform`, `host_gumbel_exp`, `mirror_select`,
//     `mirror_pick`, `sampled_k` - the pins of `sampler_kernel`'s semantics, -inf / NaN / sentinel included)
//     plus `old_greedy` below, a transcription of `sampler_greedy_kernel` (sampler.cu:120-188: the -inf-seeded
//     strict-> scan, the lowest-index tie rule, the 0 fallback), and
//   - the new side: saguaro::sample::sample_row / philox_uniform / gumbel_exp (runtime/sample),
//
// requires the two to agree on EVERY row and every RNG value, and only then writes the fixtures and the old
// side's picks to recorded_logits.inc, which sample_chain_test.cpp replays against the library forever after.
// A difference of one bit stops the recording here.
//
// Regenerating - read this first: the pin below was recorded BEFORE the p8-one-sampler port.  The port made
// sampler_parity.cpp's host twins DELEGATE to saguaro::sample (host_philox_uniform / host_gumbel_exp now call
// rng.hpp), so re-extracting them from the working tree would compare the library against itself and prove
// nothing.  The independent pre-port twins live in git; the extraction is line-ranged against that revision, and
// the anchors are re-checked before the run:
//
//   mkdir -p scratch
//   git show 8136ddd990:engines/qfn/src/kernels/sampler_parity.cpp > scratch/sampler_parity_preport.cpp
//   sed -n '135,171p;290,377p' scratch/sampler_parity_preport.cpp > scratch/old_mirror.inc
//   grep -q host_philox_uniform scratch/old_mirror.inc
//   grep -q mirror_pick scratch/old_mirror.inc
//   grep -q 'int sampled_k' scratch/old_mirror.inc
//   g++ -std=c++20 -O1 -Iscratch -Iengines/qfn/include -Iruntime/sample/include -Iruntime/sample/tests
//       runtime/sample/tests/record_logits_gen.cpp -o scratch/record_logits_gen
//   ./scratch/record_logits_gen runtime/sample/tests/recorded_logits.inc
//
// (8136ddd990 is the plan's base, int-14b review - the last revision where the twins were the tree's own
// independent copies.  A regeneration today re-pins the library's CURRENT values; the bit-identity claim
// against the reference engine's math is the committed recorded_logits.inc, recorded with 0 mismatches.)
//
// The bias fixtures follow sampler_parity.cpp's own bias method (its "request bias" fixture): the bias is
// added to the input logits on the old side (which then sees no bias pointer) and handed to the new side as
// `p.logit_bias` - the same single float addition, in the same place, before the penalties.
//
// Not built by CMake: a one-shot recorder, kept so the recording is reproducible.
#include "fixture_lcg.hpp"
#include "saguaro/sample/chain.hpp"
#include "saguaro/sample/rng.hpp"
#include "saguaro/sample/types.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The tree's own mirrors, extracted verbatim (see the header's regeneration recipe).
#include "old_mirror.inc"

namespace {

// `sampler_greedy_kernel`'s scan, transcribed: value-seeded at -inf, strict `>` ascending (the lowest index
// wins a tie), NaN and -inf never picked, the "no candidate" answer 0.  `window` is the row's penalty window
// (the kernel's tail slice already taken), `hlen` its length.
int old_greedy(const float* l, int nv, const int* window, int hlen, const strata::kernels::SamplerParams& p) {
    float bv = -std::numeric_limits<float>::infinity();
    int best = nv;
    for (int v = 0; v < nv; ++v) {
        int c = 0;
        for (int i = 0; i < hlen; ++i)
            if (window[i] == v) ++c;
        float x = l[v];
        if (c > 0) {
            if (x <= 0.0f) x *= p.penalty_repeat;
            else           x /= p.penalty_repeat;
            x -= (float) c * p.penalty_freq + (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
        }
        if (x > bv) { bv = x; best = v; }
    }
    return best < nv ? best : 0;
}

// The kernel's window rule (sampler.cu's hlen): the tail, clamped, negatives to 0.
int window_of(const std::vector<int>& hist_row, int penalty_last_n, const int*& window_out) {
    int hlen = penalty_last_n < (int) hist_row.size() ? penalty_last_n : (int) hist_row.size();
    if (hlen < 0) hlen = 0;
    window_out = hist_row.data() + hist_row.size() - (size_t) hlen;
    return hlen;
}

struct Spec {
    const char* name;
    saguaro::sample::Params p;
};

// The bias-injection kinds (fixture_lcg.hpp carries the logit kinds; the bias values are the recorder's own
// small set: a ban, a boost, a cut).
enum BKind : int { kBNegInf = 0, kB20, kBNeg9 };

float bias_value(int kind) {
    switch (kind) {
        case kBNegInf: return -INFINITY;
        case kB20:     return 20.0f;
        case kBNeg9:   return -9.0f;
    }
    std::fprintf(stderr, "bias kind %d\n", kind);
    std::exit(2);
}

saguaro::sample::Params mk(int top_k, float top_p, float min_p, float temperature, int min_keep,
                           int penalty_last_n, float penalty_repeat, float penalty_freq, float penalty_present,
                           uint64_t seed, uint64_t counter, bool greedy, bool gumbel) {
    saguaro::sample::Params p;
    p.top_k = top_k; p.top_p = top_p; p.min_p = min_p; p.temperature = temperature; p.min_keep = min_keep;
    p.penalty_last_n = penalty_last_n; p.penalty_repeat = penalty_repeat; p.penalty_freq = penalty_freq;
    p.penalty_present = penalty_present; p.seed = seed; p.counter = counter; p.greedy = greedy; p.gumbel = gumbel;
    return p;
}

const float kNaN = fixture::fb(0x7FC00000u);
const float kFloor = 1.17549435e-38f;   // kSampleTempFloor
const float kFloorUp = fixture::fb(fixture::ub(kFloor) + 1);

std::vector<Spec> param_battery() {
    std::vector<Spec> v;
    // ---- the greedy family: #9485's floor, the flag, and the filters a greedy request still carries ----
    v.push_back({"greedy flag", mk(20, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, true, false)});
    v.push_back({"temp 0", mk(20, 0.95f, 0.0f, 0.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"temp NaN", mk(20, 0.95f, 0.0f, kNaN, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"temp subnormal", mk(20, 0.95f, 0.0f, 1e-40f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"temp negative", mk(20, 0.95f, 0.0f, -2.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"greedy with penalties", mk(20, 0.95f, 0.0f, 0.0f, 1, 12, 0.75f, 0.5f, 0.2f, 0, 0, true, false)});
    v.push_back({"greedy with filters", mk(3, 0.5f, 0.1f, 0.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, true, false)});
    v.push_back({"temp at the floor", mk(20, 0.95f, 0.0f, kFloor, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"temp one ulp above", mk(20, 0.95f, 0.0f, kFloorUp, 1, 0, 1.0f, 0.0f, 0.0f, 5, 7, false, false)});
    // ---- the sampled family: the chain's every stage, in the engine's order ----
    v.push_back({"defaults", mk(20, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0, 0, false, false)});
    v.push_back({"temp 0.6", mk(20, 0.95f, 0.0f, 0.6f, 1, 0, 1.0f, 0.0f, 0.0f, 1, 0, false, false)});
    v.push_back({"temp 1.5 seeded",
                 mk(20, 0.95f, 0.0f, 1.5f, 1, 0, 1.0f, 0.0f, 0.0f, 0xC0FFEEull, 1000, false, false)});
    v.push_back({"temp 2.5", mk(20, 0.95f, 0.0f, 2.5f, 1, 0, 1.0f, 0.0f, 0.0f, 2, 3, false, false)});
    v.push_back({"top_k 0 means 64", mk(0, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 3, 0, false, false)});
    v.push_back({"top_k 1", mk(1, 0.95f, 0.0f, 0.7f, 1, 0, 1.0f, 0.0f, 0.0f, 4, 0, false, false)});
    v.push_back({"top_k 100 means 64", mk(100, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 5, 0, false, false)});
    v.push_back({"top_p 0.5", mk(20, 0.5f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 6, 0, false, false)});
    v.push_back({"top_p cut sees temperature", mk(20, 0.95f, 0.0f, 0.6f, 1, 0, 1.0f, 0.0f, 0.0f, 7, 0, false, false)});
    v.push_back({"min_p only", mk(20, 1.0f, 0.05f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 8, 0, false, false)});
    v.push_back({"min_p 0.5", mk(20, 1.0f, 0.5f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 9, 0, false, false)});
    v.push_back({"min_p 0.9", mk(20, 1.0f, 0.9f, 1.2f, 1, 0, 1.0f, 0.0f, 0.0f, 10, 0, false, false)});
    v.push_back({"top_p + min_p + min_keep", mk(20, 0.9f, 0.1f, 1.2f, 3, 0, 1.0f, 0.0f, 0.0f, 11, 0, false, false)});
    v.push_back({"min_keep floors a hard cut", mk(20, 0.3f, 0.0f, 1.0f, 5, 0, 1.0f, 0.0f, 0.0f, 12, 0, false, false)});
    v.push_back({"min_keep 0", mk(20, 0.3f, 0.0f, 1.0f, 0, 0, 1.0f, 0.0f, 0.0f, 13, 0, false, false)});
    v.push_back({"top_p 0", mk(20, 0.0f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 14, 0, false, false)});
    v.push_back({"top_p negative", mk(20, -1.0f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 15, 0, false, false)});
    v.push_back({"all penalties", mk(20, 0.95f, 0.0f, 1.0f, 1, 12, 0.9f, 0.5f, 0.3f, 16, 0, false, false)});
    v.push_back({"penalties repeat up", mk(20, 0.95f, 0.0f, 1.0f, 1, 64, 1.3f, 0.0f, 0.0f, 17, 0, false, false)});
    v.push_back({"penalties freq only", mk(20, 0.95f, 0.0f, 1.0f, 1, 12, 1.0f, 0.7f, 0.0f, 18, 0, false, false)});
    v.push_back({"penalties present only", mk(20, 0.95f, 0.0f, 1.0f, 1, 12, 1.0f, 0.0f, 0.4f, 19, 0, false, false)});
    v.push_back({"gumbel", mk(20, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 7, 5, false, true)});
    v.push_back({"gumbel temp 0.8", mk(20, 0.95f, 0.0f, 0.8f, 1, 0, 1.0f, 0.0f, 0.0f, 21, 9, false, true)});
    v.push_back({"gumbel with cuts", mk(8, 0.5f, 0.1f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 22, 0, false, true)});
    v.push_back({"counter high space",
                 mk(20, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 0x9E3779B97F4A7C15ull, 1ull << 40, false,
                    false)});
    v.push_back({"seed high bit", mk(20, 0.95f, 0.0f, 1.1f, 1, 0, 1.0f, 0.0f, 0.0f, 1ull << 63, 0, false, false)});
    v.push_back({"kitchen sink", mk(6, 0.8f, 0.05f, 1.5f, 2, 12, 1.1f, 0.3f, 0.2f, 23, 77, false, false)});
    v.push_back({"kitchen sink gumbel", mk(6, 0.8f, 0.05f, 1.5f, 2, 12, 1.1f, 0.3f, 0.2f, 24, 77, false, true)});
    return v;
}

// The bias-carrying parameter sets: the ban, the boost and the cut, under greedy, sampled and penalties.
std::vector<Spec> bias_specs() {
    std::vector<Spec> v;
    v.push_back({"bias sampled", mk(20, 0.95f, 0.0f, 1.0f, 1, 0, 1.0f, 0.0f, 0.0f, 31, 0, false, false)});
    v.push_back({"bias greedy", mk(20, 0.95f, 0.0f, 0.0f, 1, 0, 1.0f, 0.0f, 0.0f, 32, 0, true, false)});
    v.push_back({"bias penalties", mk(20, 0.9f, 0.0f, 1.0f, 1, 12, 0.9f, 0.0f, 0.0f, 33, 0, false, false)});
    v.push_back({"bias temp 0.7", mk(4, 0.8f, 0.0f, 0.7f, 1, 0, 1.0f, 0.0f, 0.0f, 34, 13, false, false)});
    return v;
}

// The bias injection table: a ban at 0, a boost at 7, a cut at 16 (nv >= 64 in every fixture).
const int kBiasPos[] = {0, 7, 16};
const int kBiasKind[] = {kBNegInf, kB20, kBNeg9};
constexpr int kNBias = 3;

// The three logit fixtures: clean, the documented edges, and a small tied vocabulary.
struct LogitFix {
    const char* name;
    uint64_t seed;
    int nv;
    std::vector<fixture::Inject> inj;
};

std::vector<LogitFix> logit_fixtures() {
    return {
        {"clean", 0x51ED2701ull, 257, {}},
        {"edges", 0xA5BC0DEull, 257,
         {{0, fixture::kNegInf}, {1, fixture::kNaN}, {2, fixture::kTie}, {5, fixture::kBig},
          {9, fixture::kNegBig}, {13, fixture::kSubnormal}, {17, fixture::kZero}, {18, fixture::kNegZero},
          {100, fixture::kPosInf}, {200, fixture::kNaN}, {256, fixture::kNegInf}}},
        {"ties64", 0x77ull, 64, {{3, fixture::kTie}, {30, fixture::kTie}}},
    };
}

// Which (fixture, history) combinations every parameter set runs: the clean rows with and without a
// 12-token window, the edge rows the same, and the small tied vocabulary.
struct Combo {
    int fix;    // index into logit_fixtures()
    int hist;   // 0: none; 1: 12 tokens from fixture::history
};

std::vector<Combo> combos() {
    return {{0, 0}, {0, 1}, {1, 1}, {1, 0}, {2, 1}};
}

std::string f32(float f) {
    // Exact round-trip: 9 significant digits for the finite normals, bit patterns for everything else
    // (NaN, the infinities, the subnormal temperature) so the recorded table carries no rounding of its own.
    const uint32_t bits = fixture::ub(f);
    const uint32_t exp = bits & 0x7F800000u;
    const bool finite_normal = exp != 0 && exp != 0x7F800000u;
    char buf[64];
    if (finite_normal) {
        std::snprintf(buf, sizeof buf, "%.9g", (double) f);
        // "1" is not a float literal; "1.0f" is
        std::string s(buf);
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
        return s + "f";
    }
    std::snprintf(buf, sizeof buf, "fixture::fb(0x%08Xu)", bits);
    return buf;
}

int failures = 0;

void require(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "MISMATCH: %s\n", what.c_str());
        ++failures;
    }
}

struct Entry {
    std::string name;
    int fix_idx;
    int rows;
    int hist_len;
    bool has_bias;
    std::vector<int> hist;   // rows * hist_len
    saguaro::sample::Params p;
    std::vector<int> want;
};

}  // namespace

int main(int argc, char** argv) {
    const char* out_path = argc > 1 ? argv[1] : nullptr;
    std::FILE* out = out_path != nullptr ? std::fopen(out_path, "w") : stdout;
    if (out == nullptr) {
        std::perror("record_logits_gen");
        return 2;
    }

    // ---- the RNG twins, bit for bit over a grid ----
    struct RecP {
        uint64_t seed, counter;
        uint32_t bits;
    };
    struct RecG {
        uint64_t seed, counter;
        uint32_t token;
        uint64_t bits;
    };
    std::vector<RecP> philox_recs;
    std::vector<RecG> gumbel_recs;
    const uint64_t seeds[] = {0, 1, 7, 0x9E3779B97F4A7C15ull, 0xFFFFFFFFFFFFFFFFull, 0xDEADBEEFCAFEBABEull};
    const uint64_t counters[] = {0, 1, 2, 255, 256, 1ull << 31, 1ull << 32, (1ull << 63) - 1,
                                 0x123456789ABCDEFull};
    for (uint64_t s : seeds)
        for (uint64_t c : counters) {
            const float old_u = host_philox_uniform(s, c);
            const float new_u = saguaro::sample::philox_uniform(s, c);
            require(fixture::ub(old_u) == fixture::ub(new_u), "philox_uniform");
            philox_recs.push_back({s, c, fixture::ub(new_u)});
        }
    const uint32_t tokens[] = {0, 1, 7, 64, 248319, 248320, 0xFFFFFFFFu};
    for (uint64_t s : seeds)
        for (uint64_t c : counters)
            for (uint32_t tok : tokens) {
                const double old_e = host_gumbel_exp(s, c, tok);
                const double new_e = saguaro::sample::gumbel_exp(s, c, tok);
                uint64_t ob, nb;
                std::memcpy(&ob, &old_e, 8);
                std::memcpy(&nb, &new_e, 8);
                require(ob == nb, "gumbel_exp");
                gumbel_recs.push_back({s, c, tok, nb});
            }

    // ---- the fixtures ----
    const std::vector<LogitFix> fixes = logit_fixtures();
    const std::vector<Combo> cbs = combos();

    std::vector<Entry> entries;
    const int rows = 3;

    auto run_spec = [&](const Spec& spec, const Combo& cb, bool with_bias) {
        const LogitFix& f = fixes[(size_t) cb.fix];
        const int hist_len = cb.hist == 1 ? 12 : 0;
        Entry e;
        e.name = std::string(spec.name) + " / " + f.name + (cb.hist ? " / hist12" : " / nohist");
        if (with_bias) e.name += " / bias";
        e.fix_idx = cb.fix;
        e.rows = rows;
        e.hist_len = hist_len;
        e.has_bias = with_bias;
        e.p = spec.p;
        std::vector<float> bias;
        if (with_bias) {
            bias.assign((size_t) f.nv, 0.0f);
            for (int i = 0; i < kNBias; ++i) bias[(size_t) kBiasPos[i]] = bias_value(kBiasKind[i]);
        }
        for (int t = 0; t < rows; ++t) {
            const std::vector<float> l = fixture::logits(f.seed + (uint64_t) t * 0x9E3779B97F4A7C15ull, f.nv,
                                                         f.inj);
            std::vector<int> hist_row;
            if (hist_len > 0) {
                hist_row = fixture::history(f.seed + (uint64_t) t, hist_len, f.nv);
                e.hist.insert(e.hist.end(), hist_row.begin(), hist_row.end());
            }
            // ---- the old side: the tree's mirrors ----
            std::vector<float> old_l = l;
            strata::kernels::SamplerParams po;
            po.top_k = e.p.top_k; po.top_p = e.p.top_p; po.min_p = e.p.min_p; po.temperature = e.p.temperature;
            po.min_keep = e.p.min_keep; po.penalty_last_n = e.p.penalty_last_n;
            po.penalty_repeat = e.p.penalty_repeat; po.penalty_freq = e.p.penalty_freq;
            po.penalty_present = e.p.penalty_present; po.seed = e.p.seed; po.counter = e.p.counter;
            po.greedy = e.p.greedy; po.gumbel = e.p.gumbel; po.logit_bias = nullptr;
            if (with_bias)
                for (int v = 0; v < f.nv; ++v) old_l[(size_t) v] += bias[(size_t) v];
            const int* window = nullptr;
            const int hlen = window_of(hist_row, e.p.penalty_last_n, window);
            int want;
            if (strata::kernels::sampler_greedy_request(po)) {
                want = old_greedy(old_l.data(), f.nv, window, hlen, po);
            } else {
                const int k = sampled_k(po.top_k, f.nv);
                const SelList sel = mirror_select(old_l.data(), f.nv,
                                                  std::vector<int>(window, window + hlen), po, k);
                want = mirror_pick(sel, k, po, t);
            }
            // ---- the new side: the library ----
            e.p.logit_bias = with_bias ? bias.data() : nullptr;
            const int got = saguaro::sample::sample_row(l.data(), f.nv, e.p,
                                                        hist_len > 0 ? hist_row.data() : nullptr, hist_len,
                                                        (uint64_t) t);
            require(got == want, e.name + " row " + std::to_string(t) + ": lib " + std::to_string(got) +
                                      " != recorded " + std::to_string(want));
            e.want.push_back(want);
            e.p.logit_bias = nullptr;
        }
        entries.push_back(std::move(e));
    };

    for (const Spec& s : param_battery())
        for (const Combo& cb : cbs) run_spec(s, cb, false);
    for (const Spec& s : bias_specs())
        for (const Combo& cb : cbs) run_spec(s, cb, true);

    if (failures != 0) {
        std::fprintf(stderr, "%d mismatches - nothing recorded\n", failures);
        return 1;
    }

    // ---- emit ----
    std::fprintf(out,
                 "// runtime/sample/tests/recorded_logits.inc - GENERATED, DO NOT EDIT.\n"
                 "// By runtime/sample/tests/record_logits_gen.cpp (its header carries the recipe): the picks\n"
                 "// of the REFERENCE ENGINE'S MATH - the mirrors of engines/qfn/src/kernels/sampler_parity.cpp\n"
                 "// and the transcription of sampler_greedy_kernel - over the fixture battery below, with the\n"
                 "// library required to agree bit for bit before a single line was written.  sample_chain_test.cpp\n"
                 "// replays these picks against saguaro::sample; a change here is a change to QFN's sampling\n"
                 "// behaviour and needs the engine's parity story with it.\n"
                 "#pragma once\n"
                 "#include \"fixture_lcg.hpp\"\n"
                 "#include <cmath>\n"
                 "#include <cstdint>\n"
                 "\n"
                 "namespace recorded {\n"
                 "\n"
                 "struct RecParams {\n"
                 "    int top_k;\n"
                 "    float top_p;\n"
                 "    float min_p;\n"
                 "    float temperature;\n"
                 "    int min_keep;\n"
                 "    int penalty_last_n;\n"
                 "    float penalty_repeat;\n"
                 "    float penalty_freq;\n"
                 "    float penalty_present;\n"
                 "    uint64_t seed;\n"
                 "    uint64_t counter;\n"
                 "    bool greedy;\n"
                 "    bool gumbel;\n"
                 "};\n"
                 "\n"
                 "struct RecEntry {\n"
                 "    const char* name;\n"
                 "    int fix_idx;\n"
                 "    uint64_t seed;\n"
                 "    int nv;\n"
                 "    int rows;\n"
                 "    int hist_len;\n"
                 "    int has_bias;\n"
                 "    const fixture::Inject* inj;\n"
                 "    int n_inj;\n"
                 "    const int* hist;\n"
                 "    RecParams p;\n"
                 "    const int* want;\n"
                 "};\n"
                 "\n");

    for (size_t i = 0; i < fixes.size(); ++i) {
        std::fprintf(out, "static const fixture::Inject kInj%zu[] = {\n", i);
        if (fixes[i].inj.empty()) {
            std::fprintf(out, "    {-1, %d},   // never-taken sentinel: the empty table still needs an element\n",
                         (int) fixture::kPlain);
        } else {
            for (const fixture::Inject& e : fixes[i].inj) std::fprintf(out, "    {%d, %d},\n", e.pos, e.kind);
        }
        std::fprintf(out, "};\n\n");
    }
    std::fprintf(out, "static const int kBiasPos[] = {%d", kBiasPos[0]);
    for (int i = 1; i < kNBias; ++i) std::fprintf(out, ", %d", kBiasPos[i]);
    std::fprintf(out, "};\n");
    std::fprintf(out, "static const int kBiasKind[] = {%d", kBiasKind[0]);
    for (int i = 1; i < kNBias; ++i) std::fprintf(out, ", %d", kBiasKind[i]);
    std::fprintf(out, "};\n\n");

    for (size_t i = 0; i < entries.size(); ++i) {
        const Entry& e = entries[i];
        if (!e.hist.empty()) {
            std::fprintf(out, "static const int kHist%zu[] = {", i);
            for (size_t j = 0; j < e.hist.size(); ++j) std::fprintf(out, "%s%d", j ? ", " : "", e.hist[j]);
            std::fprintf(out, "};\n");
        }
        std::fprintf(out, "static const int kWant%zu[] = {", i);
        for (size_t j = 0; j < e.want.size(); ++j) std::fprintf(out, "%s%d", j ? ", " : "", e.want[j]);
        std::fprintf(out, "};\n\n");
    }

    std::fprintf(out, "static const RecEntry kEntries[] = {\n");
    for (size_t i = 0; i < entries.size(); ++i) {
        const Entry& e = entries[i];
        const LogitFix& f = fixes[(size_t) e.fix_idx];
        char hist_field[64];
        if (e.hist.empty()) std::snprintf(hist_field, sizeof hist_field, "nullptr");
        else std::snprintf(hist_field, sizeof hist_field, "kHist%zu", i);
        std::fprintf(out, "    {\"%s\", %d, %lluULL, %d, %d, %d, %d, kInj%d, %d, %s,\n", e.name.c_str(),
                     e.fix_idx, (unsigned long long) f.seed, f.nv, e.rows, e.hist_len, e.has_bias ? 1 : 0,
                     e.fix_idx, (int) f.inj.size(), hist_field);
        std::fprintf(out,
                     "     {%d, %s, %s, %s, %d, %d, %s, %s, %s, %lluULL, %lluULL, %d, %d}, kWant%d},\n",
                     e.p.top_k, f32(e.p.top_p).c_str(), f32(e.p.min_p).c_str(), f32(e.p.temperature).c_str(),
                     e.p.min_keep, e.p.penalty_last_n, f32(e.p.penalty_repeat).c_str(),
                     f32(e.p.penalty_freq).c_str(), f32(e.p.penalty_present).c_str(),
                     (unsigned long long) e.p.seed, (unsigned long long) e.p.counter, e.p.greedy ? 1 : 0,
                     e.p.gumbel ? 1 : 0, (int) i);
    }
    std::fprintf(out, "};\n\n");

    std::fprintf(out, "struct RecPhilox {\n    uint64_t seed, counter;\n    uint32_t bits;\n};\n\n");
    std::fprintf(out, "static const RecPhilox kPhilox[] = {\n");
    for (const RecP& r : philox_recs)
        std::fprintf(out, "    {%lluULL, %lluULL, 0x%08Xu},\n", (unsigned long long) r.seed,
                     (unsigned long long) r.counter, r.bits);
    std::fprintf(out, "};\n\n");

    std::fprintf(out, "struct RecGumbel {\n    uint64_t seed, counter;\n    uint32_t token;\n    uint64_t bits;\n};\n\n");
    std::fprintf(out, "static const RecGumbel kGumbel[] = {\n");
    for (const RecG& r : gumbel_recs)
        std::fprintf(out, "    {%lluULL, %lluULL, %u, 0x%016llXULL},\n", (unsigned long long) r.seed,
                     (unsigned long long) r.counter, r.token, (unsigned long long) r.bits);
    std::fprintf(out, "};\n\n");

    std::fprintf(out, "inline int n_entries() { return (int) (sizeof kEntries / sizeof kEntries[0]); }\n");
    std::fprintf(out, "inline const RecEntry* entry(int i) { return &kEntries[i]; }\n");
    std::fprintf(out, "inline int n_bias() { return (int) (sizeof kBiasPos / sizeof kBiasPos[0]); }\n");
    std::fprintf(out, "inline const int* bias_pos() { return kBiasPos; }\n");
    std::fprintf(out, "inline const int* bias_kind() { return kBiasKind; }\n");
    std::fprintf(out, "inline float bias_value(int kind) {\n");
    std::fprintf(out, "    switch (kind) {\n");
    std::fprintf(out, "        case %d: return -INFINITY;\n        case %d: return 20.0f;\n        case %d: return -9.0f;\n",
                 kBNegInf, kB20, kBNeg9);
    std::fprintf(out, "    }\n    return 0.0f;\n}\n\n");
    std::fprintf(out, "inline int n_philox() { return (int) (sizeof kPhilox / sizeof kPhilox[0]); }\n");
    std::fprintf(out, "inline const RecPhilox* philox(int i) { return &kPhilox[i]; }\n");
    std::fprintf(out, "inline int n_gumbel() { return (int) (sizeof kGumbel / sizeof kGumbel[0]); }\n");
    std::fprintf(out, "inline const RecGumbel* gumbel(int i) { return &kGumbel[i]; }\n\n");
    std::fprintf(out, "}  // namespace recorded\n");

    if (out != stdout && std::fclose(out) != 0) {
        std::perror("record_logits_gen: write");
        return 2;
    }
    std::fprintf(stderr, "recorded %zu entries (%d philox, %d gumbel), %d fixtures, 0 mismatches\n",
                 entries.size(), (int) philox_recs.size(), (int) gumbel_recs.size(), (int) fixes.size());
    return 0;
}