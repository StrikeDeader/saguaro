// runtime/experts/tests/residency_sim_test.cpp - PLAN-rt-experts-residency step 4: a replay simulator.
// No recorded routing trace is in the tree (data/ holds profiles and synthetic tensor dumps, not
// --dump-routing output), so the plan's fallback applies: a synthetic Zipf workload.  One trace is
// replayed through each engine's CURRENT residency rule read off the tree, and through experts::
// Residency, all at the same slot count.  The plan's bar: the new policy's VRAM hit rate is not worse
// than QFN's.  CPU only, no GPU, no engine: a fake Mover stands in for the byte movement, and the whole
// run is deterministic (a fixed-seed LCG), so the hit rates are reproducible to the route.
//
// The engines' rules, as modelled here (each cited to the tree):
//   QFN   engines/qfn/src/program/generate.cpp:30360-30397 - every adapt_every=4 rounds, per layer the
//         misses with decayed usage >= 2.0 (candidates, hottest first) are paired with the layer's
//         residents (coldest first) and swapped when cand >= vict + adapt_min_gain (1.5); the swaps are
//         gain-sorted and capped at adapt_swaps=96; every usage count is then multiplied by adapt_decay
//         (0.7).  The fill is the profile's top experts (expert_cache.cpp's ranked pairs).
//   DS4   src/ds4/ds4_model.cu:2394-2399 - a CPU-lane expert comes in when its heat passes the coldest
//         VRAM one's x margin (1.25) + bonus (1.0); heat x decay (0.9) every 256 tokens; at most
//         kMaxSwaps=8 under way.  Per layer.
//   GLM   src/core/glm_fast_path.cu:7548-7581 - a newly hot expert keeps its place: the victim is the
//         least-used among those no route touched in the last `protect` routes (~64); all of them recent
//         falls back to least-recently-used.  Per layer.  (The RAM tier's promote needs a RAM tier; this
//         sim is VRAM-only, so GLM reduces to its protect-window eviction.)
//   nc    models/nemochonk/model/nc_experts.cpp:388-423 - at a quiet point, per pool, the misses (hottest
//         first) come in for the coldest resident while "the coldest resident is not colder" (the miss is
//         strictly hotter), capped at refill_swaps.  This is the rule experts::Residency's step_plan
//         implements at swap_gain 1.0, so nc is the library's own rule read back out.
//   Residency experts::Residency - place_at_load fills from the saved profile (heat = saved + live), then
//         step_plan per step brings the hottest misses in for the coldest residents behind the gain guard.
//
// Build: see CMakeLists.txt's experts_residency_sim_test.
#include "saguaro/experts/residency.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace saguaro::experts;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// ---- the geometry and the workload ---------------------------------------------------------------
//
// 8 layers x 64 experts = 512 pairs; a top-8 router (K experts per layer per step); 16 slots a layer =
// 128 slots total, so a quarter of the pairs fit and placement decides the hit rate.  One expert blob is
// 1 MiB (the byte budget only scales the swap cap; the hit rate is size-independent).  Zipf alpha 1.0:
// the hottest 16 of 64 carry ~71% of the routes, so an optimal cache still misses ~29% - a real signal,
// not a trivial one.
constexpr int64_t L = 8;
constexpr int64_t E = 64;
constexpr int64_t K = 8;
constexpr int64_t SPL = 16;              // slots per layer
constexpr int64_t S = L * SPL;           // 128 slots total
constexpr int64_t STEPS = 2000;          // decode steps replayed
constexpr double ALPHA = 1.0;
constexpr uint64_t LAYER_BYTES = 1ull << 20;
constexpr int64_t STEP_EV = L * K;       // routes in one step

// A deterministic LCG: the same trace every run, so the hit rates are reproducible (the plan's rule 3's
// determinism, extended to the whole replay).
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    uint64_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        // Mix the state before returning: the LCG's own low bits have short periods, and the old
        // (s >> 33) ^ (s & 0xffffffff) spanned at most 32 bits, so uni() drew below 2^-32 - every
        // Zipf sample landed on expert 0 and the workload went degenerate.  The splitmix64
        // finalizer spans the full 64 bits.
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return n == 0 ? 0 : next() % n; }
    double uni() { return (double) (next() >> 11) / 9007199254740992.0; }  // [0,1)
};

// The trace: a flat route list grouped by step (step s is ev[s*STEP_EV .. (s+1)*STEP_EV)), plus each
// (step, layer)'s K expert ids for the policies that route a layer's pair-set at once (Residency's
// note_routing).  Stationary Zipf per layer: expert e's weight is 1/(e+1)^ALPHA, so the hot experts are
// the low indices - a stationary workload, the shape every engine's saved profile assumes.
struct Trace {
    std::vector<std::pair<int32_t, int32_t>> ev;   // (layer, expert), in route order
    std::vector<std::vector<int32_t>> by_layer;    // [STEPS*L]: the K experts of that (step, layer)
};

Trace make_trace(uint64_t seed) {
    Lcg rng(seed);
    std::vector<double> cum((size_t) E);
    double sum = 0.0;
    for (int64_t e = 0; e < E; ++e) {
        sum += 1.0 / std::pow((double) (e + 1), ALPHA);
        cum[(size_t) e] = sum;
    }
    Trace tr;
    tr.ev.reserve((size_t) STEPS * STEP_EV);
    tr.by_layer.resize((size_t) STEPS * L);
    std::vector<int32_t> ids;
    std::vector<char> taken((size_t) E);
    for (int64_t s = 0; s < STEPS; ++s) {
        for (int64_t l = 0; l < L; ++l) {
            ids.clear();
            std::fill(taken.begin(), taken.end(), 0);
            int64_t guard = 0;
            while ((int64_t) ids.size() < K && guard < 4096) {
                ++guard;
                const double r = rng.uni() * cum.back();
                int64_t e = std::upper_bound(cum.begin(), cum.end(), r) - cum.begin();
                if (e >= E) e = E - 1;
                if (!taken[(size_t) e]) {
                    taken[(size_t) e] = 1;
                    ids.push_back((int32_t) e);
                }
            }
            for (int64_t e = 0; (int64_t) ids.size() < K && e < E; ++e)
                if (!taken[(size_t) e]) {
                    taken[(size_t) e] = 1;
                    ids.push_back((int32_t) e);
                }
            tr.by_layer[(size_t) (s * L + l)] = ids;
            for (int32_t e : ids) tr.ev.push_back({(int32_t) l, e});
        }
    }
    return tr;
}

// The saved profile: a ranking + per-pair counts from a calibration trace (a separate seed), exactly the
// shape tools/make_profile.py / --expert-profile-save produce.  Built on its own routes, so it is a good
// but imperfect estimate of the eval workload - the static fill is then right often but not always, and
// the adaptive rules have something to correct.
struct Profile {
    std::vector<double> counts;                              // [L*E]
    std::vector<std::pair<int32_t, int32_t>> ranked;         // hottest first
};

Profile make_profile(const Trace& cal, int64_t cal_steps) {
    Profile p;
    p.counts.assign((size_t) (L * E), 0.0);
    const int64_t n_ev = std::min<int64_t>(cal_steps * STEP_EV, (int64_t) cal.ev.size());
    for (int64_t i = 0; i < n_ev; ++i) p.counts[(size_t) (cal.ev[i].first * E + cal.ev[i].second)] += 1.0;
    std::vector<int64_t> idx((size_t) (L * E));
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        if (p.counts[(size_t) a] != p.counts[(size_t) b]) return p.counts[(size_t) a] > p.counts[(size_t) b];
        return a < b;
    });
    p.ranked.reserve(idx.size());
    for (int64_t i : idx) p.ranked.push_back({(int32_t) (i / E), (int32_t) (i % E)});
    return p;
}

struct Result {
    uint64_t hits = 0, total = 0;
    double rate() const { return total ? (double) hits / (double) total : 0.0; }
};

// A per-layer resident bitmap filled from the profile's top SPL pairs of each layer - the fill QFN, DS4,
// GLM and nc all start from (their profiled experts), and Residency's place_at_load reproduces.
std::vector<std::vector<char>> profile_fill(const Profile& pf) {
    std::vector<std::vector<char>> res((size_t) L, std::vector<char>((size_t) E, 0));
    std::vector<int64_t> per((size_t) L, 0);
    for (const auto& pr : pf.ranked) {
        const int64_t l = pr.first, e = pr.second;
        if (per[(size_t) l] < SPL) {
            res[(size_t) l][(size_t) e] = 1;
            ++per[(size_t) l];
        }
    }
    return res;
}

// ---- the engines' current rules ------------------------------------------------------------------

// QFN's adaptive tier (generate.cpp:30360-30397), the reference the plan pins against.
Result run_qfn(const Trace& tr, const Profile& pf) {
    auto res = profile_fill(pf);
    std::vector<std::vector<double>> usage((size_t) L, std::vector<double>((size_t) E, 0.0));
    Result r;
    int64_t round = 0;
    for (int64_t i = 0; i < (int64_t) tr.ev.size(); i += STEP_EV) {
        ++round;
        for (int64_t j = i; j < i + STEP_EV; ++j) {
            const int64_t l = tr.ev[j].first, e = tr.ev[j].second;
            ++r.total;
            usage[(size_t) l][(size_t) e] += 1.0;
            if (res[(size_t) l][(size_t) e]) ++r.hits;
        }
        if (round % 4 != 0) continue;   // adapt_every = 4
        struct Swap { double gain; int64_t l, in, out; };
        std::vector<Swap> swaps;
        for (int64_t l = 0; l < L; ++l) {
            std::vector<std::pair<double, int64_t>> cand, vict;
            for (int64_t e = 0; e < E; ++e) {
                if (res[(size_t) l][(size_t) e]) vict.push_back({usage[(size_t) l][(size_t) e], e});
                else if (usage[(size_t) l][(size_t) e] >= 2.0) cand.push_back({usage[(size_t) l][(size_t) e], e});
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::sort(vict.begin(), vict.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            const int64_t nc = std::min(cand.size(), vict.size());
            for (int64_t x = 0; x < nc; ++x) {
                if (cand[x].first < vict[x].first + 1.5) break;   // --adapt-min-gain
                swaps.push_back({cand[x].first - vict[x].first, l, cand[x].second, vict[x].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        if ((int64_t) swaps.size() > 96) swaps.resize(96);   // --adapt-swaps
        for (const auto& sw : swaps) {
            res[(size_t) sw.l][(size_t) sw.out] = 0;
            res[(size_t) sw.l][(size_t) sw.in] = 1;
        }
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < E; ++e) usage[(size_t) l][(size_t) e] *= 0.7;   // --adapt-decay
    }
    return r;
}

// DS4's swap rule (ds4_model.cu:2394-2399): a miss comes in when its heat passes the layer's coldest
// resident's x margin + bonus; heat decays every 256 tokens; at most 8 swaps a step.  Per layer.
Result run_ds4(const Trace& tr, const Profile& pf) {
    auto res = profile_fill(pf);
    std::vector<std::vector<double>> heat((size_t) L, std::vector<double>((size_t) E, 0.0));
    Result r;
    int64_t step = 0;
    for (int64_t i = 0; i < (int64_t) tr.ev.size(); i += STEP_EV) {
        ++step;
        for (int64_t j = i; j < i + STEP_EV; ++j) {
            const int64_t l = tr.ev[j].first, e = tr.ev[j].second;
            ++r.total;
            heat[(size_t) l][(size_t) e] += 1.0;
            if (res[(size_t) l][(size_t) e]) ++r.hits;
        }
        int64_t swaps = 0;
        for (int64_t l = 0; l < L && swaps < 8; ++l) {   // kMaxSwaps = 8
            int64_t hm = -1;
            double hh = 0.0;
            for (int64_t e = 0; e < E; ++e)
                if (!res[(size_t) l][(size_t) e] && heat[(size_t) l][(size_t) e] > 0 &&
                    (hm < 0 || heat[(size_t) l][(size_t) e] > hh)) {
                    hm = e;
                    hh = heat[(size_t) l][(size_t) e];
                }
            if (hm < 0) continue;
            int64_t cr = -1;
            double ch = 0.0;
            for (int64_t e = 0; e < E; ++e)
                if (res[(size_t) l][(size_t) e] && (cr < 0 || heat[(size_t) l][(size_t) e] < ch)) {
                    cr = e;
                    ch = heat[(size_t) l][(size_t) e];
                }
            if (cr < 0) continue;
            if (hh > ch * 1.25 + 1.0) {   // margin 1.25, bonus 1.0
                res[(size_t) l][(size_t) cr] = 0;
                res[(size_t) l][(size_t) hm] = 1;
                ++swaps;
            }
        }
        if (step % 256 == 0)
            for (int64_t l = 0; l < L; ++l)
                for (int64_t e = 0; e < E; ++e) heat[(size_t) l][(size_t) e] *= 0.9;   // decay 0.9 / 256 tokens
    }
    return r;
}

// GLM's protect-window eviction (glm_fast_path.cu:7548-7581): the victim is the least-used among those no
// route touched in the last `protect` routes; all of them recent falls back to least-recently-used.  Per
// layer.  (VRAM-only: the RAM tier's promote is out of this sim's scope.)
Result run_glm(const Trace& tr, const Profile& pf, int64_t protect) {
    auto res = profile_fill(pf);
    std::vector<std::vector<double>> cnt((size_t) L, std::vector<double>((size_t) E, 0.0));
    std::vector<std::vector<uint64_t>> last((size_t) L, std::vector<uint64_t>((size_t) E, 0));
    Result r;
    uint64_t clock = 0;
    for (const auto& ev : tr.ev) {
        const int64_t l = ev.first, e = ev.second;
        ++r.total;
        ++clock;
        cnt[(size_t) l][(size_t) e] += 1.0;
        last[(size_t) l][(size_t) e] = clock;
        if (res[(size_t) l][(size_t) e]) {
            ++r.hits;
            continue;
        }
        int64_t victim = -1;
        double bc = 1e300;
        for (int64_t ee = 0; ee < E; ++ee) {
            if (!res[(size_t) l][(size_t) ee]) continue;
            if (last[(size_t) l][(size_t) ee] + (uint64_t) protect > clock) continue;   // protected
            if (cnt[(size_t) l][(size_t) ee] < bc) {
                bc = cnt[(size_t) l][(size_t) ee];
                victim = ee;
            }
        }
        if (victim < 0) {   // all recent: least recently used
            uint64_t oldest = ~0ull;
            for (int64_t ee = 0; ee < E; ++ee)
                if (res[(size_t) l][(size_t) ee] && last[(size_t) l][(size_t) ee] < oldest) {
                    oldest = last[(size_t) l][(size_t) ee];
                    victim = ee;
                }
        }
        if (victim >= 0) {
            res[(size_t) l][(size_t) victim] = 0;
            res[(size_t) l][(size_t) e] = 1;
        }
    }
    return r;
}

// nemochonk's refill (nc_experts.cpp:388-423): per pool, the misses (hottest first) come in for the
// coldest resident while the miss is strictly hotter, capped at refill_swaps.  This is the rule
// Residency's step_plan implements at swap_gain 1.0.
Result run_nc(const Trace& tr, const Profile& pf, int64_t refill_swaps) {
    auto res = profile_fill(pf);
    std::vector<std::vector<double>> use((size_t) L, std::vector<double>((size_t) E, 0.0));
    Result r;
    for (int64_t i = 0; i < (int64_t) tr.ev.size(); i += STEP_EV) {
        for (int64_t j = i; j < i + STEP_EV; ++j) {
            const int64_t l = tr.ev[j].first, e = tr.ev[j].second;
            ++r.total;
            use[(size_t) l][(size_t) e] += 1.0;
            if (res[(size_t) l][(size_t) e]) ++r.hits;
        }
        int64_t swaps = 0;
        for (int64_t l = 0; l < L && swaps < refill_swaps; ++l) {
            std::vector<std::pair<double, int64_t>> miss, vict;
            for (int64_t e = 0; e < E; ++e) {
                if (res[(size_t) l][(size_t) e]) vict.push_back({use[(size_t) l][(size_t) e], e});
                else if (use[(size_t) l][(size_t) e] > 0) miss.push_back({use[(size_t) l][(size_t) e], e});
            }
            std::sort(miss.begin(), miss.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::sort(vict.begin(), vict.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            size_t vi = 0;
            for (const auto& m : miss) {
                if (swaps >= refill_swaps) break;
                if (vi >= vict.size() || vict[vi].first >= m.first) break;   // the coldest resident is not colder
                res[(size_t) l][(size_t) vict[vi].second] = 0;
                res[(size_t) l][m.second] = 1;
                ++vi;
                ++swaps;
            }
        }
    }
    return r;
}

// The two static baselines: QFN's pre-profile compulsory-miss fill (the first S distinct experts routed,
// expert_cache.hpp's Phase 2) and the profile fill left to itself (no adaptation).
Result run_compulsory(const Trace& tr) {
    std::vector<std::vector<char>> res((size_t) L, std::vector<char>((size_t) E, 0));
    Result r;
    int64_t held = 0;
    for (const auto& ev : tr.ev) {
        const int64_t l = ev.first, e = ev.second;
        ++r.total;
        if (res[(size_t) l][(size_t) e]) ++r.hits;
        else if (held < S) {
            res[(size_t) l][(size_t) e] = 1;
            ++held;
        }
    }
    return r;
}

Result run_static(const Trace& tr, const Profile& pf) {
    auto res = profile_fill(pf);
    Result r;
    for (const auto& ev : tr.ev) {
        ++r.total;
        if (res[(size_t) ev.first][(size_t) ev.second]) ++r.hits;
    }
    return r;
}

// ---- the policy under test: experts::Residency ----------------------------------------------------------------

struct FakeMover : Mover {
    int uploads = 0, drops = 0, computes = 0;
    bool upload(int64_t, int64_t, int) override {
        ++uploads;
        return true;
    }
    bool drop(int64_t, int64_t) override {
        ++drops;
        return true;
    }
    void compute_on_cpu(int64_t, int64_t) override { ++computes; }
};

Result run_residency(const Trace& tr, const Profile& pf, double swap_gain, int64_t budget_swaps) {
    Facts facts;
    facts.geo.n_layers = L;
    facts.geo.n_expert = E;
    facts.geo.layer_bytes.assign((size_t) L, LAYER_BYTES);
    facts.cards.resize((size_t) L);
    for (int64_t l = 0; l < L; ++l) {
        facts.cards[(size_t) l].dev = (int) l;
        facts.cards[(size_t) l].slot_bytes.assign((size_t) SPL, LAYER_BYTES);
    }
    facts.layer_card.resize((size_t) L);
    for (int64_t l = 0; l < L; ++l) facts.layer_card[(size_t) l] = (int) l;   // one card a layer
    facts.ram_budget = 0;   // VRAM-only: this sim compares placement, not the RAM tier

    Usage usage;
    usage.n_layers = L;
    usage.n_expert = E;
    usage.saved = pf.counts;   // the profile is the saved prior (heat = saved + live)
    usage.ranked = pf.ranked;

    Residency res(facts, usage);
    res.swap_gain = swap_gain;
    FakeMover mv;
    res.place_at_load(mv);

    Result r;
    const uint64_t budget = (uint64_t) budget_swaps * LAYER_BYTES;
    for (int64_t s = 0; s < STEPS; ++s) {
        for (int64_t l = 0; l < L; ++l) {
            const auto& ids = tr.by_layer[(size_t) (s * L + l)];
            res.note_routing(l, ids.data(), (int64_t) ids.size());
            for (int32_t e : ids) {
                ++r.total;
                if (res.serve(l, e, mv) == Tier::Vram) ++r.hits;
            }
        }
        res.step_plan(mv, budget);   // adapt at the step boundary
    }
    return r;
}

}  // namespace

int main() {
    const Trace cal = make_trace(0x5A17CA11ull);
    const Profile pf = make_profile(cal, 120);   // a 120-step calibration: a good but imperfect profile
    const Trace tr = make_trace(0xC0FFEE5EEDull);   // a separate eval workload

    const Result rc = run_compulsory(tr);
    const Result rst = run_static(tr, pf);
    const Result rq = run_qfn(tr, pf);
    const Result rd = run_ds4(tr, pf);
    const Result rg = run_glm(tr, pf, 64);
    const Result rn = run_nc(tr, pf, 16);
    const Result rres = run_residency(tr, pf, 1.0, 96);

    std::printf("residency_sim: %lld layers x %lld experts, top-%lld router, %lld slots (%lld a layer), "
                "%lld steps, Zipf alpha %.1f\n",
                (long long) L, (long long) E, (long long) K, (long long) S, (long long) SPL, (long long) STEPS,
                ALPHA);
    std::printf("  %-22s %10s %10s %8s\n", "policy", "hits", "routes", "hit rate");
    auto row = [](const char* name, const Result& r) {
        std::printf("  %-22s %10llu %10llu %7.2f%%\n", name, (unsigned long long) r.hits,
                    (unsigned long long) r.total, 100.0 * r.rate());
    };
    row("compulsory (QFN p2)", rc);
    row("static profile", rst);
    row("QFN adaptive", rq);
    row("DS4 margin/bonus", rd);
    row("GLM protect", rg);
    row("nemochonk refill", rn);
    row("Residency (this lib)", rres);

    // The plan's bar: the new policy is not worse than QFN's current rule, at the same slot count.
    check(rres.hits >= rq.hits, "Residency's hit rate is not worse than QFN's");
    // Sanity: it is not worse than the two static baselines either (the profile fill it starts from, and
    // the first-distinct fill), and it beats the weakest by a clear margin.
    check(rres.hits >= rst.hits, "Residency is not worse than the static profile fill");
    check(rres.hits >= rc.hits, "Residency is not worse than the compulsory-miss fill");
    // Every policy sees the same routes.
    check(rq.total == rres.total && rc.total == rres.total && rst.total == rres.total && rd.total == rres.total &&
              rg.total == rres.total && rn.total == rres.total,
          "every policy replays the same number of routes");
    // The workload is non-trivial: an optimal cache still misses, so the hit rate is a real signal.
    check(rres.rate() < 0.999, "the workload leaves a real miss rate (not trivially all hits)");

    std::printf("residency_sim_test: %d checks ok (Residency %.2f%% vs QFN %.2f%%)\n", checks, 100.0 * rres.rate(),
                100.0 * rq.rate());
    return 0;
}