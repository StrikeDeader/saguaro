// src/kernels/router_pick_parity.cpp - the native router's pick rewrite against the loop it replaces, bitwise,
// on the CPU (host-only: no CUDA, no GPU, runs anywhere).
//
// The rewrite (Basalt c6dc00aa6 / e93ed1a79's shape, our own code - see native_router_pick.hpp) replaced the
// per-pick rescan of every lane's experts + the dynamic-index clear + the (float, id) butterfly with: a
// bitonic sort of each lane's experts once, two integer reductions per pick (the largest head key, then the
// smallest packed (slot, lane) among the lanes holding it), and the winner's lane popping its head.  The claim
// is that the two shapes land on the same expert in the same order with the same bits - the picks, the ids,
// the weights and the Turbo drop/skip outcomes alike - so this test runs both shapes over the same rows and
// compares their outputs bit for bit.
//
// WHAT IS SIMULATED, AND WHAT IS NOT.  One warp (32 lanes) per row, the kernel's own steps in order: the
// softmax normalisation (the fmaxf maximum chain, expf, the warp_sum butterfly, the reciprocal, the NaN guard
// to -FLT_MAX), the pick loop, and the tail (the turbo keep/alive rule, the ids, the per-lane selected_sum
// accumulated by winning expert lane in selection order, the clamped renormalisation, the drop/skip counters
// and the skip-usage table).  The xor butterflies run step by step exactly as the kernel's __shfl_xor_sync
// loops do; a reduction's result is order-independent (max/min/sum over a total order), so the simulation
// lands where the warp lands.  What is NOT here: the device expf's bits (the host's expf stands in - both
// shapes see the same values, which is all the equivalence claim needs), the shared-memory and launch
// details, and the kernel-vs-spec question (router_top10_parity / turbo_skip_parity / native_multi_parity /
// route_resident_parity carry that on the card; this test's baseline is the loop that ships today).
//
// The rows are built for the corners the rewrite could break: mass ties (the tie rule - the smallest expert
// index - decides), underflow to +0 (every value tied), NaN and +-inf logits (the -FLT_MAX guard and the
// all-NaN maximum), injected value sets (subnormals, -FLT_MAX, +0, all-tied rows), and the turbo tables
// (drop, skip bar, residency rows) on top of every distribution.  Shapes: 256/8 (Qwen4's, V = 8) and
// 512/10 (Flash-Next's, V = 16).  The sort itself is checked exhaustively at V = 8 (all 40320 orderings) and
// at random, duplicated and adversarial inputs at V = 16, and the key map's roundtrip and order with it.
//
// THE VALUE DOMAIN.  The two shapes are bit-identical on every value the normaliser can produce: the
// softmax outputs are >= +0 (expf underflows to +0, never -0 or -inf), the NaN guard's -FLT_MAX, and the
// all-underflow row's -FLT_MAX everywhere.  Outside that domain the shapes may differ by design, and this
// test does not inject there: -INFINITY, which the old shape's clear (values[i] = -INFINITY) is a no-op
// against - so a row of all -INFINITY re-picks the same expert while the pop moves on - and -0.0, which
// mono orders below +0.0 while the floats tie it (the key map's documented +-0 exception).  Neither value
// can reach a pick: the logits are finite F32 (the contract in native_router.hpp) and every value above is
// built from them by expf and one multiply.
//
// Build and run (host-only):
//   g++ -std=c++20 -O2 -Wall -Wextra -I engines/qfn/include
//       engines/qfn/src/kernels/router_pick_parity.cpp -o router_pick_parity && ./router_pick_parity
// Exit 0: every row bitwise identical between the two shapes; 1: any difference.
#include "saguaro_qfn/kernels/native_router_pick.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

using strata::kernels::router_pick::mono;
using strata::kernels::router_pick::pack;
using strata::kernels::router_pick::pack_i;
using strata::kernels::router_pick::pack_key;
using strata::kernels::router_pick::sort_desc;
using strata::kernels::router_pick::unmono;

constexpr int kLanes = 32;
constexpr float kClamp = 6.103515625e-5f;   // 2**-14, the renormalisation clamp

// ---- the warp's reductions, step by step as the kernel's __shfl_xor_sync loops run them ----------------

struct FId {
    float v;
    int id;
};

// The old shape's (value, id) butterfly: a strictly greater value wins, an equal value the smaller id.
void butterfly_fid(FId st[kLanes]) {
    for (int mask = 16; mask; mask >>= 1) {
        FId tmp[kLanes];
        for (int l = 0; l < kLanes; ++l) {
            const FId o = st[l ^ mask], m = st[l];
            tmp[l] = (o.v > m.v || (o.v == m.v && o.id < m.id)) ? o : m;
        }
        std::memcpy(st, tmp, sizeof(FId) * kLanes);
    }
}

float butterfly_sum(float v[kLanes]) {
    for (int mask = 16; mask; mask >>= 1) {
        float tmp[kLanes];
        for (int l = 0; l < kLanes; ++l) tmp[l] = v[l] + v[l ^ mask];
        std::memcpy(v, tmp, sizeof(float) * kLanes);
    }
    return v[0];
}

float butterfly_max_f(float v[kLanes]) {
    for (int mask = 16; mask; mask >>= 1) {
        float tmp[kLanes];
        for (int l = 0; l < kLanes; ++l) tmp[l] = fmaxf(v[l], v[l ^ mask]);
        std::memcpy(v, tmp, sizeof(float) * kLanes);
    }
    return v[0];
}

// The new shape's two integer reductions (the kernel's warp_max_u32 / warp_min_u32 over the lanes' heads).
uint32_t butterfly_max_u32(uint32_t v[kLanes]) {
    for (int mask = 16; mask; mask >>= 1) {
        uint32_t tmp[kLanes];
        for (int l = 0; l < kLanes; ++l) tmp[l] = v[l] > v[l ^ mask] ? v[l] : v[l ^ mask];
        std::memcpy(v, tmp, sizeof(uint32_t) * kLanes);
    }
    return v[0];
}

uint32_t butterfly_min_u32(uint32_t v[kLanes]) {
    for (int mask = 16; mask; mask >>= 1) {
        uint32_t tmp[kLanes];
        for (int l = 0; l < kLanes; ++l) tmp[l] = v[l] < v[l ^ mask] ? v[l] : v[l ^ mask];
        std::memcpy(v, tmp, sizeof(uint32_t) * kLanes);
    }
    return v[0];
}

// ---- one row, one shape --------------------------------------------------------------------------------

// The kernel's tier_resident (native_router.cu), for the turbo arm of the tail.
bool tier_resident(int bar, const int32_t* res, const int32_t* ram, int e) {
    if (res == nullptr) return true;
    if (res[e] >= 0) return true;
    return bar >= 2 && ram != nullptr && ram[e] >= 0;
}

struct Row {
    const float* vals;      // the row's logits (normalised) or injected values, indexed [lane + 32 * i]
    bool inject;            // true: the values go in as they are (no softmax normalisation)
    int drop;               // the turbo drop table's entry for the row (0: none)
    int bar;                // the turbo skip bar (0: off, 1: VRAM, 2: VRAM or RAM)
    const int32_t* res;     // the residency row
    const int32_t* ram;     // the RAM-tier row
};

template <int NE, int K, bool NEW>
void run_row(const Row& row, int32_t* ids, float* weights, int* n_drop, int* n_skip, int32_t* usage) {
    constexpr int V = NE / kLanes;
    float values[kLanes][V];
    uint64_t sk[kLanes][V];
    int head[kLanes] = {};
    for (int l = 0; l < kLanes; ++l)
        for (int i = 0; i < V; ++i) values[l][i] = row.vals[l + i * kLanes];

    if (!row.inject) {
        // The kernel's normalisation: the per-lane maximum, the warp's fmaxf chain, expf, the per-lane sum
        // in index order, the warp_sum butterfly, the reciprocal, the multiply and the NaN guard.
        float lm[kLanes];
        for (int l = 0; l < kLanes; ++l) {
            float m = -INFINITY;
            for (int i = 0; i < V; ++i) m = fmaxf(m, values[l][i]);
            lm[l] = m;
        }
        const float maximum = butterfly_max_f(lm);
        float sums[kLanes] = {};
        for (int l = 0; l < kLanes; ++l) {
            float s = 0.0f;
            for (int i = 0; i < V; ++i) {
                values[l][i] = expf(values[l][i] - maximum);
                s += values[l][i];
            }
            sums[l] = s;
        }
        const float reciprocal = 1.0f / butterfly_sum(sums);
        for (int l = 0; l < kLanes; ++l)
            for (int i = 0; i < V; ++i) {
                values[l][i] *= reciprocal;
                if (std::isnan(values[l][i])) values[l][i] = -FLT_MAX;
            }
    }

    if constexpr (NEW) {
        for (int l = 0; l < kLanes; ++l) {
            for (int i = 0; i < V; ++i) sk[l][i] = pack(values[l][i], i);
            sort_desc<V>(sk[l]);
        }
    }

    // The turbo keep (turbo_keep in native_router.cu).
    const int keep = row.drop <= 0 ? K : (row.drop >= K - 1 ? 1 : K - row.drop);
    int nd = 0, ns = 0;
    float selected_sum[kLanes] = {};
    float selected[kLanes] = {};
    bool alive_lane[kLanes];
    for (int l = 0; l < kLanes; ++l) alive_lane[l] = true;
    int top1 = 0;

    for (int rank = 0; rank < K; ++rank) {
        int expert = 0;
        float best = 0.0f;
        if constexpr (NEW) {
            uint32_t hk[kLanes];
            for (int l = 0; l < kLanes; ++l) hk[l] = head[l] < V ? pack_key(sk[l][head[l]]) : 0u;
            uint32_t hm[kLanes];   // the kernel's warp_max_u32 takes its value by value: hk survives the
            std::memcpy(hm, hk, sizeof(hk));   // reduction, and the == m test below reads each lane's own head
            const uint32_t m = butterfly_max_u32(hm);   // 0 sits below every real key
            uint32_t cand[kLanes];
            for (int l = 0; l < kLanes; ++l) {
                const int slot = head[l] < V ? pack_i(sk[l][head[l]]) : 0;
                cand[l] = hk[l] == m ? ((uint32_t) slot << 5) | (uint32_t) l : 0xFFFFFFFFu;
            }
            const uint32_t won = butterfly_min_u32(cand);
            expert = (int) (won & 31) + 32 * (int) (won >> 5);
            best = unmono(m);
            head[expert % kLanes]++;   // the winner's lane pops its head
        } else {
            FId st[kLanes];
            for (int l = 0; l < kLanes; ++l) {
                float b = values[l][0];
                int e = l;
                for (int i = 1; i < V; ++i)
                    if (values[l][i] > b) {   // strictly greater: the smallest in-lane index keeps a tie
                        b = values[l][i];
                        e = l + 32 * i;
                    }
                st[l] = FId{b, e};
            }
            butterfly_fid(st);
            expert = st[0].id;
            best = st[0].v;
            values[expert % kLanes][expert / kLanes] = -INFINITY;   // the winner's lane clears its expert
        }
        if (rank == 0) top1 = expert;
        // The tail, as the kernel runs it (the owner lane's writes are one row's worth, so they run once).
        bool alive = rank < keep;
        if (alive && rank > 0 && row.bar != 0 && !tier_resident(row.bar, row.res, row.ram, expert)) alive = false;
        ids[rank] = alive ? expert : top1;
        if (alive) selected_sum[expert % kLanes] += best;   // by WINNING EXPERT lane, in selection order
        if (rank < kLanes) {
            selected[rank] = best;
            alive_lane[rank] = alive;
        }
        if (!alive && rank > 0) {
            if (rank >= keep) ++nd;
            else {
                ++ns;
                ++usage[expert];
            }
        }
    }

    const float ss = butterfly_sum(selected_sum);
    const float inv = 1.0f / fmaxf(ss, kClamp);
    for (int l = 0; l < K; ++l) weights[l] = (l < keep && alive_lane[l]) ? selected[l] * inv : 0.0f;
    *n_drop = nd;
    *n_skip = ns;
}

// ---- the rows -------------------------------------------------------------------------------------------

struct RowSet {
    std::vector<std::vector<float>> vals;   // per row: the logits or the injected values
    std::vector<char> inject;
    std::vector<int> drop, bar;
    std::vector<std::vector<int32_t>> res, ram;
};

template <int NE, int K>
RowSet make_rows(std::mt19937& rng) {
    RowSet rs;
    std::normal_distribution<float> g(0.0f, 1.0f);
    auto add = [&](std::vector<float> v, bool inject) {
        rs.vals.push_back(std::move(v));
        rs.inject.push_back(inject ? 1 : 0);
        rs.drop.push_back((int) (rng() % (K + 3)));
        rs.bar.push_back((int) (rng() % 3));
        std::vector<int32_t> r(NE), m(NE);
        for (auto& x : r) x = (rng() % 1000) / 1000.0 < 0.75 ? (int32_t) (rng() % 64) : -1;
        for (auto& x : m) x = (rng() % 1000) / 1000.0 < 0.5 ? (int32_t) (rng() % 64) : -1;
        rs.res.push_back(std::move(r));
        rs.ram.push_back(std::move(m));
    };

    // 1. random normal logits
    for (int t = 0; t < 400; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) x = g(rng);
        add(std::move(v), false);
    }
    // 2. wide logits: most values underflow to +0 - every one of them tied
    for (int t = 0; t < 200; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) x = g(rng) * 40.0f;
        add(std::move(v), false);
    }
    // 3. all logits equal: every value tied, the id rule decides all K picks
    for (int t = 0; t < 64; ++t) {
        std::vector<float> v(NE, 0.5f);
        add(std::move(v), false);
    }
    // 4. two-valued logits: two mass-tied clusters
    for (int t = 0; t < 128; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) x = (rng() % 2) ? 0.0f : 1.0f;
        add(std::move(v), false);
    }
    // 5. integer-valued logits: heavy ties after expf
    for (int t = 0; t < 128; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) x = (float) (int) (g(rng) * 2.0f);
        add(std::move(v), false);
    }
    // 6. NaNs among the logits (the guard's -FLT_MAX)
    for (int t = 0; t < 128; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) x = (rng() % 10) ? g(rng) : NAN;
        add(std::move(v), false);
    }
    // 7. all NaN: the maximum stays -INFINITY, every value NaN -> -FLT_MAX
    for (int t = 0; t < 16; ++t) {
        std::vector<float> v(NE, NAN);
        add(std::move(v), false);
    }
    // 8. all -inf: expf(-inf - -inf) = NaN -> the guard
    for (int t = 0; t < 16; ++t) {
        std::vector<float> v(NE, -INFINITY);
        add(std::move(v), false);
    }
    // 9. +-inf mixed with finite logits
    for (int t = 0; t < 64; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) {
            const int r = rng() % 4;
            x = r == 0 ? INFINITY : (r == 1 ? -INFINITY : g(rng));
        }
        add(std::move(v), false);
    }
    // 10. injected values from a corner pool: subnormals, the clamp, -FLT_MAX, +0 - the normaliser's own
    //     domain (see the header note: -INFINITY and -0.0 cannot arise, and there the shapes differ by design)
    {
        const float pool[] = {0.0f, 1e-45f, 6.103515625e-5f, 0.5f, 1.0f, 2.0f, -FLT_MAX, 1e-30f, -1e-30f,
                              0.25f, -0.75f};
        for (int t = 0; t < 256; ++t) {
            std::vector<float> v(NE);
            for (auto& x : v) x = pool[rng() % (sizeof(pool) / sizeof(pool[0]))];
            add(std::move(v), true);
        }
    }
    // 11. injected all -FLT_MAX: the guard's value everywhere (the all-underflow row's shape), every pick tied
    for (int t = 0; t < 16; ++t) {
        std::vector<float> v(NE, -FLT_MAX);
        add(std::move(v), true);
    }
    // 12. injected all equal: every pick tied
    for (int t = 0; t < 16; ++t) {
        std::vector<float> v(NE, 0.25f);
        add(std::move(v), true);
    }
    // 13. injected near-ties: floats one ulp apart and exactly equal, mixed
    for (int t = 0; t < 64; ++t) {
        std::vector<float> v(NE);
        for (auto& x : v) {
            const float base = (rng() % 2) ? 0.5f : 1.0f;
            x = (rng() % 3) ? base : std::nextafterf(base, 2.0f);
        }
        add(std::move(v), true);
    }
    return rs;
}

template <int NE, int K>
int check_shape(const char* shape, std::mt19937& rng) {
    const RowSet rs = make_rows<NE, K>(rng);
    int bad = 0;
    for (size_t t = 0; t < rs.vals.size(); ++t) {
        const Row row{rs.vals[t].data(), rs.inject[t] != 0, rs.drop[t], rs.bar[t], rs.res[t].data(),
                      rs.ram[t].data()};
        int32_t ids_o[K], ids_n[K];
        float w_o[K], w_n[K];
        int nd_o = 0, ns_o = 0, nd_n = 0, ns_n = 0;
        std::vector<int32_t> u_o(NE, 0), u_n(NE, 0);
        run_row<NE, K, false>(row, ids_o, w_o, &nd_o, &ns_o, u_o.data());
        run_row<NE, K, true>(row, ids_n, w_n, &nd_n, &ns_n, u_n.data());
        if (std::memcmp(ids_o, ids_n, sizeof(ids_o)) != 0 || std::memcmp(w_o, w_n, sizeof(w_o)) != 0 ||
            nd_o != nd_n || ns_o != ns_n || u_o != u_n) {
            if (bad < 5) {
                std::printf("  MISMATCH %s row %zu: ids", shape, t);
                for (int i = 0; i < K; ++i) std::printf(" %d/%d", ids_o[i], ids_n[i]);
                std::printf("  weights");
                for (int i = 0; i < K; ++i) std::printf(" %a/%a", w_o[i], w_n[i]);
                std::printf("  drop %d/%d skip %d/%d\n", nd_o, nd_n, ns_o, ns_n);
            }
            ++bad;
        }
    }
    std::printf("%-9s %4zu rows: ids+weights+counters %s\n", shape, rs.vals.size(),
                bad ? "*** DIFFER ***" : "bitwise identical");
    return bad;
}

// ---- the sort and the key map ----------------------------------------------------------------------------

template <int V>
bool sort_ok(const std::vector<uint64_t>& in) {
    std::vector<uint64_t> sk = in;
    sort_desc<V>(sk.data());
    for (int i = 1; i < V; ++i)
        if (sk[i - 1] < sk[i]) return false;
    std::vector<uint64_t> a = in, b = sk;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;   // a descending sort that kept the multiset
}

int check_sort(std::mt19937_64& rng) {
    int bad = 0;
    {   // V = 8: every ordering of 8 distinct keys
        std::vector<uint64_t> base = {1, 2, 3, 4, 5, 6, 7, 8};
        long long n = 0;
        do {
            if (!sort_ok<8>(base)) {
                std::printf("  sort V=8 FAIL at a permutation\n");
                ++bad;
                break;
            }
            ++n;
        } while (std::next_permutation(base.begin(), base.end()));
        std::printf("sort V=8:  %lld permutations\n", n);
    }
    for (int t = 0; t < 100000 && !bad; ++t) {   // V = 16: random, duplicated, adversarial
        std::vector<uint64_t> v(16);
        for (auto& x : v) x = rng() % 7;
        if (!sort_ok<16>(v)) {
            std::printf("  sort V=16 FAIL (duplicates)\n");
            ++bad;
            break;
        }
    }
    for (int t = 0; t < 100000 && !bad; ++t) {
        std::vector<uint64_t> v(16);
        for (auto& x : v) x = rng();
        if (!sort_ok<16>(v)) {
            std::printf("  sort V=16 FAIL (random)\n");
            ++bad;
            break;
        }
    }
    for (int t = 0; t < 2000 && !bad; ++t) {
        std::vector<uint64_t> v(16);
        for (int i = 0; i < 16; ++i) v[i] = (uint64_t) i;
        if (!sort_ok<16>(v)) {
            std::printf("  sort V=16 FAIL (ascending)\n");
            ++bad;
            break;
        }
        std::reverse(v.begin(), v.end());
        if (!sort_ok<16>(v)) {
            std::printf("  sort V=16 FAIL (descending)\n");
            ++bad;
            break;
        }
    }
    if (!bad) std::printf("sort V=16: random / duplicated / adversarial OK\n");

    // the key map: mono's roundtrip, and its order agreeing with the floats' (the +-0 exception cannot arise
    // in the router's domain - the softmax outputs are >= +0 and the guard's -FLT_MAX - and is skipped here)
    {
        std::mt19937 r(7);
        std::normal_distribution<float> g(0.0f, 1.0f);
        auto fbits = [](float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            return u;
        };
        for (int t = 0; t < 200000 && !bad; ++t) {
            const float f = (t % 4) ? g(r) : (float) (t % 2 ? -1 : 1) * (float) (t % 1000) * 1e-6f;
            if (fbits(unmono(mono(f))) != fbits(f)) {
                std::printf("  mono roundtrip FAIL\n");
                ++bad;
                break;
            }
        }
        std::vector<float> v;
        for (int t = 0; t < 20000; ++t) v.push_back(g(r));
        for (float f : {-FLT_MAX, -1e-30f, -1e-45f, 0.0f, 1e-45f, 1e-30f, 1.0f, FLT_MAX, INFINITY}) v.push_back(f);
        std::sort(v.begin(), v.end());
        for (size_t i = 1; i < v.size() && !bad; ++i) {
            if (v[i - 1] == 0.0f && v[i] == 0.0f) continue;   // the +-0 pair: mono orders it, the floats tie it
            if (mono(v[i - 1]) > mono(v[i])) {
                std::printf("  mono order FAIL\n");
                ++bad;
                break;
            }
        }
        if (!bad) std::printf("mono:   roundtrip + order OK\n");
    }
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    std::mt19937_64 rng64(20261211);
    bad += check_sort(rng64);
    std::mt19937 rng(2024);
    bad += check_shape<256, 8>("256/8", rng);
    bad += check_shape<512, 10>("512/10", rng);
    if (bad) {
        std::printf("router_pick_parity FAILED: %d\n", bad);
        return 1;
    }
    std::printf("router_pick_parity OK: the sort-once + pop shape is bitwise the loop it replaces\n");
    return 0;
}