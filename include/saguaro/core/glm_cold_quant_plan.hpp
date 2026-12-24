// include/saguaro/core/glm_cold_quant_plan.hpp - S3 (c): mixed-precision residency for the GLM pool, the PLAN
// side.  Opt-in (SAGUARO_GLM_COLD_QUANT, default off); the arithmetic is pure so a CPU test can pin it (the
// engines/qfn cold_quant_plan.hpp pattern, kept apart because the main engine and the QFN engine build apart).
//
// **THE LEVER (docs/S3-9070-CPU-LANE.md (c)).** The lane's cost is linear in the miss rate and the pool is
// byte-limited: on the 9070 XT the pool holds ~2,700 of 12,960 experts (step 6's residency line) and the rest
// ride the lane - 78 experts a token, 19.5 of 49 ms.  A COLD expert - ranked at the bottom of the profile's
// counts, routed rarely - does not need the pack's quant to be worth holding: at a smaller quant it costs a
// fraction of its full KL (docs/QUANT-PLAN.md's 3.5 -> 3.0-bit step is ~0.07 KL for the FULL model; a
// bottom-of-table expert carries a small share of its layer's routing), and the freed bytes make the
// next-ranked expert resident.  KL-bounded and greedy: take experts hot -> cold at the pack's quant while the
// budget fits them; when the next one does not, downgrade the COLDEST taken one (it stays resident, smaller),
// spend its KL, and retry - until the KL budget is spent or the ranking runs out.
//
// **WHAT THIS FILE IS.** The plan only: which residents hold which quant, the bytes, the KL spent, and how
// many more experts that buys over the plain sizing.  GLM's pool is uniform-stride per layer - realizing the
// plan needs a sized-slot side and kernels for the second quant, both card work; until they are built the
// engine reports this plan and does not apply it (fast_warm's INFO line says so).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace maya::core {

struct ColdQuantPlan {
    bool planned = false;            // false: nothing to plan (no ranking, no budget, or no smaller quant)
    std::vector<int64_t> slot_bytes; // per resident slot, hot -> cold: the pack's blob or the smaller one
    long long n_full = 0;            // residents at the pack's quant
    long long n_small = 0;           // residents at the smaller quant
    long long bytes_used = 0;
    long long bytes_plain = 0;       // what the same ranking cost with no downgrades (the plain sizing)
    double kl_per_expert = 0;
    double kl_budget = 0;
    double kl_spent = 0;

    /// Residents the plain sizing (no downgrades) holds in the same budget - the comparison line.
    long long plain_count() const { return plain_n_; }

    /// The INFO line: what the plan spends and buys.
    std::string summary() const {
        char b[256];
        std::snprintf(b, sizeof b,
                      "%lld residents (%lld at the pack's quant, %lld cold ones at the smaller quant), "
                      "%.2f GiB, KL %.4f of %.4f spent; the plain sizing held %lld experts in the same bytes",
                      n_full + n_small, n_full, n_small, (double) bytes_used / 1073741824.0,
                      kl_spent, kl_budget, bytes_plain > 0 ? (long long) plain_count() : n_full + n_small);
        return b;
    }

    long long plain_n_ = 0;   // residents at the pack's quant alone, same budget (set by the planner)
};

/// The plan. `ranked`: (layer, expert) hot -> cold (the profile's seeded counts). `blob_full`: the pack's slot
/// stride per layer (indexed by absolute layer). `small_fraction`: the smaller quant's blob as a fraction of
/// the pack's (0..1; >= 1 or <= 0: nothing to plan). `kl_per_expert`: the measured KL cost of downgrading one
/// expert (the quant pair's step scaled by a bottom-of-table routing share); `kl_budget`: the total the plan
/// may spend.
inline ColdQuantPlan plan_cold_quant(long long budget_bytes,
                                     const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                     const std::vector<long long>& blob_full,
                                     double small_fraction, double kl_per_expert, double kl_budget) {
    ColdQuantPlan p;
    if (budget_bytes <= 0 || ranked.empty() || blob_full.empty() || !(small_fraction > 0.0) ||
        !(small_fraction < 1.0))
        return p;
    p.kl_per_expert = kl_per_expert > 0.0 ? kl_per_expert : 0.0;
    p.kl_budget = kl_budget > 0.0 ? kl_budget : 0.0;

    // the plain sizing first: how many experts the budget holds at the pack's quant (the comparison line)
    long long used = 0, plain = 0;
    for (const auto& pr : ranked) {
        const long long fb = blob_full[(size_t) pr.first];
        if (used + fb > budget_bytes) break;
        used += fb;
        ++plain;
    }
    p.bytes_plain = used;
    p.plain_n_ = plain;

    // the greedy plan, hot -> cold: take experts at the pack's quant while the budget fits them; when the
    // next one does not, downgrade the COLDEST taken resident (it stays resident, smaller - the estimate's
    // "coldest slice at the smaller quant"), spend its KL, and retry the next one at full.  Each downgrade
    // frees (1 - fraction) of a blob; a few of them buy the next resident.  Stop at the KL bound, when no
    // taken resident is left undowngraded, or when the ranking runs out.  (`used` restarts: the loop above
    // only measured the plain sizing.)
    used = 0;
    std::vector<int64_t> fulls;    // each taken expert's full blob, hot -> cold
    std::vector<char> is_small;    // and whether it has been downgraded
    size_t i = 0;
    while (i < ranked.size()) {
        const long long fb = blob_full[(size_t) ranked[i].first];
        if (used + fb <= budget_bytes) {
            used += fb;
            fulls.push_back(fb);
            is_small.push_back(0);
            ++p.n_full;
            ++i;
            continue;
        }
        long long j = -1;
        for (long long k = (long long) is_small.size() - 1; k >= 0; --k)
            if (!is_small[(size_t) k]) { j = k; break; }
        if (j < 0) break;                              // nothing left to downgrade
        const long long fbj = fulls[(size_t) j];
        const long long sbj = (long long) ((double) fbj * small_fraction);
        if (sbj >= fbj) break;                         // the "smaller" quant is not smaller: stop
        if (p.kl_spent + p.kl_per_expert > p.kl_budget + 1e-12) break;   // the KL bound
        is_small[(size_t) j] = 1;
        --p.n_full;
        ++p.n_small;
        used -= fbj - sbj;
        p.kl_spent += p.kl_per_expert;
    }
    p.bytes_used = used;
    p.planned = p.n_full + p.n_small > 0;
    for (size_t k = 0; k < fulls.size(); ++k)
        p.slot_bytes.push_back(is_small[k] ? (long long) ((double) fulls[k] * small_fraction) : fulls[k]);
    return p;
}

}  // namespace maya::core
