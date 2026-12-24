// include/saguaro_qfn/core/verify_method.hpp - THE temperature table: which draft-verify method a request verifies by.
//
// SPEC DRAFT-1 (exact distribution): with drafting, every output token follows the target's own sampling chain
// exactly.  Two methods keep it exactly:
//   GreedyMatch - a draft is accepted exactly when greedy decode would have produced it (the verify window's
//     per-row argmax, bit for bit: include/saguaro_qfn/core/verify.hpp's header).
//   Rejection   - rejection (residual) sampling (core/spec_prob.hpp; Leviathan et al. / Chen et al.): the draft
//     d is accepted with probability min(1, p(d)/q(d)), and on a reject the row samples the residual
//     norm(max(0, p - q)) - never d.  Point-mass drafts (no list) are never q = 0.
//
// ONE table, one lookup, read by every verify decision in the engine - there is no per-engine switch and no
// user switch (DRAFT-1: "The engine picks the method by temperature ... there is no user switch").  The method
// follows from the request's temperature alone, through the sampler's ONE greedy test
// (saguaro_qfn/kernels/sampler.hpp's kSampleTempFloor and sampler_greedy_request): a temperature that is not
// usefully positive (<= 0, NaN, subnormal) is the greedy band; every usefully positive temperature is the
// sampled band.  No site may grow its own threshold - the two method switches this replaced (SAGUARO_SPEC_PROB,
// SAGUARO_SPEC_MIN_TEMP) were exactly the per-engine switches DRAFT-1 forbids.
//
// The table picks the method the verifier uses WHEN the drafter can supply its distributions q (the coupled
// machinery, SAGUARO_SPEC_COUPLED / --coupled-draft); where it cannot, the window keeps the exact-match rule,
// which is exact for a sampled request too (its output is the target's own sample either way).  Either way the
// output distribution is the target's chain - the statistical test (src/core/spec_prob_test.cpp) pins both
// methods against it, and the fixture test (src/core/verify_method_test.cpp) pins the table and the greedy
// band's token identity.
#pragma once

#include "saguaro_qfn/kernels/sampler.hpp"

namespace strata::core {

/// The two verify methods of DRAFT-1, both exact-distribution.
enum class VerifyMethod {
    kGreedyMatch,   ///< the greedy band: a draft is kept exactly when greedy decode would produce it
    kRejection,     ///< the sampled band: rejection (residual) sampling, accept min(1, p/q) else the residual
};

/// ONE row per temperature band, in lookup order: the first row the request's temperature matches wins.
/// `greedy` is the band test - the sampler's one greedy test (sampler.hpp), so NaN and subnormal temperatures
/// land in the greedy band as every other temperature decision in the engine does.
struct VerifyTempRow {
    const char* name;      ///< the band's name, for the load line and the tests
    bool greedy;           ///< the band test: the sampler's greedy test on the request's temperature
    VerifyMethod method;
};

/// The one table (SPEC DRAFT-1): temperature band -> verify method.
inline constexpr VerifyTempRow kVerifyTempTable[] = {
    {"temperature 0 (greedy)", true, VerifyMethod::kGreedyMatch},
    {"temperature > 0 (sampled)", false, VerifyMethod::kRejection},
};

/// The method a request's temperature picks: the table's first matching row.  The one decision every verify
/// path reads (no per-engine switch, no user switch - DRAFT-1).
inline VerifyMethod verify_method_for_temp(float temperature) {
    const bool is_greedy = !(temperature > strata::kernels::kSampleTempFloor);
    for (const VerifyTempRow& row : kVerifyTempTable)
        if (row.greedy == is_greedy) return row.method;
    return VerifyMethod::kGreedyMatch;   // unreachable: the two rows cover both bands
}

/// The method for a whole request: the sampler's own greedy flag included (its `greedy` with a positive
/// temperature is still the greedy band - the sampler would run the argmax).
inline VerifyMethod verify_method_for_request(const strata::kernels::SamplerParams& p) {
    if (p.greedy) return VerifyMethod::kGreedyMatch;
    return verify_method_for_temp(p.temperature);
}

inline const char* verify_method_name(VerifyMethod m) {
    return m == VerifyMethod::kRejection ? "rejection" : "greedy match";
}

}  // namespace strata::core
