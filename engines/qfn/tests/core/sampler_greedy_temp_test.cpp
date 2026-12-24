// Strata #9485's greedy normalization, host side: the one test every temperature decision in the engine reads
// (include/saguaro_qfn/kernels/sampler.hpp's sampler_greedy_request, over kSampleTempFloor) - the routing in
// src/kernels/cuda/sampler.cu, the serve path's per-request flag in src/program/generate.cpp, the verifier's
// sampled decision in src/core/verify.cpp and the drafter's coupled gate in src/core/mtp.cpp all call it, so
// pinning it pins all of them.  The plan's cases: temperature 0, NaN and the subnormal 1e-40 are greedy (the
// kernel's argmax for them is sampler_parity's fixture 19); above the floor the decision is exactly what it
// was before the fix, so no sampled request changes.  Header-only, CPU, no device.
#include "saguaro_qfn/kernels/sampler.hpp"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
int failures = 0, checks = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
    ++checks;
}

// the decision for one parameter set
bool greedy_at(float temperature, bool greedy_flag) {
    strata::kernels::SamplerParams p;
    p.greedy = greedy_flag;
    p.temperature = temperature;
    return strata::kernels::sampler_greedy_request(p);
}
}  // namespace

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = -std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    constexpr float flt_min = FLT_MIN;   // <cfloat>'s FLT_MIN: the check below verifies the floor IS the smallest normal float
    check(strata::kernels::kSampleTempFloor == flt_min, "the floor is FLT_MIN, the smallest normal float");

    // the plan's pin - the decision half of "temperature 0, NaN, 1e-40 all argmax": with the greedy flag false
    // (what a client's NaN leaks past), every one of these is a greedy request
    check(greedy_at(0.0f, false), "T=0, greedy flag false, is greedy");
    check(greedy_at(-0.0f, false), "T=-0.0, greedy flag false, is greedy");
    check(greedy_at(qnan, false), "NaN, greedy flag false, is greedy (the bug: it used to sample with inv_t = 0)");
    check(greedy_at(snan, false), "signalled NaN, greedy flag false, is greedy");
    check(greedy_at(1e-40f, false), "subnormal 1e-40, greedy flag false, is greedy (1/t overflows float)");
    check(greedy_at(std::numeric_limits<float>::denorm_min(), false), "the smallest subnormal is greedy");
    check(greedy_at(-1.0f, false), "T=-1, greedy flag false, is greedy");
    check(greedy_at(-inf, false), "T=-inf, greedy flag false, is greedy");
    check(greedy_at(flt_min, false), "T=FLT_MIN itself, greedy flag false, is greedy (at or below the floor)");
    // the greedy flag wins at any temperature, and the normalized temperatures are greedy with it set too
    check(greedy_at(1.0f, true), "the greedy flag alone makes a request greedy");
    check(greedy_at(qnan, true), "NaN with the greedy flag set is greedy");
    check(greedy_at(1e-40f, true), "1e-40 with the greedy flag set is greedy");

    // above the floor: sampling, exactly as before the fix - the decision is `temperature > 0` there, as it was
    check(!greedy_at(std::nextafter(flt_min, inf), false), "nextafter(FLT_MIN) still samples");
    check(!greedy_at(1e-30f, false), "a deliberately tiny but normal temperature still samples");
    check(!greedy_at(0.5f, false), "T=0.5 still samples");
    check(!greedy_at(1.0f, false), "T=1.0 still samples");
    check(!greedy_at(inf, false), "T=+inf still samples (inv_t = 0, the pre-fix behaviour - unchanged)");

    // the guard's own promise: every temperature that samples has a finite 1/t (the inv_t sites' division)
    for (float t : {std::nextafter(flt_min, inf), 1e-30f, 0.5f, 1.0f, 2.5f, inf}) {
        const float inv_t = t > strata::kernels::kSampleTempFloor ? 1.0f / t : 0.0f;
        check(std::isfinite(inv_t), "a sampling temperature's inv_t is finite");
    }

    if (failures != 0) {
        std::printf("sampler_greedy_temp_test: %d of %d checks FAILED\n", failures, checks);
        return EXIT_FAILURE;
    }
    std::printf("sampler_greedy_temp_test: ok (%d checks)\n", checks);
    return EXIT_SUCCESS;
}
