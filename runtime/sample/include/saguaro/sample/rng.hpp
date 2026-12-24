// runtime/sample/include/saguaro/sample/rng.hpp - the sampler's counter RNG (PLAN-migration P8 item 1;
// ref/ARCH-saguaro.md 8: "counter RNG keyed (seed, request, position)").
//
// Both draws are transcriptions of QFN's device kernels (engines/qfn/src/kernels/cuda/sampler.cu's
// `philox_uniform` / `gumbel_exp`, and the host twins `host_philox_uniform` / `host_gumbel_exp` in
// engines/qfn/src/kernels/sampler_parity.cpp), and `runtime/sample/tests/record_logits_gen.cpp` pins the host
// values bit-for-bit against those twins over a large random input space before anything ships.
//
// The draw is a pure function of (seed, counter): no stream state, so a row's pick is reproducible from the
// request's seed and the row's absolute position alone, a paused conversation resumes mid-window, and the
// verifier's three counter spaces below cannot collide with the sampler's.
#pragma once

#include <cmath>
#include <cstdint>

namespace saguaro::sample {

// The verify window's counter spaces (strata::core::spec_prob.hpp's kSpecCtr* - the same values, one home):
// three disjoint Philox counter spaces keyed by the row's position, so a row's accept draw, residual draw and
// plain sample never collide, and the drafter's own draw has its own.
inline constexpr uint64_t kCtrPick = 0ull;
inline constexpr uint64_t kCtrAccept = 1ull << 62;
inline constexpr uint64_t kCtrResid = 1ull << 63;
inline constexpr uint64_t kCtrDraft = 1ull << 61;

// One Philox4x32-10 round.  `__umulhi(a, b)` is the high half of a 32x32 multiply, spelled here as the host
// always spells it.
inline uint32_t philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0,
                                 uint32_t k1) {
    const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);
    const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    return 0;
}

// The sampler's uniform draw: Philox4x32-10 over (seed, counter), 24 bits of mantissa, so the value is uniform
// in [0,1) with no rounding to 1.0.
inline float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) philox4x32_round(c0, c1, c2, c3, (uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// The Gumbel-max noise: Exp(1) from a splitmix64 hash of (seed, counter, token id).  The pick
// argmax_i p_i / E_i is an exact sample of p, and unlike the inverse-CDF pick over a sorted list the noise a
// token gets does not depend on which other tokens survived the cut - a drafter whose candidate set differs
// from the target's still agrees with it on the tokens they share ("support invariant").
inline double gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);   // (0, 1), never 0 or 1
    return -std::log(u);
}

// The counter RNG the verify path takes (ref/ARCH-saguaro.md 8's `Rng&`): the request's seed and the window's
// first position; `at(pos)` is the plain-space draw, the spaces' constants offset the position.
struct CounterRng {
    uint64_t seed = 0;
    uint64_t counter = 0;   // the window's first position, as Params::counter
    float at(uint64_t space, uint64_t pos) const { return philox_uniform(seed, (counter + pos) | space); }
    float pick(uint64_t pos) const { return philox_uniform(seed, counter + pos); }
    float accept(uint64_t pos) const { return philox_uniform(seed, (counter + pos) | kCtrAccept); }
    float resid(uint64_t pos) const { return philox_uniform(seed, (counter + pos) | kCtrResid); }
    float draft(uint64_t pos) const { return philox_uniform(seed, (counter + pos) | kCtrDraft); }
};

}  // namespace saguaro::sample