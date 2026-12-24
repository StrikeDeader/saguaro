// runtime/sample/tests/fixture_lcg.hpp - the recorded-fixture logit source, shared by the recorder
// (record_logits_gen.cpp) and the test (sample_chain_test.cpp): the same seed and injection table rebuild the
// same logits, bit for bit, in both - so recorded_logits.inc stores seeds and injections, not float dumps,
// and nothing here may change without re-recording.
//
// The LCG is splitmix64 (the same mixer the sampler's Gumbel noise hashes with); the plain values land in
// [-8, 8) so the fixtures exercise real softmax mass, and the injection table overwrites chosen positions
// with the edges the kernels document: -inf, NaN, +inf, +-0, subnormals, big values and exact ties.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fixture {

inline float fb(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

inline uint32_t ub(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof b);
    return b;
}

inline uint64_t next(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z;
}

inline float plain(uint64_t& s) {
    return (float) (((double) (next(s) >> 11) * (1.0 / 9007199254740992.0)) * 16.0 - 8.0);
}

// The injection kinds (the recorded table stores the kind, both sides rebuild the same value).
enum Kind : int {
    kPlain = 0,     // the LCG's own value (an injection of this kind is a no-op, kept for table symmetry)
    kNegInf,        // banned: never picked, and the penalties' multiply branch
    kNaN,           // never wins a `>`; the #9485 story's garbage input
    kPosInf,
    kZero,
    kNegZero,       // -0 and +0 compare equal: the tie falls to the id, as the kernel's note has it
    kSubnormal,     // 1e-40f: the temperature floor's cousin in the logits
    kBig,           // 1e30f: exp() of it overflows without the max-subtraction the chain does
    kNegBig,        // -1e30f
    kTie,           // equal to l[0]: an exact tie the lowest-index rule must resolve
};

struct Inject {
    int pos;
    int kind;
};

// One row's logits: the LCG's plain values ascending, then the injections overwrite their positions.
inline std::vector<float> logits(uint64_t seed, int nv, const std::vector<Inject>& inj) {
    uint64_t s = seed;
    std::vector<float> l((size_t) nv);
    for (int v = 0; v < nv; ++v) l[(size_t) v] = plain(s);
    for (const Inject& e : inj) {
        if (e.pos < 0 || e.pos >= nv) continue;
        switch (e.kind) {
            case kPlain: break;
            case kNegInf: l[(size_t) e.pos] = -INFINITY; break;
            case kNaN: l[(size_t) e.pos] = fb(0x7FC00000u); break;
            case kPosInf: l[(size_t) e.pos] = INFINITY; break;
            case kZero: l[(size_t) e.pos] = 0.0f; break;
            case kNegZero: l[(size_t) e.pos] = -0.0f; break;
            case kSubnormal: l[(size_t) e.pos] = 1e-40f; break;
            case kBig: l[(size_t) e.pos] = 1e30f; break;
            case kNegBig: l[(size_t) e.pos] = -1e30f; break;
            case kTie: l[(size_t) e.pos] = l[0]; break;
        }
    }
    return l;
}

// One row's penalty history: ids in [-1, nv + 5) - the -1 and the out-of-range tail are the kernel's
// "ignored" entries (the bitmap drops them; the count scan never matches a candidate id).
inline std::vector<int> history(uint64_t seed, int len, int nv) {
    uint64_t s = seed ^ 0xD1B54A32D192ED03ull;
    std::vector<int> h((size_t) len);
    for (int i = 0; i < len; ++i) h[(size_t) i] = (int) (next(s) % (uint64_t) (nv + 6)) - 1;
    return h;
}

}  // namespace fixture