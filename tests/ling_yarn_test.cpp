// tests/ling_yarn_test.cpp - the elastic YaRN math of src/ling (no GPU, no CUDA):
//  * rope_pair_d with no level (or freq_scale 1) must be the plain rotation bit for bit - the engine's
//    "exact below the trained 262144" claim: theta*1.0 and cos*1.0f are exact identities;
//  * the level step kv_rerotate_yarn_kernel applies to a stored k_pe row - rotate it by theta*(scale-1),
//    times mscale - must land on the row the level's own rotation would have stored
//    (R(scale*theta) = R(theta*(scale-1)) * R(theta) per pair).
// The same formulas as the device kernels, mirrored on the host.  This is the mirror test of the identity, not of
// the store: an engine k_pe row is half-precision and the kernel round-trips it through __half twice (read,
// level step, store), which the float/double arithmetic here does not model - the kernels vs. these numbers is
// the card check REPORT-l1-ling-elastic.md item 4 lists for the manager.  The factors below are inputs; the
// engine's own factor = ctx / ctx_train is ling_model.cu's arithmetic, not something this test checks.  The
// factor follows QFN's elastic configs (tools/qfn_fit.py): YaRN factor = ctx / 262144, freq_scale = 1/factor,
// ext_factor 0 -> mscale 1.
#include "../src/ling/ling_elastic.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

static const double kBase = 6e6;  // bailingmoe3.rope.freq_base (ref/ling.py: theta 6e6 over 64 dims)
static const int kNRot = 64;

static double inv_freq(int i) { return std::pow(kBase, -2.0 * (double) i / (double) kNRot); }

// ling_kernels.cu rope_pair_d, mirrored: the level's rotation (freq_scale `fs`, magnitude `ms`)
static void rope_pair_ref(float& a, float& b, int pos, int i, double fs, double ms) {
    const double theta = (double) pos * inv_freq(i) * fs;
    const float c = (float) std::cos(theta) * (float) ms, s = (float) std::sin(theta) * (float) ms;
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}

// ling_kernels.cu kv_rerotate_yarn_kernel, mirrored: move a stored plain row to the level
static void rerotate_ref(float& a, float& b, int pos, int i, double fs, double ms) {
    const double dtheta = (double) pos * inv_freq(i) * (fs - 1.0);
    const float c = (float) std::cos(dtheta) * (float) ms, s = (float) std::sin(dtheta) * (float) ms;
    const float x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}

int main() {
    std::mt19937 rng(20261201u);
    std::uniform_real_distribution<float> uni(-4.0f, 4.0f);
    int checks = 0, fails = 0;
    static const double kFactors[] = {1.0, 1.5, 2.0, 3.0, 4.0};
    for (int trial = 0; trial < 20000; ++trial) {
        const int pos = (int) (rng() % 1048576u);
        const int i = (int) (rng() % 32u);
        const double f = kFactors[trial % 5];
        const float x0 = uni(rng), x1 = uni(rng);

        // the row a plain run stores (level off), and the row an elastic run stores directly
        float pa = x0, pb = x1;
        rope_pair_ref(pa, pb, pos, i, 1.0, 1.0);
        float da = x0, db = x1;
        rope_pair_ref(da, db, pos, i, 1.0 / f, 1.0);

        // 1. factor 1: no level means no change to anything
        if (f == 1.0) {
            ++checks;
            if (pa != da || pb != db) {
                ++fails;
                std::printf("FAIL the trained level moved the row (p=%d i=%d)\n", pos, i);
            }
        }

        // 2. the level step on the stored plain row lands on the directly-levelled row
        float ra = pa, rb = pb;
        rerotate_ref(ra, rb, pos, i, 1.0 / f, 1.0);
        const double mag = std::fmax(1.0, std::fmax(std::fabs((double) da), std::fabs((double) db)));
        ++checks;
        if (std::fabs((double) ra - (double) da) > 3e-3 * mag ||
            std::fabs((double) rb - (double) db) > 3e-3 * mag) {
            ++fails;
            std::printf("FAIL level step != level rotation at p=%d i=%d f=%g: (%g,%g) vs (%g,%g)\n", pos, i, f,
                        (double) ra, (double) rb, (double) da, (double) db);
        }

        // 3. and the way back (the model host's rollback below the trained context) on the plain row again
        rerotate_ref(ra, rb, pos, i, ling::elastic::yarn_undo_scale(1.0 / f), 1.0);
        ++checks;
        if (std::fabs((double) ra - (double) pa) > 3e-3 * mag || std::fabs((double) rb - (double) pb) > 3e-3 * mag) {
            ++fails;
            std::printf("FAIL the undone level step != the plain row at p=%d i=%d f=%g\n", pos, i, f);
        }
    }
    std::printf("%s: %d checks, %d failures\n", fails == 0 ? "ALL ling_yarn_test PASSED" : "ling_yarn_test FAILED",
                checks, fails);
    return fails == 0 ? 0 : 1;
}
