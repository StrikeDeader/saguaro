// splitk_test - the split-K policy and its CPU reference (include/saguaro_qfn/kernels/splitk.hpp), on a CPU with
// no card: the tiling covers each reduction axis exactly once, the combine is the sequential split order,
// the butterfly walks the tree `__shfl_xor_sync` walks, and the reference's bits are the kernels' bits -
// checked where the arithmetic is exact (integer inputs: every order gives the same, exact sum, so a missed
// or double-counted unit shows up as a wrong bit) and bounded against a float64 sum where it is not.
//
// The router reference (`ref_mmvf`) is the oracle the manager's GPU parity harness memcmps
// `bf16_gemv_fp32_mmvf_splitk` against (REPORT-qe7-router-split.md): the kernel mirrors the reference's
// lane striding, ordered FMAs and reduction trees, and `fmaf`/`__fmaf_rn` are both correctly rounded.
#include "saguaro_qfn/kernels/splitk.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
using namespace strata::kernels::splitk;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

std::vector<uint16_t> bf16_rows(const std::vector<float>& f) {
    std::vector<uint16_t> out(f.size());
    for (size_t i = 0; i < f.size(); ++i) out[i] = bf16_from_f32(f[i]);
    return out;
}

// the exact (float64) sum the BF16 weights and the FP32 activations give, read back as the BF16 values
double exact_sum(const std::vector<float>& x, const std::vector<uint16_t>& w, int64_t n_in, int64_t o) {
    double s = 0.0;
    for (int64_t i = 0; i < n_in; ++i) s += (double) x[i] * (double) f32_from_bf16(w[(size_t) o * n_in + i]);
    return s;
}

// the butterfly's tree spelled the other way: halve the live set, pair each value with the one half a size
// away, recurse - the same adds in the same order as the xor stages, written independently of them
float halving_tree(const float* v, int n) {
    if (n == 1) return v[0];
    float w[16];
    for (int l = 0; l < n / 2; ++l) w[l] = v[l] + v[l + n / 2];
    return halving_tree(w, n / 2);
}
}  // namespace

int main() {
    // ---- the clamp: 2 and 4 split, everything else is the unsplit kernel
    check(splits_for(0) == 1 && splits_for(1) == 1 && splits_for(3) == 1 && splits_for(8) == 1 &&
              splits_for(-2) == 1,
          "splits_for: anything but 2 and 4 is 1 (off)");
    check(splits_for(2) == 2 && splits_for(4) == 4, "splits_for: 2 and 4 are the splits");

    // ---- the tiling: the ranges are in order, disjoint and cover [0, total) exactly; the tail splits of a
    // short axis are empty and contribute their 0
    {
        const int totals[] = {1, 2, 7, 8, 31, 32, 33, 127, 128, 1024, 1280, 2560};
        for (int total : totals)
            for (int splits = 1; splits <= kMaxSplits; ++splits) {
                int covered = 0;
                for (int s = 0; s < splits; ++s) {
                    int b = -1, e = -1;
                    unit_range(total, splits, s, &b, &e);
                    if (!(b >= 0 && e >= b && (s == 0 ? b == 0 : true))) {
                        check(false, "unit_range: a range starts at or after 0 and does not run backwards");
                        return 1;
                    }
                    covered += e - b;
                    if (s + 1 < splits) {
                        int b2 = 0, e2 = 0;
                        unit_range(total, splits, s + 1, &b2, &e2);
                        if (b2 != e) {
                            check(false, "unit_range: the splits' ranges are contiguous (one unit skipped or counted twice)");
                            return 1;
                        }
                    }
                }
                if (covered != total) {
                    check(false, "unit_range: the ranges cover the axis exactly once");
                    return 1;
                }
            }
        check(true, "unit_range: contiguous, ordered, exact cover for 12 totals x 4 split counts");
        int b = 0, e = 0;
        unit_range(1280, 4, 0, &b, &e);
        check(b == 0 && e == 320, "unit_range: the router's 1280 pairs at 4 splits are 320 each");
        unit_range(1024, 4, 3, &b, &e);
        check(b == 768 && e == 1024, "unit_range: Qwen4's 1024 pairs, the last split ends at the axis");
        unit_range(2, 4, 2, &b, &e);
        check(b == 1 && e == 1, "unit_range: a shorter axis than the splits leaves empty ranges (a 0 partial)");
        unit_range(10, 4, 0, &b, &e);
        check(b == 0 && e == 2, "unit_range: the bounds are floor(s * total / splits) - 10 at 4 is 2, 3, 2, 3");
        unit_range(10, 4, 3, &b, &e);
        check(b == 7 && e == 10, "unit_range: the tail split takes the remainder and ends at the axis");
    }

    // ---- the combine: sequential in split order, from 0.0f, at a stride
    {
        const float p[] = {0.1f, 0.2f, 0.4f, -0.7f};
        float seq = 0.0f;
        for (float v : p) seq += v;
        check(combine_strided(p, 1, 4) == seq, "combine_strided: the partials added in split order, sequentially");
        const float laid[16] = {1.5f, 99.0f, 99.0f, 99.0f, -2.5f, 99.0f, 99.0f, 99.0f,
                                0.5f, 99.0f, 99.0f, 99.0f, 99.0f, 99.0f, 99.0f, 99.0f};
        check(combine_strided(laid, 4, 3) == 1.5f + -2.5f + 0.5f, "combine_strided: the stride skips the other outputs' partials");
        check(combine_strided(p, 1, 1) == p[0], "combine_strided: one split is the partial itself");
    }

    // ---- the butterfly: the tree `__shfl_xor_sync` walks.  Offsets 16, 8, 4, 2, 1 pair lane l with l^off,
    // which stage after stage is the same tree as halving the live set and pairing each value with the one
    // half a size away - spelled out recursively here, independently of the stage loop, on values where the
    // order of the adds shows (random in (0, 1): no order gives the same bits).
    {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = (float) (l + 1);
        check(butterfly32(v) == 528.0f, "butterfly32: 1..32 sums to 528 exactly");
        float u[32] = {0};
        u[5] = 1.0f;
        check(butterfly32(u) == 1.0f, "butterfly32: one lane's value reaches lane 0 through the tree");
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        float a[32];
        for (int l = 0; l < 32; ++l) a[l] = uni(rng);
        float copy[32];
        std::memcpy(copy, a, sizeof(copy));
        const float got = butterfly32(copy);   // butterfly32 updates its array in place
        check(got == halving_tree(a, 32), "butterfly32: the stages are the recursive halving tree, bit for bit");
    }

    // ---- the router reference, exact arithmetic: integer BF16 weights and activations, so every summation
    // order gives the same exact sum - a split that misses or double-counts a pair cannot hide
    {
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> pick(-8, 8);
        for (int n_in : {64, 512, 2560}) {
            const int n_out = 5;
            std::vector<float> x(n_in);
            for (float& v : x) v = (float) pick(rng);
            std::vector<float> wf((size_t) n_out * n_in);
            for (float& v : wf) v = (float) pick(rng);
            const std::vector<uint16_t> w = bf16_rows(wf);
            // the integers survive the BF16 rounding exactly (|v| <= 8 < 2^8's mantissa)
            for (int o = 0; o < n_out; ++o)
                for (int64_t i = 0; i < n_in; ++i)
                    if (f32_from_bf16(w[(size_t) o * n_in + i]) != wf[(size_t) o * n_in + i]) {
                        check(false, "the integer weights survive BF16");
                        return 1;
                    }
            for (int block : {32, 64, 256})
                for (int splits : {1, 2, 4}) {
                    std::vector<float> y(n_out, 0.0f);
                    ref_mmvf(x.data(), w.data(), n_in, n_out, block, splits, y.data());
                    for (int o = 0; o < n_out; ++o) {
                        const double want = exact_sum(x, w, n_in, o);
                        if ((double) y[o] != want) {
                            std::fprintf(stderr, "FAIL: ref_mmvf n_in=%d block=%d splits=%d row %d: %f vs %f\n", n_in,
                                         block, splits, o, (double) y[o], want);
                            return 1;
                        }
                    }
                }
            // and the same bits at every split count and block size: exact arithmetic has no order
            std::vector<float> y1(n_out), y4(n_out);
            ref_mmvf(x.data(), w.data(), n_in, n_out, 256, 1, y1.data());
            ref_mmvf(x.data(), w.data(), n_in, n_out, 256, 4, y4.data());
            check(std::memcmp(y1.data(), y4.data(), sizeof(float) * n_out) == 0,
                  "ref_mmvf: exact inputs give the same bits at 1 and 4 splits (the tiling covers each pair once)");
        }
        check(true, "ref_mmvf: the exact sums at n_in 64/512/2560, blocks 32/64/256, splits 1/2/4");
    }

    // ---- the router reference, real values: within a bounded distance of the float64 sum, deterministic,
    // and the split actually reorders (at least one output differs between 1 and 4 splits)
    {
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
        const int n_in = 2560, n_out = 8;
        std::vector<float> x(n_in);
        for (float& v : x) v = uni(rng);
        std::vector<float> wf((size_t) n_out * n_in);
        for (float& v : wf) v = uni(rng);
        const std::vector<uint16_t> w = bf16_rows(wf);
        std::vector<float> y1(n_out), y4(n_out), y4b(n_out);
        ref_mmvf(x.data(), w.data(), n_in, n_out, 256, 1, y1.data());
        ref_mmvf(x.data(), w.data(), n_in, n_out, 256, 4, y4.data());
        ref_mmvf(x.data(), w.data(), n_in, n_out, 256, 4, y4b.data());
        check(std::memcmp(y4.data(), y4b.data(), sizeof(float) * n_out) == 0, "ref_mmvf: the same input gives the same bits twice");
        bool differs = false;
        for (int o = 0; o < n_out; ++o) differs |= y1[o] != y4[o];
        check(differs, "ref_mmvf: the split reorders the sum (1 and 4 splits differ on real values - the near-tie risk)");
        for (int o = 0; o < n_out; ++o) {
            const double want = exact_sum(x, w, n_in, o);
            double abs_terms = 0.0;
            for (int i = 0; i < n_in; ++i) abs_terms += std::fabs((double) x[i] * (double) f32_from_bf16(w[(size_t) o * n_in + i]));
            const double err = std::fabs((double) y4[o] - want);
            // the reference's own rounding: a handful of FMAs and two reduction trees over terms of this
            // size - 32 ulps of the terms' total is generous, and still far under one missing pair's worth
            const double bound = 32 * 1.1920929e-7 * abs_terms + 1e-6;
            if (!(err <= bound)) {
                std::fprintf(stderr, "FAIL: ref_mmvf row %d: err %g beyond %g\n", o, err, bound);
                return 1;
            }
        }
        check(true, "ref_mmvf: within 32 ulps of the float64 sum's terms on random BF16 values");
    }

    // ---- the a/b reference, exact arithmetic: the partials combine to the exact sum at every split
    {
        std::mt19937 rng(13);
        std::uniform_int_distribution<int> pick(-8, 8);
        const int n = 2048, T = 8;
        std::vector<float> x((size_t) T * n);
        for (float& v : x) v = (float) pick(rng);
        std::vector<float> wf((size_t) n);
        for (float& v : wf) v = (float) pick(rng);
        const std::vector<uint16_t> w = bf16_rows(wf);
        for (int splits : {1, 2, 4}) {
            // every split's partials for every token, then the header's one combine definition per token
            std::vector<float> laid((size_t) splits * T, 0.0f);
            for (int s = 0; s < splits; ++s) {
                std::vector<float> p(T, 0.0f);
                ref_gdn_ab_partial(x.data(), w.data(), n, splits, s, T, p.data());
                for (int t = 0; t < T; ++t) laid[(size_t) s * T + t] = p[t];
            }
            for (int t = 0; t < T; ++t) {
                float seq = 0.0f;
                for (int s = 0; s < splits; ++s) seq += laid[(size_t) s * T + t];   // combine_strided's own order
                check(combine_strided(laid.data() + t, T, splits) == seq,
                      "combine_strided: the a/b partials at their stride give the sequential order");
                const double want = [&] {
                    double sum = 0.0;
                    for (int i = 0; i < n; ++i) sum += (double) x[(size_t) t * n + i] * (double) f32_from_bf16(w[i]);
                    return sum;
                }();
                if (seq != (float) want) {
                    std::fprintf(stderr, "FAIL: ref_gdn_ab_partial splits=%d token %d: %f vs %f\n", splits, t,
                                 (double) seq, want);
                    return 1;
                }
            }
        }
        check(true, "ref_gdn_ab_partial: the exact sums at splits 1/2/4, 8 tokens, n 2048");
    }

    // ---- the a/b epilogues against independently spelled formulas (the kernels' __expf/log1pf differ in
    // the last ulps; the library's differ from each other by similar amounts)
    {
        std::mt19937 rng(17);
        std::uniform_real_distribution<float> uni(-30.0f, 30.0f);
        for (int i = 0; i < 1000; ++i) {
            const float a = uni(rng);
            const float b1 = ref_beta(a);
            const float b2 = 0.5f * (1.0f + std::tanh(0.5f * a));   // 1/(1+e^-a) spelled another way
            if (!(std::fabs(b1 - b2) <= 1e-5f * (1.0f + std::fabs(b2)))) {
                std::fprintf(stderr, "FAIL: ref_beta %f vs %f\n", (double) b1, (double) b2);
                return 1;
            }
            const float dt = uni(rng), sa = std::fabs(uni(rng)) + 0.1f;
            const float g1 = ref_gate(a, dt, sa);
            const float v = a + dt;
            // softplus spelled stably: v + log1p(e^-|v|) for v > 0, log1p(e^v) below - same value
            const float sp = v > 0.0f ? v + std::log1p(std::exp(-v)) : std::log1p(std::exp(v));
            const float g2 = sp * sa;
            if (!(std::fabs(g1 - g2) <= 1e-4f * (1.0f + std::fabs(g2)))) {
                std::fprintf(stderr, "FAIL: ref_gate %f vs %f\n", (double) g1, (double) g2);
                return 1;
            }
        }
        check(true, "the a/b epilogues match the independently spelled formulas (1000 draws)");
    }

    std::printf("splitk_test: %d checks passed\n", checks);
    return 0;
}