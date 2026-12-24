// models/nemochonk/tests/device/dsa_device_test.cpp - the family's device kernels (kernels/dsa.cu) run on the
// CPU, one thread at a time, against the CPU core the fixtures pin (tests/dsa_index_test.cpp).
//
// The kernels are compiled as C++ against tests/device/cuda_runtime.h, which stands in for CUDA's keywords; the
// test sets threadIdx / blockIdx / blockDim to a single thread, so a block's __shared__ array is a local one and
// the kernel's strides cover the whole row.  What that proves is the kernels' logic on real data - the radix
// select's threshold, the picks' order and the margin, the dp4a dot against score_i8's scalar sum, the query
// quantization, the norms, the causal end - and not one word about nvcc, the launch configuration or the warp.
#include <cuda_runtime.h>   // tests/device/cuda_runtime.h: the stub, first on this target's include path
#include "nemochonk/kernels/dsa_device.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace nemochonk::dsa;

dim3 threadIdx, blockIdx, blockDim, gridDim;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

static void one_thread(unsigned block, unsigned threads) {
    blockIdx = dim3{block, 1, 1};
    threadIdx = dim3{0, 1, 1};
    blockDim = dim3{threads, 1, 1};
    gridDim = dim3{(unsigned) 1, 1, 1};
}

static void norms() {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int rows = 64, n = kNano.dim;
    std::vector<float> x((size_t) rows * n), w(n), b(n), y((size_t) rows * n), want((size_t) rows * n);
    for (float& v : x) v = nd(rng);
    for (float& v : w) v = 1.0f + nd(rng) * 0.1f;
    for (float& v : b) v = nd(rng) * 0.1f;
    for (int t = 0; t < rows; ++t) layer_norm(x.data() + (size_t) t * n, w.data(), b.data(), n, kNano.eps,
                                              want.data() + (size_t) t * n);
    for (int t = 0; t < rows; ++t) {   // one thread a row: the kernel's own row index is blockIdx
        one_thread((unsigned) t, 1);
        layer_norm_kernel(x.data(), w.data(), b.data(), n, kNano.eps, rows, y.data());
    }
    double worst = 0.0;
    for (size_t i = 0; i < y.size(); ++i) worst = std::fmax(worst, std::fabs((double) y[i] - want[i]));
    CHECK(worst == 0.0, "the device norm is %.3g off the CPU core's", worst);
}

namespace nemochonk::dsa {
// index_score_i8_kernel's `extern __shared__`: the stub leaves it an ordinary extern, so the test gives it one
unsigned char smem[1 << 16];
}  // namespace nemochonk::dsa

static void scores(const char* what, bool i8) {
    std::mt19937 rng(1218);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const Config c = kNano;
    const int T = 8, n0 = 5, n = n0 + T;
    std::vector<float> iq((size_t) T * c.heads * c.dim), ik((size_t) n * c.dim), iw((size_t) T * c.heads);
    for (float& v : iq) v = nd(rng);
    for (float& v : ik) v = nd(rng);
    for (float& v : iw) v = nd(rng) * 0.2f;
    std::vector<float> want((size_t) T * n), got((size_t) T * n, 0.0f);
    std::vector<std::int8_t> kc((size_t) n * c.dim);
    std::vector<float> ks((size_t) n);
    for (int s = 0; s < n; ++s) quant_key(ik.data() + (size_t) s * c.dim, c.dim, kc.data() + (size_t) s * c.dim,
                                          ks.data() + s);
    // the CPU core's answer, then the kernel's - one block a row, one thread a block
    if (i8)
        index_scores_i8(iq.data(), kc.data(), ks.data(), iw.data(), n0, T, n, c.heads, c.dim, want.data());
    else
        index_scores_f32(iq.data(), ik.data(), iw.data(), n0, T, n, c.heads, c.dim, want.data());
    for (int t = 0; t < T; ++t) {
        one_thread((unsigned) t, 1);
        if (i8)
            index_score_i8_kernel(iq.data(), iw.data(), kc.data(), ks.data(), n0, T, n, c.heads, c.dim,
                                  got.data());
        else
            index_score_f32_kernel(iq.data(), ik.data(), iw.data(), n0, T, n, c.heads, c.dim, got.data());
    }
    double worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]);
        if (e > worst) {
            worst = e;
            at = i;
        }
    }
    CHECK(worst == 0.0, "%s: the device kernel is %.3g off the CPU core's at %zu (got %g want %g)", what, worst, at,
          got[at], want[at]);
    bool causal = true;
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < n; ++s)
            causal = causal && ((s < n0 + t + 1) == std::isfinite(got[(size_t) t * n + s]));
    CHECK(causal, "%s: the causal end is not -inf past position n0 + t", what);
}

static void picks() {
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const Config c = kNano;
    for (int n : {2047, 2048, 2049, 4096, 65536, 262144}) {
        std::vector<float> score((size_t) n);
        for (float& v : score) v = u(rng);
        std::vector<int> want((size_t) c.topk, -1), got((size_t) c.topk, -1);
        std::vector<float> scratch((size_t) n), mw(1, 0.0f), mg(1, 0.0f);
        select_picks(score.data(), n, c.topk, want.data(), mw.data(), scratch.data());
        one_thread(0, 1);
        // the kernel's row t sees n0 + t + 1 positions: n0 = n - 1 makes this one row of n valid scores
        topk_kernel(score.data(), n, n - 1, 1, c.topk, got.data(), mg.data());
        CHECK(std::vector<int>(got.begin(), got.begin() + std::min(n, c.topk)) ==
                  std::vector<int>(want.begin(), want.begin() + std::min(n, c.topk)),
              "n=%d: the device pick is not the CPU core's", n);
        CHECK(mg[0] == mw[0], "n=%d: the device margin %.9g is not the CPU core's %.9g", n, mg[0], mw[0]);
        CHECK(std::is_sorted(got.begin(), got.begin() + std::min(n, c.topk)), "n=%d: the picks are not ascending", n);
    }
    // a row where every position ties: the cut is the only value there is, so the margin is 0, not a gap
    {
        const int n = c.topk + 1;
        std::vector<float> score((size_t) n, 0.0f);
        std::vector<int> want((size_t) c.topk, -1), got((size_t) c.topk, -1);
        std::vector<float> scratch((size_t) n), mw(1, 0.0f), mg(1, 0.0f);
        select_picks(score.data(), n, c.topk, want.data(), mw.data(), scratch.data());
        one_thread(0, 1);
        topk_kernel(score.data(), n, n - 1, 1, c.topk, got.data(), mg.data());
        CHECK(mw[0] == 0.0f, "the CPU core's margin on an all-tied row is %.9g", mw[0]);
        CHECK(std::vector<int>(got.begin(), got.begin() + c.topk) ==
                  std::vector<int>(want.begin(), want.begin() + c.topk),
              "the all-tied row's picks are not the CPU core's");
        CHECK(mg[0] == mw[0], "the all-tied row's margin is %.9g, expected %.9g", mg[0], mw[0]);
    }
    // the ties at the cut, and the dense path
    {
        std::vector<float> score = {5.0f, 1.0f, 5.0f, 5.0f, 2.0f};
        std::vector<int> got(3, -1);
        float mg = 0.0f;
        one_thread(0, 1);
        topk_kernel(score.data(), (long long) score.size(), (int) score.size() - 1, 1, 3, got.data(), &mg);
        CHECK(got[0] == 0 && got[1] == 2 && got[2] == 3, "the ties at the cut: {%d,%d,%d}", got[0], got[1], got[2]);
        CHECK(mg == 3.0f, "the margin is %.9g, expected 3", mg);
        std::vector<int> dense(8, -1);
        const std::vector<float> few = {5.0f, 1.0f, 5.0f, 5.0f};   // 4 positions against topk 8: the dense path
        float dm = 0.0f;
        one_thread(0, 1);
        topk_kernel(few.data(), (long long) few.size(), (int) few.size() - 1, 1, 8, dense.data(), &dm);
        bool ok = dm == HUGE_VALF;
        for (int i = 0; i < 4 && ok; ++i) ok = dense[i] == i;
        CHECK(ok, "the dense path is not every position");
    }
    // more ties at the cut than the k-th position (the review's F1): the (k+1)-th largest IS the cut, so the
    // margin is 0, not the gap to the largest value strictly below it
    {
        const std::vector<float> score = {5.0f, 5.0f, 5.0f, 3.0f};
        std::vector<int> want(2, -1), got(2, -1);
        std::vector<float> scratch(score.size()), mw(1, 0.0f), mg(1, 0.0f);
        select_picks(score.data(), (int) score.size(), 2, want.data(), mw.data(), scratch.data());
        one_thread(0, 1);
        topk_kernel(score.data(), (long long) score.size(), (int) score.size() - 1, 1, 2, got.data(), mg.data());
        CHECK(std::vector<int>(got.begin(), got.end()) == want, "the ties past the cut: {%d,%d}, expected {%d,%d}",
              got[0], got[1], want[0], want[1]);
        CHECK(mg[0] == mw[0], "the margin is %.9g, the CPU core's is %.9g", mg[0], mw[0]);
    }
}

int main() {
    try {
        norms();
        scores("f32", false);
        scores("int8", true);
        picks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_dsa_device_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}