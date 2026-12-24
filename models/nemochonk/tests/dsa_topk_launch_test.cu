// models/nemochonk/tests/dsa_topk_launch_test.cu - the DSA pick kernel at its REAL launch shape: topk_device's
// <<<T, kTopkBlock>>> (1024 threads a row) over rows that take the radix path, against the CPU core's select_picks
// (kernels/dsa.hpp).  The CPU device test (tests/device/dsa_device_test.cpp) drives the same kernel one thread at a
// time, where a block's __shared__ and a local one are the same thing; this is the only check that runs the kernel
// with the block's real thread count, so it is the one that sees the radix state (prefix / mask / remaining) the
// whole block reads each pass.  It runs on a card (ctest label nemochonk-device); the manager runs it.
#include <cuda_runtime.h>

#include "nemochonk/kernels/dsa_device.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace nemochonk::dsa;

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

// one row of n scores through the real launcher and the CPU core; n0 = n - 1 makes the row see all n positions
static void row(const float* score, int n, int topk, float* d_score, int* d_out, float* d_margin, cudaStream_t s,
                const char* what) {
    std::vector<int> want((size_t) topk, -1), got((size_t) topk, -1);
    std::vector<float> scratch((size_t) n), mw(1, 0.0f), mg(1, 0.0f);
    select_picks(score, n, topk, want.data(), mw.data(), scratch.data());
    cudaMemcpy(d_score, score, (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0xff, (size_t) topk * sizeof(int));
    topk_device(d_score, n, n - 1, 1, topk, d_out, d_margin, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), d_out, (size_t) topk * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(mg.data(), d_margin, sizeof(float), cudaMemcpyDeviceToHost);
    const cudaError_t e = cudaGetLastError();
    const int m = std::min(n, topk);
    CHECK(e == cudaSuccess, "%s: n=%d: the launch failed: %s", what, n, cudaGetErrorString(e));
    CHECK(std::vector<int>(got.begin(), got.begin() + m) == std::vector<int>(want.begin(), want.begin() + m),
          "%s: n=%d: the device pick is not the CPU core's", what, n);
    CHECK(mg[0] == mw[0], "%s: n=%d: the device margin %.9g is not the CPU core's %.9g", what, n, mg[0], mw[0]);
    CHECK(std::is_sorted(got.begin(), got.begin() + m), "%s: n=%d: the picks are not ascending", what, n);
}

int main() {
    try {
        const Config c = kNano;
        const int topk = c.topk;
        const int max_n = 65536;
        float* d_score = nullptr;
        int* d_out = nullptr;
        float* d_margin = nullptr;
        cudaStream_t s = nullptr;
        CHECK(cudaMalloc((void**) &d_score, (size_t) max_n * sizeof(float)) == cudaSuccess, "cudaMalloc score");
        CHECK(cudaMalloc((void**) &d_out, (size_t) topk * sizeof(int)) == cudaSuccess, "cudaMalloc out");
        CHECK(cudaMalloc((void**) &d_margin, sizeof(float)) == cudaSuccess, "cudaMalloc margin");
        CHECK(cudaStreamCreate(&s) == cudaSuccess, "cudaStreamCreate");

        std::mt19937 rng(77);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (int n : {2047, 2048, 2049, 4096, 65536}) {   // the dense seam and the radix path above it
            std::vector<float> score((size_t) n);
            for (float& v : score) v = u(rng);
            row(score.data(), n, topk, d_score, d_out, d_margin, s, "random");
        }
        {   // heavy ties at the cut: the tie budget and the margin's zero case
            const int n = 4096;
            std::vector<float> score((size_t) n);
            std::uniform_int_distribution<int> q(0, 3);
            for (float& v : score) v = 0.25f * (float) q(rng);
            row(score.data(), n, topk, d_score, d_out, d_margin, s, "ties");
        }
        {   // one value everywhere: every position ties the cut, the margin is 0
            const int n = 4096;
            std::vector<float> score((size_t) n, 1.5f);
            row(score.data(), n, topk, d_score, d_out, d_margin, s, "constant");
        }

        cudaStreamDestroy(s);
        cudaFree(d_score);
        cudaFree(d_out);
        cudaFree(d_margin);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_dsa_topk_launch_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
