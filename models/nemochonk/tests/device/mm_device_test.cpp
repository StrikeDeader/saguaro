// models/nemochonk/tests/device/mm_device_test.cpp - the matmul family's K-quant device kernels
// (kernels/mm.cu) run on the CPU, one thread at a time, against the CPU backend (kernels/mm_cpu.cpp)
// the plan's bit-exact test (tests/mm_kquant_test.cpp) pins against ggml-cpu's own rows.
//
// The kernels are compiled as C++ against tests/device/cuda_runtime.h, which stands in for CUDA's
// keywords; the test sets threadIdx / blockIdx / blockDim to a single thread, so a block's
// __shared__ array is a local one (the test's smem array) and the kernel's strides cover the whole
// range.  With one thread the kernels are the CPU backend's own arithmetic in the same order - the
// Q8_K staging's serial block order, the GEMV's and the GEMM's eight-lane rows, the Q8_K round
// trip - so the comparison is bitwise, and what it proves is the kernels' logic on real data and not
// one word about nvcc, the launch configuration or the warp.
//
// The CPU backend is compiled into the target rather than taken from the library: under a GPU build
// the archive carries the launchers, not mm_cpu.cpp, and the launchers' mm() syncs the device - a
// card the off-card box has none of.  The dsa / mqa device tests' host references (dsa.cpp, mqa.cpp)
// are in the archive on every build; the mm library's is not, so this target carries its own (the
// moe_fake_test pattern).
#include <cuda_runtime.h>   // tests/device/cuda_runtime.h: the stub, first on this target's include path
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mm_device.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace nemochonk::kernels;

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

static void one_thread(unsigned x, unsigned y, unsigned z) {
    blockIdx = dim3{x, y, z};
    threadIdx = dim3{0, 0, 0};
    blockDim = dim3{1, 1, 1};
    gridDim = dim3{1, 1, 1};
}

namespace nemochonk::kernels {
// mm_kquant_gemv_kernel's / mm_kquant_gemm_kernel's `extern __shared__`: the stub leaves it an
// ordinary extern, so the test gives it one - the in_dim codes + the in_dim / 256 f32 scales the
// launchers size it with (the test's in_dim stays far under the array)
unsigned char smem[1 << 16];
}  // namespace nemochonk::kernels

// rows of `in` values quantised by ggml itself (the same quantizer the CPU test's weights come from)
static std::vector<uint8_t> ggml_rows(ggml_type t, const std::vector<float>& w, size_t rows, size_t in) {
    std::vector<uint8_t> raw(rows * ggml_row_size(t, (int64_t)in));
    const size_t n = ggml_quantize_chunk(t, w.data(), raw.data(), 0, (int64_t)rows, (int64_t)in, nullptr);
    CHECK(n == raw.size(), "ggml_quantize_chunk(%d) bytes %zu != %zu", (int)t, n, raw.size());
    return raw;
}

// one weight type's two shapes against the CPU backend's mm() over the same weights: the decode
// GEMV (rows == 1, the one activation row) and the prefill GEMM (one block a row)
static void gemm_vs_host(ggml_type t, MmWeight w, const char* name) {
    std::mt19937 rng(1000 + (int)t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t in : {512, 768, 3072}) {
        const size_t rows = 3, out = 7;
        std::vector<float> wf(out * in), x(rows * in);   // W is (out, in): one weight row per output
        for (float& v : wf) v = 0.05f * nd(rng);
        for (float& v : x) v = nd(rng) * 2.0f;
        const auto raw = ggml_rows(t, wf, out, in);
        const int64_t rb = (int64_t)mm_row_bytes(w, in);
        std::vector<float> want(rows * out), got(rows * out, 0.0f);
        mm(raw.data(), w, x.data(), want.data(), rows, out, in, nullptr);
        // the GEMV: the decode shape - the one activation row (row 0), one block, one thread
        one_thread(0, 0, 0);
        mm_kquant_gemv_kernel((const char*)raw.data(), (int)w, rb, x.data(), got.data(), (int64_t)out,
                              (int64_t)in);
        CHECK(std::equal(got.begin(), got.begin() + out, want.begin()),
              "%s in %zu: the GEMV kernel is not the CPU backend's (bit for bit)", name, in);
        // the GEMM: one block a row, one thread a block
        std::fill(got.begin(), got.end(), 0.0f);
        for (size_t r = 0; r < rows; ++r) {
            one_thread((unsigned)r, 0, 0);
            mm_kquant_gemm_kernel((const char*)raw.data(), (int)w, rb, x.data(), got.data(), (int64_t)out,
                                  (int64_t)in);
        }
        CHECK(got == want, "%s in %zu: the GEMM kernel is not the CPU backend's (bit for bit)", name, in);
    }
}

// the Q8_K round kernel against the CPU backend's mm_round_act, the zero block included
static void round_vs_host(const char* name) {
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t rows = 2, in = 512;
    std::vector<float> x(rows * in);
    for (float& v : x) v = nd(rng) * 2.0f;
    for (int j = 0; j < 256; ++j) x[in + j] = 0.0f;   // a zero block (the second row)
    std::vector<float> want(rows * in), got(rows * in, -1.0f);
    mm_round_act(x.data(), want.data(), rows, in, MmAct::Q8_K, nullptr);
    one_thread(0, 0, 0);
    mm_round_q8k_kernel(x.data(), got.data(), rows * in / 256);
    CHECK(got == want, "%s: the Q8_K round kernel is not the CPU backend's (bit for bit)", name);
}

int main() {
    try {
        gemm_vs_host(GGML_TYPE_Q4_K, MmWeight::Q4_K, "Q4_K");
        gemm_vs_host(GGML_TYPE_Q5_K, MmWeight::Q5_K, "Q5_K");
        gemm_vs_host(GGML_TYPE_Q6_K, MmWeight::Q6_K, "Q6_K");
        round_vs_host("Q8_K");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_mm_device_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}