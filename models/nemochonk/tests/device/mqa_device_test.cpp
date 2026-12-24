// models/nemochonk/tests/device/mqa_device_test.cpp - the family's MQA device kernels (kernels/mqa.cu) run on the
// CPU, one thread at a time, against the host entries the CPU test pins (kernels/mqa.cpp).
//
// The kernels are compiled as C++ against tests/device/cuda_runtime.h, which stands in for CUDA's keywords; the
// test sets threadIdx / blockIdx / blockDim to a single thread, so a block's __shared__ array is a local one and
// the kernel's strides cover the whole range.  With one thread the kernels are the host entries' own arithmetic
// in the same order - head_partial's phases and head_merge's combine - so the comparison is bitwise, and what it
// proves is the kernels' logic on real data (the gather's dequant, the split ranges including the empty ones,
// the partials' and the merge's arithmetic) and not one word about nvcc, the launch configuration or the warp.
#include <cuda_runtime.h>   // tests/device/cuda_runtime.h: the stub, first on this target's include path
#include "nemochonk/kernels/mqa_device.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace nemochonk::mqa;
namespace dsa = nemochonk::dsa;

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

static void one_block(unsigned x, unsigned y, unsigned z) {
    blockIdx = dim3{x, y, z};
    threadIdx = dim3{0, 0, 0};
    blockDim = dim3{1, 1, 1};
    gridDim = dim3{1, 1, 1};
}

// the store, the picks and the queries one configuration needs
struct Case {
    Config c;
    int rows = 0, n = 0;
    std::vector<float> q, K, V;
    std::vector<std::int8_t> code;
    std::vector<float> scale;
    std::vector<int> picks, np;
};

static Case make_case(std::mt19937& rng, Config c, int rows, int n, const std::vector<int>& nps) {
    Case k;
    k.c = c;
    k.rows = rows;
    k.n = n;
    k.q.resize((size_t) rows * c.heads * c.dim);
    for (float& v : k.q) v = std::normal_distribution<float>{0.0f, 1.0f}(rng);
    k.K.resize((size_t) n * c.dim);
    k.V.resize((size_t) n * c.dim);
    std::normal_distribution<float> nd{0.0f, 1.0f};
    for (float& v : k.K) v = nd(rng);
    for (float& v : k.V) v = nd(rng);
    k.code.resize((size_t) n * 2 * c.dim);
    k.scale.resize((size_t) n * 2 * dsa::kv_blocks(c.dim));
    for (int t = 0; t < n; ++t)
        quant_kv_token(k.K.data() + (size_t) t * c.dim, k.V.data() + (size_t) t * c.dim, c.dim,
                       k.code.data() + (size_t) t * 2 * c.dim, k.scale.data() + (size_t) t * 2 * dsa::kv_blocks(c.dim));
    k.picks.resize((size_t) rows * c.topk, -1);
    k.np.assign(rows, 0);
    std::vector<int> all((size_t) n);
    std::iota(all.begin(), all.end(), 0);
    for (int r = 0; r < rows; ++r) {
        std::shuffle(all.begin(), all.end(), rng);
        const int np = std::min(nps[r], n);
        std::copy(all.begin(), all.begin() + np, k.picks.data() + (size_t) r * c.topk);
        std::sort(k.picks.data() + (size_t) r * c.topk, k.picks.data() + (size_t) r * c.topk + np);
        k.np[r] = np;
    }
    return k;
}

// the gather kernel against the host's own dequant loop, bit for bit
static void gather(const Case& k) {
    const Layout l = ws_layout(k.rows, k.c.heads, k.c.dim, *std::max_element(k.np.begin(), k.np.end()), 1);
    std::vector<float> gathered(l.gathered / sizeof(float), 0.0f);
    const int np_max = *std::max_element(k.np.begin(), k.np.end());
    for (int r = 0; r < k.rows; ++r) {
        one_block((unsigned) r, 0, 0);
        mqa_gather_kernel(k.code.data(), 2 * k.c.dim, k.scale.data(), 2 * dsa::kv_blocks(k.c.dim), k.picks.data(),
                          k.c.topk, k.np.data(), k.c.dim, np_max, gathered.data());
    }
    double worst = 0.0;
    bool same = true;
    for (int r = 0; r < k.rows; ++r)
        for (int i = 0; i < k.np[r]; ++i) {
            std::vector<float> kb((size_t) k.c.dim), vb((size_t) k.c.dim);
            dequant_kv_token(k.code.data() + (size_t) k.picks[(size_t) r * k.c.topk + i] * 2 * k.c.dim,
                             k.scale.data() + (size_t) k.picks[(size_t) r * k.c.topk + i] * 2 * dsa::kv_blocks(k.c.dim),
                             k.c.dim, kb.data(), vb.data());
            const float* g = gathered.data() + ((size_t) r * np_max + i) * 2 * k.c.dim;
            for (int e = 0; e < k.c.dim; ++e) {
                if (g[e] != kb[(size_t) e] || g[k.c.dim + e] != vb[(size_t) e]) same = false;
                worst = std::fmax(worst, std::fabs((double) g[e] - (double) kb[(size_t) e]));
                worst = std::fmax(worst, std::fabs((double) g[k.c.dim + e] - (double) vb[(size_t) e]));
            }
        }
    CHECK(same && worst == 0.0, "the gather is %.3g off the host's dequant", worst);
}

// the whole decode through the kernels - gather, partials, merge - against the host entry, bit for bit
static void decode(const Case& k, int splits) {
    std::vector<float> out_host((size_t) k.rows * k.c.heads * k.c.dim);
    mqa_decode(k.q.data(), k.code.data(), 2 * k.c.dim, k.scale.data(), 2 * dsa::kv_blocks(k.c.dim), k.picks.data(),
               k.c.topk, k.np.data(), k.rows, k.c, splits, out_host.data());
    const int np_max = *std::max_element(k.np.begin(), k.np.end());
    const Layout l = ws_layout(k.rows, k.c.heads, k.c.dim, np_max, splits);
    std::vector<float> gathered(l.gathered / sizeof(float), 0.0f);
    std::vector<double> partials(l.partials / sizeof(double), 0.0);
    std::vector<double> scratch(l.scratch / sizeof(double), 0.0);
    std::vector<float> out_dev((size_t) k.rows * k.c.heads * k.c.dim, -1.0f);
    for (int r = 0; r < k.rows; ++r) {
        one_block((unsigned) r, 0, 0);
        mqa_gather_kernel(k.code.data(), 2 * k.c.dim, k.scale.data(), 2 * dsa::kv_blocks(k.c.dim), k.picks.data(),
                          k.c.topk, k.np.data(), k.c.dim, np_max, gathered.data());
    }
    for (int r = 0; r < k.rows; ++r)
        for (int h = 0; h < k.c.heads; ++h)
            for (int s = 0; s < splits; ++s) {
                one_block((unsigned) r, (unsigned) h, (unsigned) s);
                mqa_attn_kernel(k.q.data(), gathered.data(), k.np.data(), k.c.heads, k.c.dim, k.c.scale, splits,
                                np_max, partials.data(), scratch.data());
            }
    for (int r = 0; r < k.rows; ++r)
        for (int h = 0; h < k.c.heads; ++h) {
            one_block((unsigned) r, (unsigned) h, 0);
            mqa_merge_kernel(partials.data(), splits, k.c.heads, k.c.dim, out_dev.data());
        }
    CHECK(out_dev == out_host, "rows=%d splits=%d: the kernels are not the host entry's arithmetic", k.rows, splits);
}

int main() {
    std::mt19937 rng(6061);
    try {
        const Case nano = make_case(rng, kMqaNano, 2, 2500, {37, 2048});
        gather(nano);
        decode(nano, 1);
        decode(nano, 3);
        decode(nano, 8);
        std::printf("gather + decode (nano geometry, 2 rows, np 37 / 2048): bitwise the host's\n");

        const Case tiny = make_case(rng, Config{4, 64, 0.125f, 8}, 3, 40, {1, 5, 8});
        gather(tiny);
        decode(tiny, 1);
        decode(tiny, 8);   // splits past np: the empty partials' path
        std::printf("gather + decode (tiny geometry, 3 rows, np 1 / 5 / 8, splits 8): bitwise the host's\n");

        const Case zero = make_case(rng, Config{4, 64, 0.125f, 8}, 3, 40, {0, 5, 8});
        gather(zero);
        decode(zero, 1);
        decode(zero, 8);
        std::printf("gather + decode (tiny geometry, 3 rows, np 0 / 5 / 8): the np=0 row is the host's zeros\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_mqa_device_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
