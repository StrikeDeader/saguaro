// tests/ling_mv_heads_parity_test.cu - iq::mv_heads as saguaro-ling links it (src/ling/ling_ds4_compat.cu on
// src/ds4/ds4_iq.cu's mv()) against the same H jobs built by hand the way the callers' reference form does -
// hy4_model.cu:5545-5558, where `j.y = y + (size_t) h * ldyh` sits two lines under the mv_heads call the tree keeps
// bit-equal to it (:5543) - and handed to mv() 64 at a time (:5560).  Random weights, no model:
//   * mv_heads' y bit for bit the hand-built jobs' y, for head counts across mv()'s own kMaxJobs (8) and past the 64
//     jobs a call it takes at most - one head and 65, one activation and four, three types;
//   * exactly the floats the head offsets say are written, written - the buffer starts as a poison NaN no GEMV can
//     produce, so a stride in the wrong units shows up as heads piled onto the first head's rows and a tail left
//     poisoned (what round 1's review found in this adapter: y advanced in bytes, every head after the first
//     overwriting the heads before it).
// Needs a card, so the build only proves it compiles: run it with `ninja ling_mv_heads_parity_test` and
// `scratch/<cfg>/ling_mv_heads_parity_test` on a box with an NVIDIA device.  The card-free half of the same contract
// is tests/ling_mv_heads_test.cpp.
// ling_mv_heads_parity_test
#include "../src/ling/ds4_iq.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace iq = maya::ds4::gguf::iq;

namespace {

int g_fail = 0, g_cases = 0, g_diff = 0;
std::mt19937 rng(90210);

#define CU(x)                                                                             \
    do {                                                                                  \
        cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                          \
            std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

float frand(float a = 1.0f) { return std::uniform_real_distribution<float>(-a, a)(rng); }

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    CU(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

uint16_t f2h(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// a float no GEMV writes: the buffer's untouched floats keep it, so which ones were written is readable afterwards
const uint32_t kPoisonWord = 0x7fc00001u;
std::vector<float> poison(size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) std::memcpy(&f, &kPoisonWord, 4);
    return v;
}
bool poisoned(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u == kPoisonWord;
}

float d_div(int type) {
    switch (type) {
        case iq::kIQ4_XS: return 20.0f;
        case iq::kQ4_K: return 5.0f;
        default: return 1.0f;
    }
}
// random blocks of a type (ling_mixed_gu_test's q_rand): random bytes, the block scales small normal F16s
std::vector<uint8_t> q_rand(int type, int n, int k) {
    const size_t rb = iq::row_bytes(type, k), bb = (size_t) iq::block_bytes(type);
    std::vector<uint8_t> w(rb * (size_t) n);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (size_t o = 0; o < w.size(); o += bb) {
        const float d = (0.001f + 0.002f * std::fabs(frand())) / d_div(type);
        const uint16_t u = f2h(d);
        if (type == iq::kQ4_K) {
            const uint16_t u2 = f2h(0.5f * d);
            std::memcpy(&w[o], &u, 2), std::memcpy(&w[o + 2], &u2, 2);
        } else {
            std::memcpy(&w[o], &u, 2);
        }
    }
    return w;
}

// one call: H heads of an n x k matrix of `type`, ncol activations, slack floats a caller leaves after each head's rows
void run_case(const std::string& what, int type, int H, int n, int k, int ncol, int slack) {
    ++g_cases;
    if (!iq::mv_supported(type)) {
        std::printf("%-58s skipped (mv does not take %s)\n", what.c_str(), iq::name(type));
        return;
    }
    const size_t rb = iq::row_bytes(type, k);
    const size_t w_head = rb * (size_t) n;             // (bytes: the head's whole matrix)
    const size_t xq_head = (size_t) ncol * (size_t) k;  // (bytes: ncol int8 rows of k)
    const size_t xd_head = (size_t) ncol * (size_t) (k / 32);   // (floats: one scale each 32 values)
    const size_t y_stride = (size_t) n + (size_t) slack;        // (floats a head)
    const size_t ycs = (size_t) H * y_stride;                   // (the activations stride all the heads, as the window
                                                                //  calls pass it: ycs = H * n, so the heads interleave)
    const size_t y_n = ycs * (size_t) ncol;

    std::vector<uint8_t> hw;
    hw.reserve(w_head * (size_t) H);
    for (int h = 0; h < H; ++h) {
        const std::vector<uint8_t> m = q_rand(type, n, k);
        hw.insert(hw.end(), m.begin(), m.end());
    }
    std::vector<int8_t> hxq(xq_head * (size_t) H);
    for (auto& v : hxq) v = (int8_t) ((int) (rng() % 201) - 100);
    std::vector<float> hxd(xd_head * (size_t) H);
    for (auto& v : hxd) v = 0.001f + 0.01f * std::fabs(frand());

    uint8_t* w = dev(hw);
    int8_t* xq = dev(hxq);
    float* xd = dev(hxd);
    const std::vector<float> y0 = poison(y_n);
    float* yg = dev(y0);
    float* yr = dev(y0);

    iq::MvJob b;
    b.w = w;
    b.ld = rb;
    b.type = type;
    b.k = k;
    b.n = n;
    b.ncol = ncol;
    b.xq = xq;
    b.xd = xd;
    b.y = yg;
    b.ycs = ycs;
    b.bias = nullptr;
    b.alpha = 1.0f;

    bool ok = iq::mv_heads(b, H, w_head, xq_head, xd_head, y_stride, 0);
    if (!ok) {
        std::printf("%-58s FAIL  mv_heads refused the call\n", what.c_str());
        ++g_fail, ++g_diff;
    }

    // the same H jobs by hand, the callers' units: w and xq in bytes, xd and y in floats (hy4_model.cu:5545-5558),
    // handed to mv() 64 at a time (:5560)
    std::vector<iq::MvJob> jobs((size_t) H);
    for (int h = 0; h < H; ++h) {
        iq::MvJob& j = jobs[(size_t) h];
        j = b;
        j.w = w + (size_t) h * w_head;
        j.xq = xq + (size_t) h * xq_head;
        j.xd = xd + (size_t) h * xd_head;
        j.y = yr + (size_t) h * y_stride;
    }
    for (int h0 = 0; h0 < H && ok; h0 += 64)
        if (!iq::mv(jobs.data() + h0, std::min(64, H - h0), 0)) ok = false;
    if (!ok) {
        std::printf("%-58s FAIL  mv refused the hand-built jobs\n", what.c_str());
        ++g_fail, ++g_diff;
    }

    const std::vector<float> gy = host(yg, y_n), ry = host(yr, y_n);

    // which floats the head offsets put a write on, counted off the base of the buffer rather than the kernel's
    std::vector<char> want(y_n, 0);
    for (int h = 0; h < H; ++h)
        for (int c = 0; c < ncol; ++c)
            for (int row = 0; row < n; ++row)
                want[(size_t) h * y_stride + (size_t) c * ycs + (size_t) row] = 1;

    size_t diff = 0, at = 0, unwritten = 0, extra = 0;
    for (size_t i = 0; i < y_n; ++i) {
        if (std::memcmp(&gy[i], &ry[i], sizeof(float)) != 0) {
            if (diff == 0) at = i;
            ++diff;
        }
        if (want[i] && poisoned(gy[i])) ++unwritten;
        if (!want[i] && !poisoned(gy[i])) ++extra;
    }
    const bool clean = diff == 0 && unwritten == 0 && extra == 0;
    if (!clean) ++g_fail, ++g_diff;
    std::printf("%-58s %s", what.c_str(), clean ? "ok    bit for bit, exactly the heads' floats written" : "FAIL");
    if (!clean)
        std::printf("  %zu of %zu floats differ (first %zu: activation %zu, head %zu: %.6g vs %.6g), %zu expected "
                    "writes missing, %zu writes outside them",
                    diff, y_n, at, at / ycs, (at % ycs) / y_stride, gy[at], ry[at], unwritten, extra);
    std::printf("\n");

    CU(cudaFree(w));
    CU(cudaFree(xq));
    CU(cudaFree(xd));
    CU(cudaFree(yg));
    CU(cudaFree(yr));
}

}  // namespace

int main() {
    const int types[] = {iq::kQ8_0, iq::kQ4_K, iq::kIQ4_XS};
    const int hs[] = {1, 2, 8, 9, 17, 65};
    const int ncs[] = {1, 4};
    int i = 0;
    for (int t : types)
        for (int h : hs)
            for (int nc : ncs) {
                const int slack = (i++ % 2) ? 3 : 0;
                run_case(std::string(iq::name(t)) + ": H " + std::to_string(h) + ", ncol " + std::to_string(nc) +
                             ", slack " + std::to_string(slack), t, h, 40, 256, nc, slack);
            }
    std::printf("ling_mv_heads_parity_test: %d cases, %d differ - %s\n", g_cases, g_diff,
                g_fail == 0 ? "OK" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
