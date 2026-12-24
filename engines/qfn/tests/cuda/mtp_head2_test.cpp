// tests/cuda/mtp_head2_test.cpp - SAGUARO_MTP_HEAD2's pick (src/kernels/cuda/mtp_head2.cu, ported from
// PolyStrata's engine/src/poly/qwen4.cu q4_head2_* - their test_head2_pick of ef3f90eab) against a host reference:
// ggml's Q6_K decode times the input, in double.  Random Q6_K rows - the copy's worst case: random codes and
// scales, a super-block's d at 0.0005 - over 5,000 rows (not a whole number of score blocks) and 20 trials:
// half lean (x towards one row, as a model's output is towards its likely token: the planted row, exactly, the
// probability checked to 0.05) and half random (x uniform: any row - the exact best in all but at most 2 of the
// 20, the probability checked to 0.25, rows near the best that the copy scores low counting at the copy's
// score).  Exit 77 without a CUDA device.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/mtp_head2.hpp"

#include "ggml.h"
#include "saguaro_qfn/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_head2_pick(cudaStream_t st) {
    std::mt19937 rng(4242);   // its own: no other test's draws touch it
    const int n_in = 2048, nb = n_in / 256;
    const int64_t n_rows = 5000;   // not a whole number of score blocks
    std::vector<uint8_t> head((size_t) n_rows * nb * 210);
    std::uniform_int_distribution<int> byte(0, 255), scale(-64, 64);
    const uint16_t d_bits = strata::kernels::f16_from_f32(0.0005f);
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * nb + b) * 210;
            for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte(rng);
            for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) scale(rng);
            blk[208] = (uint8_t) (d_bits & 0xFF);   // the super-block's d, fp16 bits, little-endian
            blk[209] = (uint8_t) (d_bits >> 8);
        }
    void *d_head = nullptr, *d_copy = nullptr, *d_scr = nullptr;
    float* d_x = nullptr;
    strata::kernels::MtpHead2Guess* d_out = nullptr;
    ck(strata::mem_route::routed_cudaMalloc(&d_head, head.size()), "m");
    ck(strata::mem_route::routed_cudaMalloc(&d_copy, strata::kernels::mtp_head2_bytes(n_rows)), "m");
    ck(strata::mem_route::routed_cudaMalloc(&d_scr, strata::kernels::mtp_head2_scratch_bytes(n_rows)), "m");
    ck(strata::mem_route::routed_cudaMalloc(&d_x, (size_t) n_in * sizeof(float)), "m");
    ck(strata::mem_route::routed_cudaMalloc(&d_out, sizeof(strata::kernels::MtpHead2Guess)), "m");
    ck(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice), "c");
    strata::kernels::mtp_head2_pack(d_head, n_in, n_rows, d_copy, st);
    // half the trials: x leans towards one row, as a model's output does towards its likely token (a clear best,
    // the probability checked to 0.05); the other half: x at random, uniform rows' worst case for the copy (the
    // best checked, the probability only to 0.25: rows near the best that the copy scores low count at the
    // copy's score)
    int exact = 0;
    const int trials = 20;
    const auto* q6k = ggml_get_type_traits(GGML_TYPE_Q6_K);
    std::vector<float> row((size_t) n_in), x((size_t) n_in), w((size_t) n_in);
    for (int t = 0; t < trials; ++t) {
        const bool lean = t % 2 == 0;
        x = rand_vec((size_t) n_in, rng, 1.0f);
        const int64_t planted = (int64_t) (rng() % (uint32_t) n_rows);
        if (lean) {
            double nn = 0.0;
            q6k->to_float(head.data() + (size_t) planted * nb * 210, w.data(), n_in);
            for (int i = 0; i < n_in; ++i) nn += (double) w[(size_t) i] * w[(size_t) i];
            for (int i = 0; i < n_in; ++i) x[(size_t) i] = 0.3f * x[(size_t) i] + (float) (40.0 * w[(size_t) i] / nn);
        }
        ck(cudaMemcpyAsync(d_x, x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice, st), "c");
        strata::kernels::mtp_head2_pick(d_copy, d_head, d_x, n_rows, d_scr, d_out, st);
        strata::kernels::MtpHead2Guess got{};
        ck(cudaMemcpyAsync(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost, st), "c");
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<double> lg((size_t) n_rows);
        int64_t best = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            q6k->to_float(head.data() + (size_t) r * nb * 210, row.data(), n_in);
            double a = 0.0;
            for (int i = 0; i < n_in; ++i) a += (double) row[(size_t) i] * x[(size_t) i];
            lg[(size_t) r] = a;
            if (a > lg[(size_t) best]) best = r;
        }
        double z = 0.0;
        for (double v : lg) z += std::exp(v - lg[(size_t) best]);
        const double p_ref = 1.0 / z, p_tol = lean ? 0.05 : 0.25;
        // leaning: the planted row, exactly; random: any row (a miss of the exact best counts below, 2 allowed)
        if (got.token < 0 || got.token >= n_rows || std::fabs(got.prob - p_ref) > p_tol ||
            (lean && (got.token != planted || lg[(size_t) best] - lg[(size_t) got.token] > 1e-3))) {
            std::fprintf(stderr, "FAIL mtp_head2_pick trial %d (%s): token %d (%.5f) prob %.4f, best %lld (%.5f) prob %.4f\n",
                         t, lean ? "leaning" : "random", got.token,
                         got.token >= 0 && got.token < n_rows ? lg[(size_t) got.token] : 0.0, got.prob,
                         (long long) best, lg[(size_t) best], p_ref);
            std::exit(1);
        }
        exact += got.token == best;
    }
    if (exact < trials - 2) {
        std::fprintf(stderr, "FAIL mtp_head2_pick: the exact best in %d of %d trials\n", exact, trials);
        std::exit(1);
    }
    strata::mem_route::routed_cudaFree(d_head); strata::mem_route::routed_cudaFree(d_copy); strata::mem_route::routed_cudaFree(d_scr); strata::mem_route::routed_cudaFree(d_x); strata::mem_route::routed_cudaFree(d_out);
    std::printf("mtp_head2_test: PASS head2_pick (%d of %d the exact best; probabilities within 0.05 leaning, 0.25 random)\n",
                exact, trials);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("mtp_head2_test: no CUDA device - skipped\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    test_head2_pick(st);
    ck(cudaStreamDestroy(st), "destroy");
    return 0;
}