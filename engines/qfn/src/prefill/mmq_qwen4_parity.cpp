// src/prefill/mmq_qwen4_parity.cpp - the prompt path's MMQ products of the Qwen4 gate/up types llama.cpp's MMQ did not
// cover in our build (IQ1_S; IQ1_M through the overlay's loader, cmake/strata_ggml_tq_overlay.cmake) and two it did, at
// the compiled shape: [2 * FF, N] against T prompt rows.
//
//     build/mmq_qwen4_parity            (a GPU)
//
// The activations are exact in q8_1 (x = q * 2^-6, a +-127 in every 32 values, |sum q| <= 2048), so the reference - the
// float64 sum of ggml's to_float(weights) times x - is the product the format's integer dot computes; the bound is 1e-6
// of sum |w x| per output (float32 accumulation).  T 7 (a part tile), 64, 300 (several tiles).
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mmq = strata::prefill::mmq;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = ggml_row_size((ggml_type) t, n), bs = ggml_type_size((ggml_type) t);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == GGML_TYPE_IQ1_M) {
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else {
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

int product(int type, int64_t rows, int64_t cols, int T, std::mt19937& rng) {
    const auto w = random_rows(type, rows, cols, rng);
    std::vector<float> wf((size_t) rows * cols);
    ggml_get_type_traits((ggml_type) type)->to_float(w.data(), wf.data(), rows * cols);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<float> x((size_t) T * cols);
    for (int t = 0; t < T; ++t)
        for (int64_t b = 0; b < cols / 32; ++b) {
            int q[32], sum;
            do {
                for (int j = 0; j < 32; ++j) q[j] = qd(rng);
                q[rng() % 32] = (rng() & 1) ? 127 : -127;
                sum = 0;
                for (int j = 0; j < 32; ++j) sum += q[j];
            } while (std::abs(sum) > 2048);
            for (int j = 0; j < 32; ++j) x[(size_t) t * cols + b * 32 + j] = (float) q[j] * 0.015625f;
        }
    const size_t wbytes = mmq::matrix_bytes(type, rows, cols);
    uint8_t* dw = nullptr; float* dx = nullptr; void* dq = nullptr; float* dd = nullptr; int32_t *dids = nullptr, *dbounds = nullptr;
    ck(strata::mem_route::routed_cudaMalloc(&dw, wbytes + 4096), "w");
    ck(cudaMemset(dw, 0, wbytes + 4096), "w");
    ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "w");
    ck(strata::mem_route::routed_cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(strata::mem_route::routed_cudaMalloc(&dq, mmq::q8_bytes(T, cols)), "xq");
    ck(strata::mem_route::routed_cudaMalloc(&dd, (size_t) T * rows * 4), "dst");
    ck(strata::mem_route::routed_cudaMalloc(&dids, (size_t) (T + mmq::ids_pad()) * 4), "ids");
    ck(strata::mem_route::routed_cudaMalloc(&dbounds, 8), "bounds");
    const int32_t bounds[2] = {0, T};
    ck(cudaMemcpy(dbounds, bounds, 8, cudaMemcpyHostToDevice), "bounds");
    mmq::iota(dids, T + mmq::ids_pad(), nullptr);
    mmq::quantize(dx, nullptr, dq, type, cols, cols, T, nullptr);
    mmq::Context ctx;
    mmq::Product p;
    p.w = dw; p.type = type; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = wbytes; p.n = 1;
    p.xq = dq; p.bounds = dbounds; p.ids = dids; p.total_rows = T; p.max_rows = T; p.dst = dd; p.ld_dst = rows;
    ctx.run(p, nullptr);
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> got((size_t) T * rows);
    ck(cudaMemcpy(got.data(), dd, got.size() * 4, cudaMemcpyDeviceToHost), "dst");
    strata::mem_route::routed_cudaFree(dw); strata::mem_route::routed_cudaFree(dx); strata::mem_route::routed_cudaFree(dq); strata::mem_route::routed_cudaFree(dd); strata::mem_route::routed_cudaFree(dids); strata::mem_route::routed_cudaFree(dbounds);
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0, m = 0;
            const float* a = x.data() + (size_t) t * cols;
            const float* b = wf.data() + (size_t) r * cols;
            for (int64_t k = 0; k < cols; ++k) { s += (double) a[k] * b[k]; m += std::fabs((double) a[k] * b[k]); }
            worst = std::max(worst, std::fabs(got[(size_t) t * rows + r] - s) / (m > 0 ? m : 1));
        }
    const bool bad = !(worst <= 1e-6);
    std::printf("%-8s T %3d  [%lld x %lld]  max err %.2e of sum|w x|%s\n", ggml_type_name((ggml_type) type), T,
                (long long) rows, (long long) cols, worst, bad ? "  FAIL" : "");
    return bad ? 1 : 0;
}
}  // namespace

int main() {
    ::strata::geo::select(true);   // Qwen4-35B-A3B's gate/up shape
    std::mt19937 rng(19);
    const int64_t rows = 2 * ::strata::geo::kFF, cols = ::strata::geo::kN;
    int fail = 0;
    for (const int t : {(int) GGML_TYPE_IQ1_S, (int) GGML_TYPE_IQ1_M, (int) GGML_TYPE_IQ2_XS, (int) GGML_TYPE_IQ3_XXS}) {
        if (!mmq::supported(t)) { std::printf("%s: no MMQ in this build  FAIL\n", ggml_type_name((ggml_type) t)); ++fail; continue; }
        for (const int T : {7, 64, 300}) fail += product(t, rows, cols, T, rng);
    }
    std::printf("mmq_qwen4_parity: %d failures\n", fail);
    return fail ? 1 : 0;
}
