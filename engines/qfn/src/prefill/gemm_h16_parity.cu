// src/prefill/gemm_h16_parity.cu - Tesla P100: Gemm::f16's HFMA2 route (SAGUARO_HGEMM_SM60: FP16 sums over K chunks,
// added in FP32) against the FP32-accumulate cuBLAS call it replaces and an FP64 reference on a sample, over the dense
// projections' and the routed experts' shapes of both models (GPU, synthetic, no model).  Not bitwise: it prints the
// error and gates it (relative RMS against FP64 at most 4x the FP32 call's plus 4e-3, no non-finite output, also with
// activations large enough that an FP16 chunk sum overflows and the FP32 recompute has to take it).
//
//     build/gemm_h16_parity [--bench]          # on a P100; anywhere else SAGUARO_HGEMM_SM60=force is implied
//
// Exit 0: every shape within the gate.  On a P40 / GTX 10 (FP16 at 1/64 rate) it checks correctness only.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
__global__ void fill_f16(__half* p, int64_t n, unsigned seed, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned) i * 2654435761u + seed;
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((float) (x & 0xffff) / 32768.0f - 1.0f) * scale);
}
bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
float h2f(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
struct Shape { const char* what; int64_t N, K; float xscale; };
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int dev = 0, maj = 0, min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    std::printf("gemm_h16_parity: compute capability %d.%d%s\n", maj, min,
                maj == 6 && min == 0 ? "" : " (not a P100: the route is forced on; speed here means nothing)");
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    strata::prefill::gemm_set_hgemm_sm60(2);
    if (!strata::prefill::gemm_hgemm_sm60_on()) {
        std::printf("SKIP: the HFMA2 route is not built here (a pre-sm_75 CUDA build has it)\n");
        return 0;
    }
    // Flash-Next (hidden 2560) and Qwen4 (hidden 2048) dense projections, an expert's gate/up and down, and one
    // shape with activations large enough to overflow an FP16 chunk sum (the FP32 recompute must take those)
    const Shape shapes[] = {{"fn qkv", 10240, 2560, 2.0f},  {"fn out", 2560, 6144, 2.0f},   {"q4 qkv", 8192, 2048, 2.0f},
                            {"q4 out", 2048, 4096, 2.0f},   {"fn exp gu", 1280, 2560, 2.0f}, {"fn exp d", 2560, 640, 4.0f},
                            {"q4 exp gu", 1024, 2048, 2.0f}, {"q4 exp d", 2048, 512, 4.0f}, {"overflow", 2048, 4096, 60000.0f}};
    const int64_t Ts[] = {37, 512, 2048};
    const int64_t TMAX = 2048;
    int bad = 0;
    for (const Shape& s : shapes) {
        const int64_t N = s.N, K = s.K;
        uint16_t *W = nullptr, *X = nullptr;
        float *Yf = nullptr, *Yh = nullptr;
        if (!ok(strata::mem_route::routed_cudaMalloc((void**) &W, (size_t) N * K * 2), "W") || !ok(strata::mem_route::routed_cudaMalloc((void**) &X, (size_t) TMAX * K * 2), "X") ||
            !ok(strata::mem_route::routed_cudaMalloc((void**) &Yf, (size_t) TMAX * N * 4), "Yf") || !ok(strata::mem_route::routed_cudaMalloc((void**) &Yh, (size_t) TMAX * N * 4), "Yh"))
            return 1;
        fill_f16<<<(unsigned) ((N * K + 255) / 256), 256, 0, st>>>((__half*) W, N * K, 1u + (unsigned) N, 0.05f);
        fill_f16<<<(unsigned) ((TMAX * K + 255) / 256), 256, 0, st>>>((__half*) X, TMAX * K, 7u + (unsigned) K, s.xscale);
        std::vector<uint16_t> hw((size_t) (N * K)), hx((size_t) (TMAX * K));
        cudaMemcpyAsync(hw.data(), W, hw.size() * 2, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(hx.data(), X, hx.size() * 2, cudaMemcpyDeviceToHost, st);
        for (const int64_t T : Ts) {
            strata::prefill::gemm_set_hgemm_sm60(0);
            gemm.f16(X, W, Yf, T, N, K);
            strata::prefill::gemm_set_hgemm_sm60(2);
            gemm.f16(X, W, Yh, T, N, K);
            std::vector<float> yf((size_t) (T * N)), yh(yf.size());
            cudaMemcpyAsync(yf.data(), Yf, yf.size() * 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(yh.data(), Yh, yh.size() * 4, cudaMemcpyDeviceToHost, st);
            if (!ok(cudaStreamSynchronize(st), "sync")) return 1;
            int64_t nonfinite = 0;
            double d2 = 0, r2 = 0;   // vs the FP32 call, every output
            for (size_t i = 0; i < yh.size(); ++i) {
                if (!std::isfinite(yh[i])) { ++nonfinite; continue; }
                d2 += (double) (yh[i] - yf[i]) * (yh[i] - yf[i]);
                r2 += (double) yf[i] * yf[i];
            }
            double ef2 = 0, eh2 = 0, rr2 = 0;   // vs FP64, a sample of 4096 outputs
            for (int smp = 0; smp < 4096; ++smp) {
                const int64_t t = (int64_t) ((smp * 7919ll) % T), n = (int64_t) ((smp * 104729ll) % N);
                double ref = 0;
                for (int64_t k = 0; k < K; ++k) ref += (double) h2f(hw[(size_t) (n * K + k)]) * (double) h2f(hx[(size_t) (t * K + k)]);
                const double f = yf[(size_t) (t * N + n)], h = yh[(size_t) (t * N + n)];
                ef2 += (f - ref) * (f - ref);
                eh2 += (h - ref) * (h - ref);
                rr2 += ref * ref;
            }
            const double rel_f = std::sqrt(ef2 / std::max(rr2, 1e-300)), rel_h = std::sqrt(eh2 / std::max(rr2, 1e-300));
            const bool pass = nonfinite == 0 && rel_h <= 4.0 * rel_f + 4e-3;
            bad += !pass;
            std::printf("%s %-10s %5lld x %-5lld T %5lld: rel RMS vs FP64 FP32-call %.2e HFMA2 %.2e; vs the FP32 call %.2e; "
                        "non-finite %lld\n", pass ? "PASS" : "FAIL", s.what, (long long) N, (long long) K, (long long) T,
                        rel_f, rel_h, std::sqrt(d2 / std::max(r2, 1e-300)), (long long) nonfinite);
        }
        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (const int64_t T : {(int64_t) 512, TMAX}) {
                double ms[2] = {0, 0};
                for (int on = 0; on < 2; ++on) {
                    strata::prefill::gemm_set_hgemm_sm60(on ? 2 : 0);
                    gemm.f16(X, W, Yf, T, N, K);
                    cudaEventRecord(e0, st);
                    for (int i = 0; i < 5; ++i) gemm.f16(X, W, Yf, T, N, K);
                    cudaEventRecord(e1, st);
                    cudaEventSynchronize(e1);
                    float t = 0;
                    cudaEventElapsedTime(&t, e0, e1);
                    ms[on] = t / 5;
                }
                const double tf = 2.0 * (double) T * N * K / 1e9;
                std::printf("BENCH %-10s T %5lld | FP32-accumulate %7.3f ms (%.1f TFLOPS) | HFMA2 %7.3f ms (%.1f TFLOPS) | %.2fx\n",
                            s.what, (long long) T, ms[0], tf / ms[0], ms[1], tf / ms[1], ms[0] / ms[1]);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        strata::mem_route::routed_cudaFree(W); strata::mem_route::routed_cudaFree(X); strata::mem_route::routed_cudaFree(Yf); strata::mem_route::routed_cudaFree(Yh);
    }
    strata::prefill::gemm_set_hgemm_sm60(-1);
    std::printf("gemm_h16_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
