// tests/ik2_pascal_bench.cu - the Pascal token-path kernels (src/ik2/ik2_pascal.cu) against the generic ones at
// Inkling-2-Mini's sizes: the same answers (max relative difference) and GB/s.  Not a test of the build: run by hand.
#include "ik2_kernels.cuh"
#include "ik2_pascal.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ik2;

#define CU(x)                                                                                                         \
    do {                                                                                                              \
        cudaError_t e_ = (x);                                                                                         \
        if (e_ != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                         \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (0)

static float hf(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

// the card's read bandwidth: uint4 / uint2 / u32 loads, a grid's worth of loads in flight
template <class V>
__global__ void read_kernel(const V* p, size_t n, unsigned* out) {
    unsigned a = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) blockDim.x * gridDim.x) {
        const V v = __ldg(p + i);
        a ^= reinterpret_cast<const unsigned*>(&v)[0] ^ reinterpret_cast<const unsigned*>(&v)[sizeof(V) / 4 - 1];
    }
    if (a == 0x12345678u) *out = a;
}
// the NVFP4 experts' loads alone (gate_up's addresses: 3 u32 a sub-block, lanes over 288 sub-blocks a row pair)
__global__ void nvfp4_loads_kernel(const uint8_t* const* blob, size_t eb0, int F, unsigned* out) {
    const int s = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 16 + warp * 2;
    unsigned a = 0;
    for (int p = 0; p < 2; ++p) {
        const uint8_t* rows[2] = {blob[s] + (size_t) (r + p) * 1296, blob[s] + eb0 + (size_t) (r + p) * 1296};
        uint32_t v[27];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int u = lane + 32 * i, rg = u / 144, sub = u - rg * 144;
            const uint8_t* b = (rg ? rows[1] : rows[0]) + (sub >> 2) * 36;
            v[3 * i] = __ldg((const uint32_t*) b), v[3 * i + 1] = __ldg((const uint32_t*) (b + 4 + (sub & 3) * 8));
            v[3 * i + 2] = __ldg((const uint32_t*) (b + 8 + (sub & 3) * 8));
        }
#pragma unroll
        for (int i = 0; i < 27; ++i) a ^= v[i];
    }
    if (a == 0x12345678u) *out = a;
}

int main() {
    setenv("SAGUARO_IK2_PASCAL_EXPERTS", "0", 1);   // (k::'s entries: the generic kernels; k::pascal60:: called directly)
    setenv("SAGUARO_IK2_PASCAL_Q8", "0", 1);
    const int C = 2304, F = 1152, E = 128, S = 8, NSET = 64, IT = 200;
    const size_t rbg = C / 64 * 36, rbd = F / 64 * 36, eb0 = F * rbg, eb1 = F * rbg, ebd = (size_t) C * rbd;
    const size_t eb = eb0 + eb1 + ebd;
    std::mt19937 rng(7);
    std::vector<uint8_t> hb(eb * E);
    for (auto& b : hb) b = (uint8_t) rng();
    for (size_t o = 0; o < hb.size(); o += 36)   // (each block's four E4M3 scales in a sane range)
        for (int j = 0; j < 4; ++j) hb[o + j] = (uint8_t) (0x30 + rng() % 16);
    uint8_t* dblob;
    CU(cudaMalloc(&dblob, hb.size()));
    CU(cudaMemcpy(dblob, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> ptrs((size_t) NSET * S);
    for (auto& p : ptrs) p = dblob + (size_t) (rng() % E) * eb;
    const uint8_t** dptrs;
    CU(cudaMalloc(&dptrs, ptrs.size() * sizeof(void*)));
    CU(cudaMemcpy(dptrs, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(C), hsg(S), hsu(S);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : hsg) v = 0.02f;
    for (auto& v : hsu) v = 0.02f;
    std::vector<int> htok(S, 0);
    float *dx, *dsg, *dsu, *dy0, *dy1;
    int* dtok;
    uint16_t *dh0, *dh1;
    CU(cudaMalloc(&dx, C * 4));
    CU(cudaMalloc(&dsg, S * 4));
    CU(cudaMalloc(&dsu, S * 4));
    CU(cudaMalloc(&dtok, S * 4));
    CU(cudaMalloc(&dh0, S * F * 2));
    CU(cudaMalloc(&dh1, S * F * 2));
    CU(cudaMalloc(&dy0, S * C * 4));
    CU(cudaMalloc(&dy1, S * C * 4));
    CU(cudaMemcpy(dx, hx.data(), C * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dsg, hsg.data(), S * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dsu, hsu.data(), S * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dtok, htok.data(), S * 4, cudaMemcpyHostToDevice));

    // Q8 planar matrices: the fused attention input (N 5120, K 2304), the heads' output (2304 x 3072), the head
    struct Q8 { int N, K; int8_t* q; uint16_t* d; float* x; float *y0, *y1; };
    std::vector<Q8> q8s = {{6144, 2304}, {2304, 3072}, {201024, 2304}};
    for (auto& m : q8s) {
        const size_t n = (size_t) m.N * m.K;
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (auto& v : q) v = (int8_t) rng();
        for (auto& v : d) {
            const __half h = __float2half(0.001f + 0.01f * (rng() % 1000) / 1000.0f);
            std::memcpy(&v, &h, 2);
        }
        std::vector<float> x(m.K);
        for (auto& v : x) v = nd(rng);
        CU(cudaMalloc(&m.q, n));
        CU(cudaMalloc(&m.d, n / 16));
        CU(cudaMalloc(&m.x, m.K * 4));
        CU(cudaMalloc(&m.y0, m.N * 4));
        CU(cudaMalloc(&m.y1, m.N * 4));
        CU(cudaMemcpy(m.q, q.data(), n, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(m.d, d.data(), n / 16, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(m.x, x.data(), m.K * 4, cudaMemcpyHostToDevice));
    }

    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    // (two lambdas, not one with a defaulted parameter: nvcc 13.1's frontend segfaults on the generic lambda with a
    //  default argument - bl24's build hit it)
    auto timedN = [&](auto fn, int it) {
        fn(0);
        CU(cudaDeviceSynchronize());
        CU(cudaEventRecord(a));
        for (int i = 0; i < it; ++i) fn(i % NSET);
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms, a, b));
        return ms / it;
    };
    auto timed = [&](auto fn) { return timedN(fn, IT); };
    auto maxrel_h = [&](const uint16_t* p, const uint16_t* q, size_t n) {
        std::vector<uint16_t> u(n), v(n);
        CU(cudaMemcpy(u.data(), p, n * 2, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(v.data(), q, n * 2, cudaMemcpyDeviceToHost));
        double m = 0, sc = 0;
        for (size_t i = 0; i < n; ++i) sc = std::max(sc, (double) std::fabs(hf(u[i])));
        for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double) hf(u[i]) - hf(v[i])) / sc);
        return m;
    };
    auto maxrel_f = [&](const float* p, const float* q, size_t n) {
        std::vector<float> u(n), v(n);
        CU(cudaMemcpy(u.data(), p, n * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(v.data(), q, n * 4, cudaMemcpyDeviceToHost));
        double m = 0, sc = 0;
        for (size_t i = 0; i < n; ++i) sc = std::max(sc, (double) std::fabs(u[i]));
        for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double) u[i] - v[i]) / sc);
        return m;
    };

    const double gu_bytes = (double) S * (eb0 + eb1), dn_bytes = (double) S * ebd;
    {
        unsigned* dout;
        CU(cudaMalloc(&dout, 4));
        const size_t nb = hb.size() & ~(size_t) 15;
        int nsm = 0;
        CU(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
        for (int mul : {4, 8, 16}) {
            const float t4 = timed([&](int) { read_kernel<uint4><<<nsm * mul, 256>>>((const uint4*) dblob, nb / 16, dout); });
            const float t2 = timed([&](int) { read_kernel<uint2><<<nsm * mul, 256>>>((const uint2*) dblob, nb / 8, dout); });
            const float t1 = timed([&](int) { read_kernel<unsigned><<<nsm * mul, 256>>>((const unsigned*) dblob, nb / 4, dout); });
            std::printf("read %zu MB, %d blocks/SM: uint4 %.0f GB/s, uint2 %.0f, u32 %.0f\n", nb >> 20, mul * 8 / 8,
                        nb / t4 / 1e6, nb / t2 / 1e6, nb / t1 / 1e6);
        }
        const float tl = timed([&](int i) {
            nvfp4_loads_kernel<<<dim3(F / 16, S), 256>>>(dptrs + i * S, eb0, F, dout);
        });
        std::printf("nvfp4 gate_up loads alone: %.1f us %.0f GB/s\n", tl * 1e3, gu_bytes / tl / 1e6);
    }
    const float t_gu0 = timed([&](int i) {
        k::experts_gate_up_swiglu(dptrs + i * S, dtok, S, k::kNVFP4, k::kNVFP4, eb0, dx, C, F, dsg, dsu, 4.0f, 25.0f, dh0,
                                  0);
    });
    const float t_dn0 = timed([&](int i) { k::experts_down(dptrs + i * S, S, k::kNVFP4, eb0 + eb1, dh0, C, F, dy0, 0); });
    std::printf("generic  gate_up %.1f us %.0f GB/s | down %.1f us %.0f GB/s\n", t_gu0 * 1e3, gu_bytes / t_gu0 / 1e6,
                t_dn0 * 1e3, dn_bytes / t_dn0 / 1e6);
    std::vector<float> t_q0;
    for (auto& m : q8s) {
        const float t = timed([&](int) { k::mv_q8p(m.q, m.d, m.N, m.K, m.x, m.y0, 0); });
        t_q0.push_back(t);
        std::printf("generic  q8 %dx%d %.1f us %.0f GB/s\n", m.N, m.K, t * 1e3, (double) m.N * m.K * 1.0625 / t / 1e6);
    }
    if (getenv("BENCH_GEMM")) {   // the prompt's GEMMs, Y [T][M] = X [T][K] . W [M][K]^T: the experts' shapes (cuBLAS
                                  // FP16 keeps them - bl23, REPORT-bl24.md) and the dense projections' (bl24: the
                                  // route runs cuBLAS Sgemm on F32 upcasts of the same values from T 512 up); the
                                  // parity line after the timings is the route's numerics at a dense shape
        cublasHandle_t hb;
        cublasCreate(&hb);
        struct GS { int M, K; bool dense; const int* Ts; int nT; };
        const int Tex[] = {64, 128, 256, 512, 2048};
        const int Tde[] = {256, 512, 2048, 4096, 8192};
        const GS gs[] = {{2304, 2304, false, Tex, 5}, {2304, 1152, false, Tex, 5},
                         {8576, 2304, true, Tde, 5}, {8600, 2304, true, Tde, 5}, {2304, 3072, true, Tde, 5}};
        const size_t maxMK = 8600 * 2304, maxXT = 8192 * 3072, maxYT = 8192 * 8600;
        float *W32, *X32, *Y;
        uint16_t *W16, *X16;
        CU(cudaMalloc(&W32, maxMK * 4));
        CU(cudaMalloc(&X32, maxXT * 4));
        CU(cudaMalloc(&Y, maxYT * 4));
        CU(cudaMalloc(&W16, maxMK * 2));
        CU(cudaMalloc(&X16, maxXT * 2));
        CU(cudaMemset(W32, 0, maxMK * 4));
        CU(cudaMemset(X32, 0, maxXT * 4));
        CU(cudaMemset(Y, 0, maxYT * 4));
        CU(cudaMemset(W16, 0, maxMK * 2));
        CU(cudaMemset(X16, 0, maxXT * 2));
        const float one = 1.0f, zero = 0.0f;
        for (const auto& g : gs)
            for (int ti = 0; ti < g.nT; ++ti) {
                const int M = g.M, K = g.K, T = g.Ts[ti];
                // (the dense shapes at a chunk's T are long runs: fewer iterations, the same measure)
                const int it = g.dense ? (T <= 2048 ? 20 : (T <= 4096 ? 10 : 8)) : IT;
                const double fl = 2.0 * M * K * T;
                auto tf = [&](float ms) { return fl / ms / 1e9; };
                const float t16 = timedN([&](int) {
                    cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W16, CUDA_R_16F, K, X16, CUDA_R_16F, K, &zero,
                                 Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }, it);
                const float t32 = timedN([&](int) {
                    cublasSgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W32, K, X32, K, &zero, Y, M);
                }, it);
                // (W^T X^T the other way round: Y^T [M][T] = W . X^T - cuBLAS's "nt")
                const float tsw = timedN([&](int) {
                    cublasSgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, T, M, K, &one, X32, K, W32, K, &zero, Y, T);
                }, it);
                if (g.dense) {
                    std::printf("gemm dense M %d K %d T %4d: fp16 %.2f TFLOPS, sgemm(upcast) %.2f (x%.2f), swapped %.2f\n",
                                M, K, T, tf(t16), tf(t32), t16 / t32, tf(tsw));
                    continue;
                }
                float best = 1e9;
                int ba = -1;
                for (int a = 0; a <= 23; ++a) {
                    if (cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W32, CUDA_R_32F, K, X32, CUDA_R_32F, K,
                                     &zero, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, (cublasGemmAlgo_t) a) != CUBLAS_STATUS_SUCCESS)
                        continue;
                    const float t = timed([&](int) {
                        cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W32, CUDA_R_32F, K, X32, CUDA_R_32F, K,
                                     &zero, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, (cublasGemmAlgo_t) a);
                    });
                    if (t < best) best = t, ba = a;
                }
                std::printf("gemm M %d K %d T %4d: fp16 %.2f TFLOPS, sgemm %.2f, sgemm swapped %.2f, best F32 algo %d %.2f\n", M, K,
                            T, tf(t16), tf(t32), tf(tsw), ba, tf(best));
            }
        {   // (the route's numerics at the fused q|k|v|r|gate shape: the same operand values through gemm16 and
            //  through the upcasts + Sgemm - max relative difference, and whether the sums are bitwise the same)
            const int M = 8576, K = 2304, T = 512;
            std::vector<uint16_t> hw((size_t) M * K), hx((size_t) T * K);
            for (auto& v : hw) { const __half h = __float2half(nd(rng)); std::memcpy(&v, &h, 2); }
            for (auto& v : hx) { const __half h = __float2half(nd(rng)); std::memcpy(&v, &h, 2); }
            CU(cudaMemcpy(W16, hw.data(), (size_t) M * K * 2, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(X16, hx.data(), (size_t) T * K * 2, cudaMemcpyHostToDevice));
            k::to_f32(W16, (size_t) M * K, W32, 0);
            k::to_f32(X16, (size_t) T * K, X32, 0);
            cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W16, CUDA_R_16F, K, X16, CUDA_R_16F, K, &zero,
                         Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cublasSgemm(hb, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W32, K, X32, K, &zero, Y + (size_t) T * M, M);
            CU(cudaDeviceSynchronize());
            std::vector<float> u((size_t) T * M), v((size_t) T * M);
            CU(cudaMemcpy(u.data(), Y, (size_t) T * M * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(v.data(), Y + (size_t) T * M, (size_t) T * M * 4, cudaMemcpyDeviceToHost));
            double m = 0, sc = 0;
            size_t diff = 0;
            for (size_t i = 0; i < u.size(); ++i) {
                sc = std::max(sc, (double) std::fabs(u[i]));
                m = std::max(m, std::fabs((double) u[i] - v[i]) / sc);
                uint32_t ab, bb;
                std::memcpy(&ab, &u[i], 4);
                std::memcpy(&bb, &v[i], 4);
                if (ab != bb) ++diff;
            }
            std::printf("parity qkvrg %dx%d T %d: gemm16 vs sgemm(upcast) maxrel %.3e, bitwise %s (%zu of %zu differ)\n", M, K,
                        T, m, diff == 0 ? "yes" : "no", diff, u.size());
        }
    }
    {
        const int c = 0;
        // (the same first set for the answers)
        k::experts_gate_up_swiglu(dptrs, dtok, S, k::kNVFP4, k::kNVFP4, eb0, dx, C, F, dsg, dsu, 4.0f, 25.0f, dh0, 0);
        k::pascal60::gate_up_swiglu(dptrs, dtok, S, k::kNVFP4, k::kNVFP4, eb0, dx, C, F, dsg, dsu, 4.0f, 25.0f, dh1,
                                  nullptr, 0, nullptr, 0, 0);
        const double e_gu = maxrel_h(dh0, dh1, (size_t) S * F);
        k::experts_down(dptrs, S, k::kNVFP4, eb0 + eb1, dh0, C, F, dy0, 0);
        k::pascal60::down(dptrs, S, k::kNVFP4, eb0 + eb1, dh0, C, F, dy1, nullptr, 0, 0);
        const double e_dn = maxrel_f(dy0, dy1, (size_t) S * C);
        const float t_gu = timed([&](int i) {
            k::pascal60::gate_up_swiglu(dptrs + i * S, dtok, S, k::kNVFP4, k::kNVFP4, eb0, dx, C, F, dsg, dsu, 4.0f, 25.0f,
                                      dh1, nullptr, 0, nullptr, 0, 0);
        });
        const float t_dn = timed([&](int i) {
            k::pascal60::down(dptrs + i * S, S, k::kNVFP4, eb0 + eb1, dh0, C, F, dy1, nullptr, 0, 0);
        });
        std::printf("pascal %d gate_up %.1f us %.0f GB/s (x%.2f, err %.1e) | down %.1f us %.0f GB/s (x%.2f, err %.1e)\n",
                    c, t_gu * 1e3, gu_bytes / t_gu / 1e6, t_gu0 / t_gu, e_gu, t_dn * 1e3, dn_bytes / t_dn / 1e6,
                    t_dn0 / t_dn, e_dn);
        for (size_t j = 0; j < q8s.size(); ++j) {
            auto& m = q8s[j];
            k::mv_q8p(m.q, m.d, m.N, m.K, m.x, m.y0, 0);
            if (!k::pascal60::mv_q8p_conv(m.q, m.d, m.N, m.K, m.x, m.y1, k::MvConv{}, k::MvConv{}, k::MvAlt{}, k::MvAlt{},
                                        0)) {
                std::printf("cfg %03d  q8 %dx%d: not taken\n", c, m.N, m.K);
                continue;
            }
            const double e = maxrel_f(m.y0, m.y1, m.N);
            const float t = timed([&](int) {
                k::pascal60::mv_q8p_conv(m.q, m.d, m.N, m.K, m.x, m.y1, k::MvConv{}, k::MvConv{}, k::MvAlt{}, k::MvAlt{}, 0);
            });
            std::printf("pascal %s q8 %dx%d %.1f us %.0f GB/s (x%.2f, err %.1e)\n", getenv("SAGUARO_IK2_PASCAL_Q8_SPLIT") ? "nosplit" : "split  ", m.N, m.K, t * 1e3,
                        (double) m.N * m.K * 1.0625 / t / 1e6, t_q0[j] / t, e);
        }
    }
    {   // the verify window's kernels (k::pascal60::*_block) against the window's generic ones (experts_*_mem): a
        // group's weights read once for its members instead of once a row.  Run by hand on a P40.
        const int G = 32, T = 8, S = 256, GM = k::kGroupMax;
        std::vector<const uint8_t*> hblob(G);
        std::vector<int> hn(G), htok((size_t) G * GM, 0), hrow((size_t) G * GM, 0);
        int slot_run = 0;
        for (int gi = 0; gi < G; ++gi) {
            hblob[gi] = dblob + (size_t) (rng() % E) * eb;
            hn[gi] = 1 + (int) (rng() % 4);   // (1..4 members a group)
            for (int m = 0; m < hn[gi]; ++m) {
                htok[gi * GM + m] = (int) (rng() % T);
                hrow[gi * GM + m] = slot_run++ % S;   // (distinct slots: the groups' rows stay disjoint)
            }
        }
        std::vector<float> hxw((size_t) T * C), hsgw(S, 0.02f), hsuw(S, 0.02f);
        for (auto& v : hxw) v = nd(rng);
        std::vector<uint16_t> hh((size_t) S * F);
        for (auto& v : hh) {
            const __half h = __float2half(nd(rng));
            std::memcpy(&v, &h, 2);
        }
        const uint8_t** dblob_g;
        int *dng, *dtok_g, *drow_g;
        float *dxw, *dsgw, *dsuw, *dyw0, *dyw1;
        uint16_t *dhw0, *dhw1;
        CU(cudaMalloc(&dblob_g, G * sizeof(void*)));
        CU(cudaMemcpy(dblob_g, hblob.data(), G * sizeof(void*), cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dng, G * 4));
        CU(cudaMemcpy(dng, hn.data(), G * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dtok_g, (size_t) G * GM * 4));
        CU(cudaMemcpy(dtok_g, htok.data(), (size_t) G * GM * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&drow_g, (size_t) G * GM * 4));
        CU(cudaMemcpy(drow_g, hrow.data(), (size_t) G * GM * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dxw, (size_t) T * C * 4));
        CU(cudaMemcpy(dxw, hxw.data(), (size_t) T * C * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dsgw, S * 4));
        CU(cudaMemcpy(dsgw, hsgw.data(), S * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dsuw, S * 4));
        CU(cudaMemcpy(dsuw, hsuw.data(), S * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dhw0, (size_t) S * F * 2));
        CU(cudaMalloc(&dhw1, (size_t) S * F * 2));
        CU(cudaMalloc(&dyw0, (size_t) S * C * 4));
        CU(cudaMalloc(&dyw1, (size_t) S * C * 4));
        CU(cudaMemcpy(dh0, hh.data(), (size_t) S * F * 2, cudaMemcpyHostToDevice));   // (down's input h; dh0 above)
        const double w_gu_bytes = (double) slot_run * (eb0 + eb1), w_dn_bytes = (double) slot_run * ebd;
        const float t_wgu0 = timed([&](int) {
            k::experts_gate_up_swiglu_mem(dblob_g, dng, dtok_g, drow_g, G, k::kNVFP4, k::kNVFP4, eb0, dxw, C, F, dsgw,
                                          dsuw, 4.0f, 25.0f, dhw0, 0);
        });
        const float t_wdn0 = timed([&](int) {
            k::experts_down_mem(dblob_g, dng, drow_g, G, k::kNVFP4, eb0 + eb1, dh0, C, F, dyw0, 0);
        });
        const bool b_gu = k::pascal60::gate_up_swiglu_block(dblob_g, dng, dtok_g, drow_g, G, k::kNVFP4, k::kNVFP4, eb0,
                                                          dxw, C, F, dsgw, dsuw, 4.0f, 25.0f, dhw1, 0);
        const bool b_dn = k::pascal60::down_block(dblob_g, dng, drow_g, G, k::kNVFP4, eb0 + eb1, dh0, C, F, dyw1, 0);
        const float t_wgu = timed([&](int) {
            k::pascal60::gate_up_swiglu_block(dblob_g, dng, dtok_g, drow_g, G, k::kNVFP4, k::kNVFP4, eb0, dxw, C, F, dsgw,
                                            dsuw, 4.0f, 25.0f, dhw1, 0);
        });
        const float t_wdn = timed([&](int) {
            k::pascal60::down_block(dblob_g, dng, drow_g, G, k::kNVFP4, eb0 + eb1, dh0, C, F, dyw1, 0);
        });
        std::printf("window generic  gate_up %.1f us %.0f GB/s | down %.1f us %.0f GB/s\n", t_wgu0 * 1e3,
                    w_gu_bytes / t_wgu0 / 1e6, t_wdn0 * 1e3, w_dn_bytes / t_wdn0 / 1e6);
        std::printf("window pascal   gate_up %.1f us %.0f GB/s (x%.2f, %s) | down %.1f us %.0f GB/s (x%.2f, %s)\n",
                    t_wgu * 1e3, w_gu_bytes / t_wgu / 1e6, t_wgu0 / t_wgu, b_gu ? "taken" : "not taken", t_wdn * 1e3,
                    w_dn_bytes / t_wdn / 1e6, b_dn ? "taken" : "not taken");
        for (void* p : {(void*) dblob_g, (void*) dng, (void*) dtok_g, (void*) drow_g, (void*) dxw, (void*) dsgw,
                        (void*) dsuw, (void*) dhw0, (void*) dhw1, (void*) dyw0, (void*) dyw1})
            CU(cudaFree(p));
    }
    {   // the window's attention (k::pascal60::attn_split_f16_block) against attn_decode_f16_at a token at a time
        const int H = 24, Hkv = 8, D = 128, d_rel = 16, extent = 1024, qpos0 = 3000, T = 8;
        const int window = 1 << 30, cap = 0, P = 128, rows = qpos0 + T, q_ld = H * D, r_ld = H * d_rel;
        std::vector<uint16_t> hkc((size_t) rows * Hkv * D), hvc(hkc.size());
        for (auto& v : hkc) {
            const __half h = __float2half(nd(rng));
            std::memcpy(&v, &h, 2);
        }
        for (auto& v : hvc) {
            const __half h = __float2half(nd(rng));
            std::memcpy(&v, &h, 2);
        }
        std::vector<float> hqw((size_t) T * q_ld), hrw((size_t) T * r_ld), hsink((size_t) T * H),
            hpj((size_t) extent * d_rel);
        for (auto& v : hqw) v = nd(rng);
        for (auto& v : hrw) v = nd(rng);
        for (auto& v : hsink) v = nd(rng);
        for (auto& v : hpj) v = nd(rng);
        std::vector<int> hpos(T);
        for (int t = 0; t < T; ++t) hpos[t] = qpos0 + t;
        uint16_t *dkc, *dvc;
        float *dqw, *drw, *dsink, *dpj, *scr, *scr_blk, *o0, *o1;
        int* dpos;
        CU(cudaMalloc(&dkc, hkc.size() * 2));
        CU(cudaMemcpy(dkc, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dvc, hvc.size() * 2));
        CU(cudaMemcpy(dvc, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dqw, (size_t) T * q_ld * 4));
        CU(cudaMemcpy(dqw, hqw.data(), (size_t) T * q_ld * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&drw, (size_t) T * r_ld * 4));
        CU(cudaMemcpy(drw, hrw.data(), (size_t) T * r_ld * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dsink, (size_t) T * H * 4));
        CU(cudaMemcpy(dsink, hsink.data(), (size_t) T * H * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dpj, (size_t) extent * d_rel * 4));
        CU(cudaMemcpy(dpj, hpj.data(), (size_t) extent * d_rel * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&dpos, T * 4));
        CU(cudaMemcpy(dpos, hpos.data(), T * 4, cudaMemcpyHostToDevice));
        CU(cudaMalloc(&scr, (size_t) H * P * 130 * 4));
        CU(cudaMalloc(&scr_blk, (size_t) T * H * P * 130 * 4));
        CU(cudaMalloc(&o0, (size_t) T * H * D * 4));
        CU(cudaMalloc(&o1, (size_t) T * H * D * 4));
        const float qk = 0.0883883f;
        const float t_a0 = timed([&](int) {
            for (int t = 0; t < T; ++t)
                k::attn_decode_f16_at(dqw + (size_t) t * q_ld, drw + (size_t) t * r_ld, dsink + (size_t) t * H, dkc, dvc,
                                      cap, H, Hkv, dpos + t, P, qk, dpj, d_rel, extent, window, scr,
                                      o0 + (size_t) t * H * D, 0);
        });
        const bool b_a = k::pascal60::attn_split_f16_block(dqw, q_ld, drw, r_ld, dkc, dvc, cap, H, Hkv, dpos, T, P, qk,
                                                         dpj, d_rel, window, extent, scr_blk, dsink, o1, 0);
        const float t_a = timed([&](int) {
            k::pascal60::attn_split_f16_block(dqw, q_ld, drw, r_ld, dkc, dvc, cap, H, Hkv, dpos, T, P, qk, dpj, d_rel,
                                            window, extent, scr_blk, dsink, o1, 0);
        });
        std::printf("window attn     per-token %.1f us | block %.1f us (x%.2f, %s)\n", t_a0 * 1e3, t_a * 1e3, t_a0 / t_a,
                    b_a ? "taken" : "not taken");
        for (void* p : {(void*) dkc, (void*) dvc, (void*) dqw, (void*) drw, (void*) dsink, (void*) dpj, (void*) dpos,
                        (void*) scr, (void*) scr_blk, (void*) o0, (void*) o1})
            CU(cudaFree(p));
    }
    return 0;
}
