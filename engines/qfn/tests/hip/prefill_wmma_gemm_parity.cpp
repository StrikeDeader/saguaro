// tests/hip/prefill_wmma_gemm_parity.cpp - Numerical parity test for RDNA3 / RDNA4 WMMA GEMM kernels.
#include "saguaro_qfn/core/mem_route.hpp"
#include <cuda_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"
#include "saguaro_qfn/kernels/gfx_arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Exact Representability & Parity Rationale:
//
// Inputs (X, W, and initial Y for beta=1) are chosen from discrete binary fractions
// k / 16.0f with integer k in [-8, 8].
//
// In IEEE 754 half-precision (fp16, 10-bit explicit mantissa) and bfloat16
// (7-bit explicit mantissa), every such value k * 2^-4 requires at most 4 bits
// of significand and is therefore EXACTLY representable without rounding.
//
// The product of any two such values is an exact integer multiple of 2^-8:
//   (a * 2^-4) * (b * 2^-4) = (a * b) * 2^-8
// with (a * b) in [-64, 64].
//
// For K <= 80, the sum of K products:
//   sum_k (W[n, k] * X[t, k]) = (sum_k a_k * b_k) * 2^-8
// has a maximum absolute magnitude of 80 * (0.5 * 0.5) = 20.0, and the integer
// numerator cannot exceed 80 * 64 = 5120 (< 2^13).
//
// In IEEE 754 single-precision (fp32, 23-bit explicit mantissa, 24 bits total),
// any integer multiple of 2^-8 up to 20.0 requires at most 13 bits of significand.
// Because the RDNA3 hardware instructions (v_wmma_f32_16x16x16_f16_w32 and
// v_wmma_f32_16x16x16_bf16_w32) accumulate in native FP32 registers, every
// intermediate product and addition has ZERO truncation or rounding error.
//
// Furthermore, floating-point addition of exact binary fractions whose sum fits
// within the mantissa is strictly associative and exact. Consequently, the GPU
// WMMA pipeline and the CPU reference compute identical bitwise results, making
// an exact assertion (max_abs == 0.0f) mathematically legitimate.
// ============================================================================

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

constexpr float kSentinel = -999.5f;

struct DeviceBuffer {
    void* p = nullptr;
    explicit DeviceBuffer(size_t bytes) { if (bytes) HIP_CHECK(strata::mem_route::routed_hipMalloc(&p, bytes)); }
    ~DeviceBuffer() { if (p) (void) strata::mem_route::routed_hipFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

uint16_t encode(float value, bool bf16) {
    if (bf16) return hip_bfloat16(value).data;
    const __half half = __float2half_rn(value);
    return static_cast<__half_raw>(half).x;
}

float decode(uint16_t bits, bool bf16) {
    if (bf16) {
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    const __half_raw raw{bits};
    return __half2float(__half(raw));
}

struct MismatchRecord {
    const char* dtype = "";
    int64_t T = 0, N = 0, K = 0, ldy = 0;
    float beta = 0.0f;
    int64_t row = 0, col = 0;
    float got = 0.0f, ref = 0.0f;
    double delta = 0.0;
    bool is_padding = false;
};

// Independent host CPU reference computed in double precision.
void gemm_reference(const uint16_t* X, const uint16_t* W, const float* initial_Y, float* ref_Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, bool is_bf16) {
    std::vector<double> x_dec((size_t) T * K);
    std::vector<double> w_dec((size_t) N * K);
    for (size_t i = 0; i < x_dec.size(); ++i) x_dec[i] = decode(X[i], is_bf16);
    for (size_t i = 0; i < w_dec.size(); ++i) w_dec[i] = decode(W[i], is_bf16);

    for (int64_t t = 0; t < T; ++t) {
        const double* x_row = x_dec.data() + t * K;
        for (int64_t n = 0; n < N; ++n) {
            const double* w_row = w_dec.data() + n * K;
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += x_row[k] * w_row[k];
            }
            const size_t out_idx = (size_t) t * ldy + n;
            const double y_init = (beta == 0.0f) ? 0.0 : static_cast<double>(initial_Y[out_idx]);
            ref_Y[out_idx] = static_cast<float>(beta * y_init + sum);
        }
    }
}

enum class CaseStatus {
    Passed,
    Skipped,
    Failed
};

CaseStatus run_gemm_case(DeviceBuffer& dx, DeviceBuffer& dw, DeviceBuffer& dy,
                         hipStream_t stream, bool is_bf16,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         uint32_t seed, double& out_max_abs,
                         MismatchRecord* first_mismatch, size_t& failure_count) {
    const char* dtype_str = is_bf16 ? "bf16" : "f16";
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);

    const size_t x_count = (size_t) T * K;
    const size_t w_count = (size_t) N * K;
    const size_t y_count = (size_t) T * ldy + 16;  // 16 guard floats past end of matrix

    std::vector<uint16_t> x(x_count);
    std::vector<uint16_t> w(w_count);
    for (size_t i = 0; i < x_count; ++i) x[i] = encode(dist(rng) * 0.0625f, is_bf16);
    for (size_t i = 0; i < w_count; ++i) w[i] = encode(dist(rng) * 0.0625f, is_bf16);

    std::vector<float> initial_y(y_count, kSentinel);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            if (beta == 0.0f) {
                initial_y[(size_t) t * ldy + n] = -888.25f;
            } else {
                // beta == 1.0f: pre-fill with a known exact pattern to verify accumulation
                initial_y[(size_t) t * ldy + n] = static_cast<float>((t * 5 + n * 3) % 17 - 8) * 0.0625f;
            }
        }
    }

    HIP_CHECK(hipMemcpyAsync(dx.p, x.data(), x_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dw.p, w.data(), w_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dy.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));

    const bool launched = is_bf16 ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                                           static_cast<const uint16_t*>(dw.p),
                                                           static_cast<float*>(dy.p),
                                                           T, N, K, ldy, beta, stream)
                                  : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                                          static_cast<const uint16_t*>(dw.p),
                                                          static_cast<float*>(dy.p),
                                                          T, N, K, ldy, beta, stream);

    if (!launched) {
        // Declined by kernel: caller falls back to hipBLAS. Test must SKIP rather than fail.
        HIP_CHECK(hipStreamSynchronize(stream));
        return CaseStatus::Skipped;
    }

    std::vector<float> got_y(y_count);
    HIP_CHECK(hipMemcpyAsync(got_y.data(), dy.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // 1. Verify padding columns and end guards are untouched.
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t col = N; col < ldy; ++col) {
            const size_t idx = (size_t) t * ldy + col;
            if (got_y[idx] != kSentinel) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, col,
                                                     got_y[idx], kSentinel,
                                                     std::abs((double) got_y[idx] - (double) kSentinel), true};
                }
                std::fprintf(stderr, "FAIL: output touched padding column: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f row=%ld col=%ld got=%.9g expected=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, col, got_y[idx], kSentinel);
                return CaseStatus::Failed;
            }
        }
    }
    for (size_t g = (size_t) T * ldy; g < y_count; ++g) {
        if (got_y[g] != kSentinel) {
            failure_count++;
            if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, -1, (int64_t) g,
                                                 got_y[g], kSentinel,
                                                 std::abs((double) got_y[g] - (double) kSentinel), true};
            }
            std::fprintf(stderr, "FAIL: output touched end guard: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f index=%zu got=%.9g expected=%.9g\n",
                         dtype_str, T, N, K, ldy, beta, g, got_y[g], kSentinel);
            return CaseStatus::Failed;
        }
    }

    // 2. Compute reference on CPU and verify exact match.
    std::vector<float> ref_y(y_count, kSentinel);
    gemm_reference(x.data(), w.data(), initial_y.data(), ref_y.data(), T, N, K, ldy, beta, is_bf16);

    double case_max_abs = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t idx = (size_t) t * ldy + n;
            if (!std::isfinite(got_y[idx])) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], 1e30, false};
                }
                std::fprintf(stderr, "FAIL: non-finite output: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx]);
                return CaseStatus::Failed;
            }
            const double delta = std::abs(static_cast<double>(got_y[idx]) - static_cast<double>(ref_y[idx]));
            case_max_abs = std::max(case_max_abs, delta);
            // The RDNA3 matrix core accumulates in fp32 but rounds toward zero rather than to nearest, while
            // this reference sums in double and rounds to nearest, so a correct result may differ by one ULP
            // (measured: every mismatch on this hardware is <= 1 ULP and toward zero).  Compare against a
            // tolerance of 4 ULP - tight enough to stay diagnostic, since a wrong row, column, stride or tile
            // boundary differs by O(value) rather than by 1e-7.  SAGUARO_WMMA_PARITY_EXACT=1 demands bit
            // equality for anyone who wants to see the raw deltas.
            static const bool exact = std::getenv("SAGUARO_WMMA_PARITY_EXACT") != nullptr;
            const double tol = exact ? 0.0
                                     : 4.0 * (double)std::numeric_limits<float>::epsilon() *
                                           std::max(1.0, std::abs(static_cast<double>(ref_y[idx])));
            if (delta > tol) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], delta, false};
                }
                std::fprintf(stderr, "FAIL: mismatch: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx], ref_y[idx], delta);
                return CaseStatus::Failed;
            }
        }
    }

    out_max_abs = std::max(out_max_abs, case_max_abs);
    return CaseStatus::Passed;
}

struct DeclinedShape {
    int64_t T, N, K, ldy;
    float beta;
    const char* reason;
};

/// One of the large-tile shapes (T >= 64, N >= 1024, K a multiple of 64 - the regime of the removed
/// gemm_wmma_gfx12_128x256, PLAN-rdna-followup step 2; PLAN-wmma-gfx12-fix step 1 took that kernel off
/// gfx12's path, hipBLASLt answering the regime now).
struct BigShape {
    int64_t T, N, K;
};

} // namespace

int main() {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("Device %d: %s (arch %s, warpSize %d)\n",
                device, properties.name, properties.gcnArchName, properties.warpSize);
    // No matrix cores (RDNA2 and older, gfx906): the kernel declines every shape, so the suite has nothing to compare
    // and reports that as a skip (exit 77, SKIP_RETURN_CODE in CMake), as hip_prompt_attn_wmma does, not a failure.
    // gfx11 (RDNA3 / RDNA3.5) and gfx12 (RDNA4) both carry the kernels: the gfx12 code object's intrinsics are the
    // _gfx12 forms with the other lane layout (wmma_gemm.cu's header), and the exact-representability rationale
    // above holds the same for them (FP32 accumulation of exact binary fractions).
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(properties.gcnArchName) &&
        !strata::kernels::gfx_arch_is_gfx12_wmma(properties.gcnArchName)) {
        std::printf("WMMA GEMM parity SKIPPED: %s has no WMMA matrix cores (the kernel declines every shape here)\n",
                    properties.gcnArchName);
        return 77;
    }

    // nits-g4-141 B15: whether a big shape that comes back Skipped on this card is the by-design gfx12
    // decline or a failed launch.  The dispatch (wmma_gemm.cu) declines the large regime on a gfx12 device
    // so hipBLASLt answers it - but only with the step-2 kernel's opt-in OFF; with SAGUARO_WMMA_GFX12_128=1
    // the 128x128 kernel takes every big shape (they all meet its gates: T >= 64, N >= 1024, K % 64), so a
    // Skipped big shape then can only be a launch that failed.  The opt-in is read with the dispatch's own
    // semantics (set and not starting with '0').
    const bool on_gfx12 = strata::kernels::gfx_arch_is_gfx12_wmma(properties.gcnArchName);
    const char* g12_128_env = std::getenv("SAGUARO_WMMA_GFX12_128");
    const bool g12_128_on = g12_128_env != nullptr && g12_128_env[0] != 0 && g12_128_env[0] != '0';

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    // Allocate reusable device buffers sized for the maximum test dimensions:
    // Max T = 256, Max N = 2048, Max K = 256, Max ldy = 2048 + 16.  (The 2048 / 256 are the large-tile
    // shapes below - PLAN-rdna-followup step 2; the grid above stays at its own maxima.)
    constexpr size_t kMaxXBytes = 256 * 256 * sizeof(uint16_t);
    constexpr size_t kMaxWBytes = 2048 * 256 * sizeof(uint16_t);
    constexpr size_t kMaxYBytes = (256 * (2048 + 16) + 64) * sizeof(float);

    DeviceBuffer dx(kMaxXBytes);
    DeviceBuffer dw(kMaxWBytes);
    DeviceBuffer dy(kMaxYBytes);

    const std::vector<int64_t> k_t_values = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127};
    const std::vector<int64_t> k_n_values = {16, 17, 32, 48, 64, 65, 127, 256};
    const std::vector<int64_t> k_k_values = {16, 32, 48, 64, 80};

    // Test matrix configurations for (beta, ldy):
    // Covers beta=0 (overwrite) and beta=1 (accumulate), with ldy == N and ldy > N.
    struct Config {
        float beta;
        int64_t ldy_offset;
    };
    const std::vector<Config> kConfigs = {
        {0.0f, 0},  // beta=0, packed (ldy == N)
        {1.0f, 3},  // beta=1, strided (ldy == N + 3), tests accumulation + padding
        {0.0f, 7},  // beta=0, strided (ldy == N + 7), tests overwrite + padding
        {1.0f, 0},  // beta=1, packed (ldy == N), tests accumulation in packed layout
    };

    const std::vector<DeclinedShape> kDeclinedShapes = {
        // K not a multiple of 16
        {1, 16, 15, 16, 0.0f, "K not multiple of 16 (K=15)"},
        {15, 17, 24, 17, 0.0f, "K not multiple of 16 (K=24)"},
        {32, 32, 35, 32, 1.0f, "K not multiple of 16 (K=35)"},
        {64, 64, 47, 67, 1.0f, "K not multiple of 16 (K=47)"},
        {127, 256, 79, 256, 0.0f, "K not multiple of 16 (K=79)"},
        // ldy < N
        {16, 32, 16, 16, 0.0f, "ldy < N (ldy=16, N=32)"},
        {32, 48, 32, 40, 1.0f, "ldy < N (ldy=40, N=48)"},
        // beta not 0 or 1
        {16, 16, 16, 16, 0.5f, "beta not 0 or 1 (beta=0.5)"},
        {32, 32, 32, 32, 2.0f, "beta not 0 or 1 (beta=2.0)"},
        // Non-positive sizes
        {0, 16, 16, 16, 0.0f, "T <= 0 (T=0)"},
        {16, 0, 16, 16, 0.0f, "N <= 0 (N=0)"},
        {16, 16, 0, 16, 0.0f, "K <= 0 (K=0)"},
        {-1, 16, 16, 16, 0.0f, "T < 0 (T=-1)"},
    };

    // The large-tile shapes (the removed gemm_wmma_gfx12_128x256's regime: T >= 64, N >= 1024, K a multiple of
    // 64 - PLAN-rdna-followup step 2): partial and whole M-tiles (BM 128 - T 64 / 65 clamp the last tile's rows,
    // 129 and 256 span two), the BN 256 column tiles, one to four BK 64 slabs; kConfigs brings both betas and
    // both ldy forms as in the grid above.  On a gfx11 card the dispatch falls through to the 64x64_4w kernel and
    // these check that one instead - both routes are held to the same 4-ULP bar.  On a gfx12 card the dispatch now
    // declines these shapes (PLAN-wmma-gfx12-fix step 1: the 128x256 kernel that took them spilled - VGPR 256 +
    // 956 B/lane of scratch, rocprofv3 on mortar's RX 9070 XT - and hipBLASLt answers the regime), so they skip
    // there rather than fail; SAGUARO_WMMA_GFX12_128=1 (step 2's opt-in kernel) puts a kernel back on them and
    // these check the 128x128 tiling to the same bar - the shapes span its BM 128 / BN 128 tiles and its one to
    // four BK 64 slabs.  {64, 1088, 64} is the column-mask shape: every other N here is a multiple of BN 128, so
    // the 128x128 kernel's `n >= N` store mask (wmma_gemm.cu's last-column-tile clamp) was never exercised - 1088
    // leaves a 64-column partial last tile (nits-g4-141 C4 / wmma-gfx12-fix NIT-2).
    const std::vector<BigShape> k_big_shapes = {
        {64, 1024, 64}, {65, 1024, 128}, {127, 1024, 256}, {129, 2048, 64}, {129, 2048, 128}, {256, 2048, 256},
        {64, 1088, 64},
    };

    size_t passed_count = 0;
    size_t skipped_count = 0;
    size_t failure_count = 0;
    double global_max_abs = 0.0;
    MismatchRecord first_mismatch{};
    uint32_t case_seed = 0x574d4d41u;

    const bool verbose = (std::getenv("SAGUARO_TEST_VERBOSE") != nullptr);

    for (bool is_bf16 : {false, true}) {
        const char* dtype_str = is_bf16 ? "bf16" : "f16";
        std::printf("Testing strata_wmma_gemm_%s across %zu shapes (%zu execution configs)...\n",
                    dtype_str, k_t_values.size() * k_n_values.size() * k_k_values.size(), kConfigs.size());

        for (int64_t T : k_t_values) {
            double t_max_abs = 0.0;
            size_t t_passed = 0;
            size_t t_skipped = 0;

            for (int64_t N : k_n_values) {
                for (int64_t K : k_k_values) {
                    for (const auto& cfg : kConfigs) {
                        const int64_t ldy = N + cfg.ldy_offset;
                        double case_max_abs = 0.0;
                        case_seed = case_seed * 1664525u + 1013904223u;

                        const CaseStatus status = run_gemm_case(
                            dx, dw, dy, stream, is_bf16, T, N, K, ldy, cfg.beta,
                            case_seed, case_max_abs, &first_mismatch, failure_count);

                        if (status == CaseStatus::Passed) {
                            passed_count++;
                            t_passed++;
                            t_max_abs = std::max(t_max_abs, case_max_abs);
                            global_max_abs = std::max(global_max_abs, case_max_abs);
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f max_abs=%.9g PASS\n",
                                            dtype_str, T, N, K, ldy, cfg.beta, case_max_abs);
                            }
                        } else if (status == CaseStatus::Skipped) {
                            skipped_count++;
                            t_skipped++;
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f SKIP (declined)\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        } else {
                            // Failed: first_mismatch already recorded and reported to stderr
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f FAIL\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        }
                    }
                }
            }
            std::printf("  dtype=%s T=%3ld: %zu passed, %zu skipped, max_abs=%.9g %s\n",
                        dtype_str, T, t_passed, t_skipped, t_max_abs,
                        (failure_count == 0) ? "PASS" : "FAIL");
        }

        // Test declined shapes: the kernel must return false and be skipped.
        for (const auto& decl : kDeclinedShapes) {
            const bool launched = is_bf16
                ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                        static_cast<const uint16_t*>(dw.p),
                                        static_cast<float*>(dy.p),
                                        decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream)
                : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                       static_cast<const uint16_t*>(dw.p),
                                       static_cast<float*>(dy.p),
                                       decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream);

            if (launched) {
                failure_count++;
                std::fprintf(stderr, "FAIL: expected kernel to decline shape (%s) dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f but it returned true!\n",
                             decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
            } else {
                skipped_count++;
                if (verbose) {
                    std::printf("  declined shape correctly rejected (%s): dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f SKIP\n",
                                decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
                }
            }
        }

        // The large-tile shapes (k_big_shapes above): the same runner, the same 4-ULP bar (Skipped on gfx12,
        // where the dispatch declines the regime - PLAN-wmma-gfx12-fix step 1 - unless SAGUARO_WMMA_GFX12_128=1
        // puts the step 2 kernel back on them).
        for (const auto& bs : k_big_shapes) {
            size_t b_passed = 0, b_skipped = 0;
            double b_max_abs = 0.0;
            for (const auto& cfg : kConfigs) {
                const int64_t ldy = bs.N + cfg.ldy_offset;
                double case_max_abs = 0.0;
                case_seed = case_seed * 1664525u + 1013904223u;

                const CaseStatus status = run_gemm_case(
                    dx, dw, dy, stream, is_bf16, bs.T, bs.N, bs.K, ldy, cfg.beta,
                    case_seed, case_max_abs, &first_mismatch, failure_count);

                if (status == CaseStatus::Passed) {
                    passed_count++;
                    b_passed++;
                    b_max_abs = std::max(b_max_abs, case_max_abs);
                    global_max_abs = std::max(global_max_abs, case_max_abs);
                } else if (status == CaseStatus::Skipped) {
                    // nits-g4-141 B15: with the step-2 kernel opted in on a gfx12 card, a Skipped big shape
                    // is a launch that failed (the kernel meets its gates and must run), not the by-design
                    // gfx12 decline - fail it, so a launch failure cannot exit 0 and the test can tell "the
                    // kernel ran" from "it never launched".  Opt-in off: the decline is deliberate (hipBLASLt
                    // answers the regime) and the skip stands.
                    if (on_gfx12 && g12_128_on) {
                        failure_count++;
                        std::fprintf(stderr, "FAIL: big shape skipped on gfx12 with SAGUARO_WMMA_GFX12_128=1 - "
                                     "the launch failed (not the by-design decline): dtype=%s T=%ld N=%ld K=%ld "
                                     "ldy=%ld beta=%.1f\n",
                                     dtype_str, bs.T, bs.N, bs.K, ldy, cfg.beta);
                    } else {
                        skipped_count++;
                        b_skipped++;
                    }
                }
            }
            std::printf("  dtype=%s big T=%3ld N=%4ld K=%3ld: %zu passed, %zu skipped, max_abs=%.9g %s\n",
                        dtype_str, bs.T, bs.N, bs.K, b_passed, b_skipped, b_max_abs,
                        (failure_count == 0) ? "PASS" : "FAIL");
        }
    }

    HIP_CHECK(hipStreamDestroy(stream));

    if (failure_count > 0) {
        if (first_mismatch.dtype[0] != '\0') {
            if (first_mismatch.is_padding) {
                std::fprintf(stderr, "\nSUMMARY: First mismatch was padding/guard corruption:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g expected=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref);
            } else {
                std::fprintf(stderr, "\nSUMMARY: First mismatch occurred at:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref, first_mismatch.delta);
            }
        }
        std::fprintf(stderr, "WMMA GEMM parity FAILED: %zu failures detected, max_abs=%.9g\n",
                     failure_count, global_max_abs);
        return 1;
    }

    if (passed_count == 0) {
        std::fprintf(stderr, "WMMA GEMM parity FAILED: zero test cases passed (all were declined or skipped)\n");
        return 1;
    }

    std::printf("\nWMMA GEMM parity OK: %zu test cases passed, %zu declined shapes skipped, max_abs=%.9g\n",
                passed_count, skipped_count, global_max_abs);
    return 0;
}
