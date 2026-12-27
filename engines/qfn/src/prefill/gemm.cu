// src/prefill/gemm.cu - see include/saguaro_qfn/prefill/gemm.hpp.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/kernel_settings.hpp"   // env-reads-1313-settings: prefill_mmq_skip / sm61_dense_mmq / sm61_dense_mmq_skip read the store
#include "saguaro_qfn/prefill/gemm.hpp"
#include "saguaro_qfn/prefill/gemm_autotune.hpp"
#include "saguaro_qfn/kernels/dequant_bf16.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/program/repeatable.hpp"
#include "saguaro_qfn/prefill/mmq_dense_skip.hpp"
#if defined(SAGUARO_PREFILL_MMQ) && (defined(__HIPCC__) || defined(SAGUARO_PRE75_BUILD))
#include "saguaro_qfn/prefill/moe_mmq.hpp"
#endif

#ifdef SAGUARO_USE_HIP
#include "wmma_gemm.h"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <vector>
#include <atomic>

#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <set>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(SAGUARO_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if !defined(__HIPCC__)
// SAGUARO_F16_RANGE (gemm_tc_range_read): what the FP16 path's conversions meet - slot 0 the weights, slot 1 the
// activations: the largest |value|, how many were clamped at 65504, how many land in FP16's subnormal band (< 2^-14,
// fewer than 10 mantissa bits kept), and how many were converted
__device__ int g_tc_range_on = 0;
__device__ unsigned g_tc_range_max[2] = {0, 0};
__device__ unsigned long long g_tc_range_cnt[2][3] = {};
#endif
#if defined(__HIPCC__)
// SAGUARO_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16 -
// an output rocBLAS wrote as FP16 is Inf there, not saturated).  As the activation counter in kernels.cu.
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// SAGUARO_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (g_f16_range_on_g) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif
}  // namespace

bool gemm_tc_range_read(float max_abs[2], unsigned long long clamped[2], unsigned long long subnormal[2],
                        unsigned long long total[2], bool reset) {
#if !defined(__HIPCC__)
    unsigned bits[2] = {0, 0};
    unsigned long long c[2][3] = {};
    if (cudaMemcpyFromSymbol(bits, g_tc_range_max, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(c, g_tc_range_cnt, sizeof c) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) {
        float f;
        std::memcpy(&f, &bits[k], 4);
        max_abs[k] = f; clamped[k] = c[k][0]; subnormal[k] = c[k][1]; total[k] = c[k][2];
    }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2][3] = {};
        cudaMemcpyToSymbol(g_tc_range_max, z, sizeof z); cudaMemcpyToSymbol(g_tc_range_cnt, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) clamped; (void) subnormal; (void) total; (void) reset;
    return false;
#endif
}
void gemm_set_f16_range(bool on) {
#if !defined(__HIPCC__)
    const int tc = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_tc_range_on, &tc, sizeof tc) != cudaSuccess) cudaGetLastError();
#endif
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on_g, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    unsigned bits[2] = {0, 0}; unsigned long long o[2] = {0, 0};
    if (cudaMemcpyFromSymbol(bits, g_f16_range_max_g, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(o, g_f16_range_over_g, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) { union { unsigned u; float f; } c; c.u = bits[k]; max_abs[k] = c.f; over[k] = o[k]; }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2] = {0, 0};
        cudaMemcpyToSymbol(g_f16_range_max_g, z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over_g, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}

// ---- SAGUARO_GEMM_AUTOTUNE: the first-start GEMM autotune (k5 survey idea 4; the table's format and rules are
// gemm_autotune.hpp).  At first start - no table, or one measured on another card / driver / build - this card's
// GEMM variants are measured per shape (autotune_sweep) and the winners written to a table beside the expert
// profile; later starts load it (fingerprint-gated) and the dispatch runs the measured winner.  OFF by default:
// the sweep changes which kernel answers a shape (across machines the answers can differ at near-ties - the
// reason the shipped hipBLASLt table was held back), so it waits on the manager's card A/B; see
// REPORT-qe3-gemm-autotune.md.

struct AutotuneState {
    std::mutex mu;
    std::string path;                   // the table file; "" (the default): no persistent home, the switch stays off
    gemm_autotune::Table table;         // read-only once loaded (the sweep finishes before any request is served)
    gemm_autotune::Fingerprint fp;
    std::atomic<int> mode{0};           // 0 off (or the sweep failed), 1 a table is loaded (winners in force)
    std::vector<std::string> devs;      // the cards this process initialized (one table cannot key two)
};

AutotuneState& autotune_state() {
    static AutotuneState* s = new AutotuneState();   // (never destroyed: workers may read during exit)
    return *s;
}

bool autotune_switch() {
    static const bool on = [] {
        // bl33 --repeatable: the sweep's candidates are not bit-identical (hipBLASLt solutions against the plain
        // call; cuBLAS's BF16 call against the FP16 tensor-core route on 7.0-7.4) and its timing picks the winner -
        // the mode keeps the default routes (the table's home stays set but unused)
        if (strata::program::repeatable()) return false;
        const char* v = std::getenv("SAGUARO_GEMM_AUTOTUNE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

std::string at_token(std::string s) {   // the fingerprint's fields are one whitespace-free token each
    for (char& c : s)
        if ((unsigned char) c <= 0x20) c = '_';
    return s;
}

/// The winner for a call's shape, or nullptr (the switch off, no table loaded, or no row for the shape - the
/// caller runs its default).  The table is read-only once mode is 1, so the load needs no lock.
const gemm_autotune::Row* autotune_winner(const std::string& dtype, int64_t n, int64_t k, int64_t ldy, int64_t t) {
    AutotuneState& st = autotune_state();
    if (st.mode.load(std::memory_order_acquire) != 1) return nullptr;
    return st.table.winner(dtype, n, k, ldy, t);
}

/// This card's fingerprint: the card (name + architecture), the driver, and the build (the engine version plus
/// the GEMM library the winners belong to - a solution id belongs to its hipBLASLt / cuBLAS build exactly as the
/// shipped table's header gate scopes it).  false when the device or driver cannot be read (the switch stays off).
bool autotune_fingerprint(void* cublas_handle, std::string& gpu, std::string& driver, std::string& build) {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    std::string arch(prop.gcnArchName);
    if (const auto colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
    gpu = at_token(std::string(prop.name) + " " + arch);
    int drv = 0;
    if (hipDriverGetVersion(&drv) != hipSuccess) { (void) hipGetLastError(); return false; }
    driver = "drv" + std::to_string(drv);
    int lib = 0;
    if (hipRuntimeGetVersion(&lib) != hipSuccess) { (void) hipGetLastError(); return false; }
    build = std::string(STRATA_VERSION) + "+hiprt" + std::to_string(lib);
    return true;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { cudaGetLastError(); return false; }
    gpu = at_token(std::string(prop.name) + " sm_" + std::to_string(prop.major) + std::to_string(prop.minor));
    int drv = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) { cudaGetLastError(); return false; }
    driver = "drv" + std::to_string(drv);
    int lib = 0;
    if (cublas_handle == nullptr ||
        cublasGetVersion((cublasHandle_t) cublas_handle, &lib) != CUBLAS_STATUS_SUCCESS)
        return false;
    build = std::string(STRATA_VERSION) + "+cublas" + std::to_string(lib);
    return true;
#endif
}

/// The first-start sweep (defined at the foot of this file: it needs the conversion kernels and the hipBLASLt
/// descriptors below): measures this card's GEMM variants per shape, writes the winners, returns how many were
/// added (-1 when the sweep could not run at all).
int autotune_sweep(void* cublas_handle, void* stream);

/// At Gemm::init (once per process): the card's fingerprint, the table loaded when it is this machine's, else
/// the first-start sweep runs and its winners go in.  A second, different card in the process refuses the
/// table (one file cannot key two).
void autotune_init(void* cublas_handle, void* stream) {
    if (!autotune_switch()) return;
    AutotuneState& st = autotune_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.mode.load(std::memory_order_relaxed) != 0) return;
    std::string gpu, driver, build;
    if (!autotune_fingerprint(cublas_handle, gpu, driver, build)) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: this card's fingerprint could not be read (device / "
                             "driver query failed); staying off\n");
        return;
    }
    if (!st.devs.empty() && st.devs.front() != gpu) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: this process has two different cards (%s and %s); one "
                             "table cannot key both - staying off\n",
                     st.devs.front().c_str(), gpu.c_str());
        return;
    }
    if (st.devs.empty()) st.devs.push_back(gpu);
    st.fp = gemm_autotune::Fingerprint{gpu, driver, build};
    if (st.path.empty()) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: no table home (no expert profile to sit beside); "
                             "staying off (give the engine an --expert-profile-save or a profile)\n");
        return;
    }
    std::string err;
    if (st.table.load(st.path, st.fp, err)) {
        st.mode.store(1, std::memory_order_release);
        std::fprintf(stderr, "saguaro prefill: gemm autotune: %zu winners for %s, driver %s, build %s (%s); the "
                             "measured GEMMs run\n",
                     st.table.size(), gpu.c_str(), driver.c_str(), build.c_str(), st.path.c_str());
        return;
    }
    std::fprintf(stderr, "saguaro prefill: gemm autotune: %s; first start on this card - measuring this card's "
                         "GEMM variants now (the table is written once; later starts reuse it)\n",
                 err.c_str());
    const int measured = autotune_sweep(cublas_handle, stream);
    if (measured < 0) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: the sweep could not run; the default GEMMs run\n");
        st.mode.store(0, std::memory_order_relaxed);
        return;
    }
    st.mode.store(1, std::memory_order_release);
    std::fprintf(stderr, "saguaro prefill: gemm autotune: %d winners measured on this card, saved to %s\n",
                 measured, st.path.c_str());
}

#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::prefill::hipblaslt::TuningTable table;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    ~HipLtState() {
        if (std::getenv("SAGUARO_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

// The engine package's own tuning folder (<engine folder>/tuning), for a start that did not come through the launcher (a hand-made
// config, a CLI run): without a table the prompt GEMMs fall back to plain hipBLAS and a Strix Halo reads prompts at half speed
// (340 against 690 tok/s, IQ3_S 4K).  The launcher sets SAGUARO_HIPBLASLT_TUNING itself; this is the same table found by the engine.
std::string own_tuning_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#endif
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    std::string path_own;
    const char* path = std::getenv("SAGUARO_HIPBLASLT_TUNING");
    bool from_package = false;
    if (!path || !*path) {
        const char* sw = std::getenv("SAGUARO_HIPBLASLT_TABLE");     // the launcher's switch: off / 0 / false = never the packaged table
        if (sw != nullptr && (std::strcmp(sw, "off") == 0 || std::strcmp(sw, "0") == 0 || std::strcmp(sw, "false") == 0)) return nullptr;
        from_package = true;                                          // the file is found below, once the card and the version are known
    }

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    state->workspace_bytes = workspace_bytes;
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    // SAGUARO_GEMM_AUTOTUNE: with the switch on, the state runs even with no packaged table (or one that does
    // not load): the sweep's measured winners are solution ids this state resolves, per shape.  Without the
    // switch, every case below stays the plain hipBLAS answer it was.
    const bool lt_autotune = autotune_switch();
    if (from_package) {
        const std::string dir = own_tuning_dir();
        if (!dir.empty()) {
            path_own = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
            std::FILE* f = std::fopen(path_own.c_str(), "rb");
            if (f == nullptr) {   // (the model host's build folder: qfn/tuning below it)
                path_own = dir.substr(0, dir.size() - 7) + "qfn/tuning/" + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
                f = std::fopen(path_own.c_str(), "rb");
            }
            if (f != nullptr) {
                std::fclose(f);
                path = path_own.c_str();
            }
        }
        // no table for this card and hipBLASLt version beside the engine: plain hipBLAS as before
        if ((path == nullptr || !*path) && !lt_autotune) return nullptr;
    }
    std::string error;
    if (path != nullptr && !state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; %s\n", error.c_str(),
                     lt_autotune ? "SAGUARO_GEMM_AUTOTUNE's measured winners drive hipBLASLt instead"
                                 : "using hipBLASEx");
        if (!lt_autotune) return nullptr;
    }
    if (path != nullptr)
        std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                     state->table.rows().size(), arch.c_str(), version);
    else if (lt_autotune)
        std::fprintf(stderr, "prefill gemm: no hipBLASLt table beside the engine; SAGUARO_GEMM_AUTOTUNE's "
                             "measured winners drive hipBLASLt (%s, version %d)\n",
                     arch.c_str(), version);
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("SAGUARO_HIPBLASLT_VERBOSE") != nullptr;
    // SAGUARO_GEMM_AUTOTUNE: this machine's measured winner first (the nearest token bucket answers):
    // "default" refuses hipBLASLt for the shape, "lt<id>" is the solution to run.  Without a table (or with the
    // switch off) the packaged table's row answers as before.  Either way the per-solution gate below stands.
    int64_t solution_id = -1;
    if (const auto* r = autotune_winner(type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", n, k,
                                        ldy, t)) {
        if (r->variant != "default" && !gemm_autotune::parse_lt_variant(r->variant, solution_id)) {
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; autotune winner '%s' is not a solution for "
                                     "dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             r->variant.c_str(), type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             t, n, k, ldy);
            }
            return state.cache.emplace(key, resolved).first->second;
        }
        if (solution_id < 0) {   // the measured winner is the plain hipBLAS call
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; autotune measured hipBLAS faster for dtype=%s "
                                     "T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
            }
            return state.cache.emplace(key, resolved).first->second;
        }
    } else if (const auto* row = state.table.closest(type, n, k, ldy, t)) {
        solution_id = row->solution_id;
    } else {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{(int) solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
    if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != solution_id) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         (int) solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    auto algo = candidates.front().algo;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         (int) solution_id, t, n, k, ldy, beta);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     (int) solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("SAGUARO_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d\n", (int) status);
    if (beta != 0.0f) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}
#endif

#if defined(__HIPCC__) && defined(SAGUARO_ROCBLAS_AVAILABLE)
// The rocBLAS solution table of f16_inplace (SAGUARO_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    std::map<std::tuple<int, int, int, int>, Pick> cache;   // (T, N, K, ldy) -> the solution to run, or the default
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~RocBlasState() {
        if (std::getenv("SAGUARO_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream) {
    const char* path = std::getenv("SAGUARO_ROCBLAS_TUNING");
    if (!path || !*path) return nullptr;
    auto state = std::make_unique<RocBlasState>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, (hipStream_t) stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (strata::mem_route::routed_hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) strata::mem_route::routed_hipFree(tiny);
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

// Gemm::f16_inplace's product through the table's solution for its shape.  False when the shape has no row, or the
// launch was refused (then the default kernel runs, and for that shape from now on).
bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldy);
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        RocBlasState::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
        }
        if (std::getenv("SAGUARO_ROCBLAS_VERBOSE")) {
            if (pick.tuned)
                std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                             pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
            else
                std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                             (long long) T, (long long) N, (long long) K, (long long) ldy);
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", it->second.solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        it->second.tuned = false;
    } else if (std::getenv("SAGUARO_ROCBLAS_VERBOSE")) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", it->second.solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

}  // namespace

void gemm_autotune_set_table_path(const std::string& path) {
    AutotuneState& st = autotune_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.path = path;
}

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // Opt-in (#835): only SAGUARO_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of
    // each 16-bit GEMM's output), so no card gets it unasked.  On gfx103x it is ~2x faster, so we say so once.
    const char* e = std::getenv("SAGUARO_HIP_PROMPT_F16");
    const bool on = e != nullptr && e[0] == '1';
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; }
    if (on) std::fprintf(stderr, "saguaro prefill: HIP device %d%s%s - SAGUARO_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (e == nullptr && std::strncmp(p.gcnArchName, "gfx103", 6) == 0)
        std::fprintf(stderr, "saguaro prefill: HIP device %d %s - tip: SAGUARO_HIP_PROMPT_F16=1 reads long prompts about 2x faster here "
                             "(FP16 prompt GEMMs, rocBLAS is tuned only for FP16 on gfx103x; the numbers differ slightly, see docs/AMD_HIP.md)%s",
                     dev, p.gcnArchName, "\n");
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

namespace {
// stall-132: a buffer that grows on the prompt path is never cudaFree'd there.  cudaFree synchronizes the whole device
// while it holds the driver's lock: beside a verify window whose doorbell kernel spins on the same card for a host
// word, the free waits for the spinner, every other thread's CUDA call (the pump's cudaGraphLaunch) waits for the
// lock, and the word is never raised (gdb 12-05 16:29: cuMemFree in Gemm::bf16 vs cuGraphLaunch in rdlock, CUDA3 at
// 100 %).  The old buffer is retired instead (the GEMMs queued on it may still read it) and freed at a quiet point
// (Gemm::release_retired, the destructor).  The cudaMalloc alone does not wait with every module loaded (the engine's
// CUDA_MODULE_LOADING=EAGER; gemm_grow_beside_spin_test on a T4), but nothing should grow there at all:
// Gemm::reserve_bf16 takes the buffers at the stage's init.
bool grow(uint16_t*& p, int64_t& have, int64_t want, std::vector<void*>& retired) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    uint16_t* q = nullptr;
    if (strata::mem_route::routed_cudaMalloc((void**) &q, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); return false; }
    if (p) retired.push_back(p);
    p = q;
    have = want;
    return true;
}
}  // namespace

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from SAGUARO_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (!grow_tc(unpadded_x_, unpadded_x_elems_, need)) return nullptr;   // (stall-132: no free here)
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

Gemm::~Gemm() {
#if defined(SAGUARO_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) strata::mem_route::routed_cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(SAGUARO_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) strata::mem_route::routed_cudaFree(tc_w_);
    if (tc_x_) strata::mem_route::routed_cudaFree(tc_x_);
    if (unpadded_x_) strata::mem_route::routed_cudaFree(unpadded_x_);
    release_retired();
    if (h16_part_) strata::mem_route::routed_cudaFree(h16_part_);
    if (!external_) {
        if (scratch_) strata::mem_route::routed_cudaFree(scratch_);
        if (workspace_) strata::mem_route::routed_cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
#if defined(__HIPCC__) && defined(SAGUARO_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    autotune_init(handle_, stream_);
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = strata::mem_route::routed_cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
#if defined(__HIPCC__) && defined(SAGUARO_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = strata::mem_route::routed_cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    autotune_init(handle_, stream_);
    return true;
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (SAGUARO_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only a pre-sm_75 build (SAGUARO_PRE75_BUILD) runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  SAGUARO_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n, int slot) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (g_tc_range_on) {
            const float a = fabsf(f);
            if (__float_as_uint(a) > g_tc_range_max[slot]) atomicMax(&g_tc_range_max[slot], __float_as_uint(a));
            if (a > 65504.0f && !isinf(a)) atomicAdd(&g_tc_range_cnt[slot][0], 1ull);
            if (a > 0.0f && a < 6.103515625e-05f) atomicAdd(&g_tc_range_cnt[slot][1], 1ull);
            if (threadIdx.x == 0) atomicAdd(&g_tc_range_cnt[slot][2], (unsigned long long) min((int64_t) blockDim.x, n - i));
        }
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st, int slot = 0) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n, slot);
}
#if defined(SAGUARO_PRE75_BUILD)   // Pascal: a pre-sm_75 build only
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = 10 * major + minor;
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("SAGUARO_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(SAGUARO_PRE75_BUILD)
// ---- Pascal, opt-in (SAGUARO_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = SAGUARO_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("SAGUARO_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections and the 2560-row output projections (6144 and 4096
// columns), each from a T where the FP32 route (its conversions included) is the faster one or within ~7% of the FP16
// call (the gate projection below ~1300 tokens, the 4096-column output projection near 4096) and well above the T
// where the two stop agreeing bitwise.  Every other shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (strata::geo::kQwen4) {
        // Qwen4's like shapes (qkv / query 8192 x 2048, gate 4096 x 2048, out 2048 x 4096), measured on 2 x P40
        // (issue #16): the two routes agree bitwise above T 128 / 256 / 512, and these are the T where the FP32
        // route stops losing - below them the FP16 call wins (gate -16 % at 512, out -12 % at 768), at 8192 all
        // three win (+6 % to +13 %).  The sign flips between neighbouring sizes (cuBLAS picking another kernel),
        // so one minimum T cannot follow it; SAGUARO_GEMM_AUTOTUNE's prompt buckets are the per-size place.
        if (K == 2048 && N == 8192) return 640;
        if (K == 2048 && N == 4096) return 768;
        if (N == 2048 && K == 4096) return 8192;
        return 0;
    }
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    return 0;
}

// ---- Tesla P100 (sm_60): the FP16 GEMMs on HFMA2 (SAGUARO_HGEMM_SM60, on by default on compute capability 6.0) -----
// GP100 runs FP16 at twice its FP32 rate (packed half2 FMA) and has no tensor cores; cuBLAS's FP16-operand call with
// FP32 sums (CUBLAS_COMPUTE_32F) runs at the FP32 rate there.  Here the product is cuBLAS's FP16-compute GEMM
// (CUBLAS_COMPUTE_16F: FP16 sums), cut along K into chunks of `kc` values as one strided-batched call - chunk c is
// W[:, c kc .. (c+1) kc) . X[:, same]^T into its own FP16 slab - and a second kernel adds the chunks' sums in FP32, in
// chunk order (and the caller's beta).  So no FP16 sum runs over more than kc products; a chunk whose FP16 sum is not
// finite (it passed 65504) is recomputed from W and X in FP32 by that kernel.  Not bitwise the FP32-accumulate call:
// the KL is measured against it (docs/P100-TESTING.md).  The idea is the P100 community's FP16 prompt GEMM;
// this is our own code on cuBLAS.  The slabs are this Gemm's own buffer, at most kHgemmPartElems halves; T is cut
// into row slices that fit.
constexpr int64_t kHgemmPartElems = 32ll << 20;   // 64 MiB of FP16 partial sums
int g_hgemm_sm60 = -1;   // gemm_set_hgemm_sm60 (tests): -1 = SAGUARO_HGEMM_SM60, 0 off, 1 on (cc 6.0), 2 any card
int hgemm_sm60_mode() {
    static const int env = [] {   // -1 unset (= on for 6.0), 0, 1, 2 (force)
        const char* v = std::getenv("SAGUARO_HGEMM_SM60");
        if (v == nullptr || v[0] == '\0') return -1;
        if (std::strcmp(v, "force") == 0) return 2;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return g_hgemm_sm60 >= 0 ? g_hgemm_sm60 : env < 0 ? 1 : env;
}
bool hgemm_sm60_for(int cc) {
    const int m = hgemm_sm60_mode();
    return m == 2 ? cc > 0 : m == 1 && cc == 60;
}
int64_t hgemm_sm60_kc(int64_t K) {
    static const int64_t want = [] {
        const char* v = std::getenv("SAGUARO_HGEMM_SM60_KC");
        const int64_t k = v ? (int64_t) std::atoll(v) : 512;
        return k >= 32 ? k : (int64_t) 512;
    }();
    for (int64_t kc = want; kc >= 32; kc /= 2)
        if (K % kc == 0) return kc;
    return 0;
}
// Y[t, n] = beta Y[t, n] + sum over the chunks of part[c][t][n] (FP32, chunk order); a non-finite chunk sum is that
// chunk's dot product again in FP32 from W (N x K) and X (the slice's T x K)
__global__ void hgemm_sm60_sum_kernel(const __half* __restrict__ part, int nch, int64_t T, int64_t N, int64_t kc,
                                      const __half* __restrict__ W, const __half* __restrict__ X, int64_t K,
                                      float* __restrict__ Y, int64_t ldy, float beta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, n = i - t * N;
    float acc = beta != 0.0f ? beta * Y[t * ldy + n] : 0.0f;
    for (int c = 0; c < nch; ++c) {
        float p = __half2float(part[(int64_t) c * T * N + i]);
        if (!isfinite(p)) {
            const __half* w = W + n * K + c * kc;
            const __half* x = X + t * K + c * kc;
            p = 0.0f;
            for (int64_t k = 0; k < kc; ++k) p = fmaf(__half2float(w[k]), __half2float(x[k]), p);
        }
        acc += p;
    }
    Y[t * ldy + n] = acc;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(SAGUARO_PRE75_BUILD)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
void gemm_set_hgemm_sm60(int mode) { g_hgemm_sm60 = mode; }
bool gemm_hgemm_sm60_on() { return hgemm_sm60_for(current_cc()); }
bool gemm_hgemm_sm60_all_devices() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cudaGetLastError(); return false; }
    for (int d = 0; d < n; ++d) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (!hgemm_sm60_for(10 * major + minor)) return false;
    }
    return true;
}
bool Gemm::hgemm_sm60(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                      float beta) {
    if (T < 8 || N < 32 || !hgemm_sm60_for(current_cc())) return false;
    const int64_t kc = hgemm_sm60_kc(K);
    if (kc == 0) return false;
    const int nch = (int) (K / kc);
    const int64_t rows = std::min<int64_t>(T, std::max<int64_t>(1, kHgemmPartElems / (nch * N)));
    if (h16_part_elems_ < nch * N * rows) {
        cudaStreamSynchronize((cudaStream_t) stream_);   // (an earlier call on this stream may still read the old one)
        if (!grow(h16_part_, h16_part_elems_, nch * N * rows, retired_)) return false;
    }
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "prefill gemm: FP16 GEMMs on HFMA2 (SAGUARO_HGEMM_SM60, on by default on compute capability "
                             "6.0; =0 off): FP16 sums over K chunks of %lld, added in FP32\n", (long long) kc);
    const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        const cublasStatus_t st = cublasGemmStridedBatchedEx(
            (cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) kc, &one, W, CUDA_R_16F, (int) K,
            (long long) kc, X + t0 * K, CUDA_R_16F, (int) K, (long long) kc, &zero, h16_part_, CUDA_R_16F, (int) N,
            (long long) (N * n), nch, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            if (t0 == 0) return false;   // (nothing written yet: the FP32-accumulate call takes it)
            ck(st, "cublasGemmStridedBatchedEx (HFMA2, SAGUARO_HGEMM_SM60)");
        }
        hgemm_sm60_sum_kernel<<<(unsigned) ((n * N + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
            reinterpret_cast<const __half*>(h16_part_), nch, n, N, kc, reinterpret_cast<const __half*>(W),
            reinterpret_cast<const __half*>(X + t0 * K), K, Y + t0 * ldy, ldy, beta);
    }
    return true;
}
#else
void gemm_set_dense_f32(int) {}
void gemm_set_hgemm_sm60(int) {}
bool gemm_hgemm_sm60_on() { return false; }
bool gemm_hgemm_sm60_all_devices() { return false; }
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    const int64_t kN = strata::geo::kLR, kK = strata::geo::kHCD;   // 320 x 10240 (Qwen4 256 x 8192)
    if (!hipblaslt_state_ || N != kN || K != kK || T < 1) {
        if (N == kN && K == kK && !told.exchange(true))
            std::fprintf(stderr, "saguaro: SAGUARO_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "saguaro: SAGUARO_HCD_EXACT: the tuning table gives the hyper-connection down projection (N %lld, K %lld) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         (long long) kN, (long long) kK, id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: SAGUARO_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("SAGUARO_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (K <= 0 || !rdna2_sgemm_on(N)) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
    if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * rows * K) (void) hipStreamSynchronize((hipStream_t) stream_);
    if (!grow_tc(tc_w_, tc_w_elems_, 2 * N * K) || !grow_tc(tc_x_, tc_x_elems_, 2 * rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}
#endif

// stall-132: the conversion buffers at their largest - the activation slice for chunks of up to T rows (K up to k_max),
// the weight for a matrix of w_elems - taken at a quiet point (the stage's init: no verify window exists yet), so no
// later chunk grows them beside a running window.  false: no room now (they grow at first use, as before).
bool Gemm::reserve_bf16(int64_t T, int64_t k_max, int64_t w_elems) {
    bool ok = true;
#if !defined(__HIPCC__)
    const int path = bf16_path();
    if (path == 1 || path == 2) {
        const int64_t mult = path == 2 ? 2 : 1;
        if (T > 0 && k_max > 0) ok = grow(tc_x_, tc_x_elems_, mult * std::min<int64_t>(T * k_max, kXSliceElems), retired_);
        if (w_elems > 0) ok = grow(tc_w_, tc_w_elems_, mult * w_elems, retired_) && ok;
    }
    reserved_ = true;
#else
    (void) T; (void) k_max; (void) w_elems;
#endif
    release_retired();
    return ok;
}

// grow() for the instance's buffers, counted: a buffer that still has to grow after the reserve is an allocation on the
// prompt path beside running windows (safe only while no module loads lazily and nothing is freed) - said once, so a
// size the reserve missed shows up in the log
bool Gemm::grow_tc(uint16_t*& p, int64_t& have, int64_t want) {
    if (have >= want) return true;
    if (reserved_ && late_grows_++ == 0)
        std::fprintf(stderr, "saguaro prefill: a BF16 conversion buffer grew past its reserve (%lld -> %lld MiB): an "
                             "allocation beside running verify windows can stop the engine (stall-132)\n",
                     (long long) ((have * 2) >> 20), (long long) ((want * 2) >> 20));
    return grow(p, have, want, retired_);
}

// Frees the buffers grow() retired.  Only where nothing can be in flight on this Gemm's device that waits for the host:
// a cudaFree synchronizes the device (stall-132).
void Gemm::release_retired() {
    for (void* p : retired_) strata::mem_route::routed_cudaFree(p);
    retired_.clear();
}

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(SAGUARO_PRE75_BUILD)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef SAGUARO_USE_HIP
    // #313 (opt-in SAGUARO_WMMA_GEMM=1; SAGUARO_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 / RDNA4 WMMA dense GEMM,
    // before hipBLASLt; it returns false for shapes it does not take (and off the gfx11 / gfx12 cards) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("SAGUARO_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("SAGUARO_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // a padded X (SAGUARO_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;
#endif
#if !defined(__HIPCC__)
#if defined(SAGUARO_PRE75_BUILD)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    int path = K > 0 ? (tc_hold_ && bf16_path() == 1 ? 0 : bf16_path()) : 0;
    // SAGUARO_GEMM_AUTOTUNE: this machine's measured winner for the shape (a table loaded at init; the nearest
    // token bucket answers).  The gates stay - fp16tc needs more than one row to add and no accumulating beta,
    // and tc_hold_ (SAGUARO_BF16_TC_SKIP) stands - so a winner only ever moves a shape onto a route this build
    // runs.  The sweep only measures BF16 on 7.0-7.4 (the one card range with a choice: cuBLAS's BF16 call
    // against the FP16 tensor-core route), so the gates below match that range.
    if (const auto* r = autotune_winner("bf16", N, K, ldy, T)) {
        const int cc = current_cc();
        if (r->variant == "fp16tc" && !tc_hold_ && N > 1 && beta == 0.0f && cc >= 70 && cc < 75) {
            path = 1;
        } else if (r->variant == "cublas" && cc >= 70 && cc < 75) {
            path = 0;
        }
    }
    if ((path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow_tc(tc_w_, tc_w_elems_, mult * w_rows * K) && grow_tc(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(SAGUARO_PRE75_BUILD)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_, 1);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow_tc(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
#ifdef SAGUARO_USE_HIP
    // #313 (opt-in SAGUARO_WMMA_GEMM=1): RDNA3 / RDNA3.5 / RDNA4 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("SAGUARO_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("SAGUARO_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("SAGUARO_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(SAGUARO_PRE75_BUILD)
    // Tesla P100 (cc 6.0): the HFMA2 route (SAGUARO_HGEMM_SM60, hgemm_sm60 above); false: the calls below
    if (hgemm_sm60(X, W, Y, T, N, K, ldy, beta)) return;
    // Pascal, SAGUARO_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    // SAGUARO_GEMM_AUTOTUNE: a loaded table's winner for the shape decides too - "fp32" takes the route without
    // SAGUARO_DENSE_F32 (the bitwise gate min_t stays: below it the two kernels' sums differ and the FP16 call
    // runs whatever was measured), "fp16" keeps the FP16 call whatever the route measured
    bool at_f32 = false, at_no_f32 = false;
    if (const auto* r = autotune_winner("f16", N, K, ldy, T)) {
        at_f32 = r->variant == "fp32";
        at_no_f32 = r->variant == "fp16";
    }
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0;
        min_t > 0 && T >= min_t && !at_no_f32 && (dense_f32_on() || at_f32)) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // (grow() retires the old buffer now, stall-132; the sync stays for this stream's own order)
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow_tc(tc_w_, tc_w_elems_, 2 * N * K) && grow_tc(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(SAGUARO_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, SAGUARO_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx f16");
#endif
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(SAGUARO_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy, const char* tensor_name) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("SAGUARO_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // prefill_mmq_skip (env-reads-1313-settings; was SAGUARO_PREFILL_MMQ_SKIP - the old env name still
    // applies through the reader's shim): the listed tensor classes stay on the FP16 route instead of this
    // MMQ (the review's KL arms); the engine names them once so the arm that is running is on the record.
    // Empty (default): nothing skipped.
    static const std::string skip_list = [] {
        std::string v = ::strata::core::kernel_switches().prefill_mmq_skip;
        if (!v.empty())
            std::fprintf(stderr, "prefill gemm: prefill_mmq_skip: the %s classes stay on the FP16 route; the "
                                 "other dense classes take the int8 MMQ (SAGUARO_DENSE_MMQ=1)\n", v.c_str());
        return v;
    }();
    if (tensor_name != nullptr && strata::prefill::mmq_dense_skipped(skip_list, tensor_name)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up((size_t) (kRows + mmq::ids_pad()) * 4);   // + the MMQ ids pad (see mmq::ids_pad)
    if (!mmq_buf_) {
        if (strata::mem_route::routed_cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), kRows + mmq::ids_pad(), stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (SAGUARO_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
#if defined(SAGUARO_PREFILL_MMQ) && !defined(__HIPCC__) && defined(SAGUARO_PRE75_BUILD)
// ---- sm_61, sm61_dense_mmq=true (env-reads-1313-settings; was SAGUARO_SM61_DENSE_MMQ=1): the Q8_0 dense
// projections through llama.cpp's int8 MMQ (dp4a) ----
// Pascal has no tensor cores, so cuBLAS multiplies a dequantized weight in FP32 (6.1 - 8 TFLOPS on a Tesla P40 at
// 170 W); MMQ reads the Q8_0 weight and multiplies in int8 (10.6 - 13.9 for the same shapes, every conversion
// included).  The activations are rounded to q8_1, as decode and the prompt's experts round theirs, so the answers can
// differ from the FP32 route's.  No buffer of its own but the row table: the blocks and the q8_1 activations lie in the
// dequantization scratch, the FP32 activations in the FP32 route's slice.
namespace {
// a one-copy matrix (Q8Planes: the codes and the scales apart) as GGUF Q8_0 blocks, a 16-bit word a thread
__global__ void q8_planes_to_blocks_kernel(const uint16_t* __restrict__ qs, const uint16_t* __restrict__ d,
                                           uint16_t* __restrict__ out, int64_t n_blocks) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks * 17) return;
    const int64_t b = i / 17;
    const int k = (int) (i - b * 17);
    out[i] = k == 0 ? d[b] : qs[b * 16 + k - 1];
}
__global__ void mmq_bounds_kernel(int32_t* d, int32_t rows) { d[0] = 0; d[1] = rows; }
}  // namespace

bool Gemm::native_mmq_sm61(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                           int64_t ldy, const char* tensor_name) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 4096, kMinT = 256;
    // env-reads-1313-settings: the setting sm61_dense_mmq now (was SAGUARO_SM61_DENSE_MMQ - the old env
    // name still applies through the reader's shim); the store's default is off, the env-unset behaviour
    static const bool enabled = ::strata::core::kernel_switches().sm61_dense_mmq;
    if (!enabled || mmq_failed_) return false;
    // sm61_dense_mmq_skip (env-reads-1313-settings; was SAGUARO_SM61_DENSE_MMQ_SKIP - the old env name
    // still applies through the reader's shim): the listed tensor classes stay on the FP16 route instead of
    // this MMQ (the review's KL arms); the engine names them once so the arm that is running is on the
    // record.  Empty (default): nothing skipped.
    static const std::string skip_list = [] {
        std::string v = ::strata::core::kernel_switches().sm61_dense_mmq_skip;
        if (!v.empty())
            std::fprintf(stderr, "prefill gemm: sm61_dense_mmq_skip: the %s classes stay on the FP16 route; the "
                                 "other eligible Q8_0 dense classes take the int8 MMQ (sm61_dense_mmq=true)\n", v.c_str());
        return v;
    }();
    if (tensor_name != nullptr && strata::prefill::mmq_dense_skipped(skip_list, tensor_name)) return false;
    // (whole 256-value K tiles and 128-row tiles: nothing reads past a row or takes the fallback tiles)
    if (type != 8 || T < kMinT || K % 256 != 0 || N % 128 != 0 || current_cc() != 61 || !mmq::built() ||
        !mmq::fits(type, N))
        return false;
    cudaStream_t st = (cudaStream_t) stream_;
    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t w_bytes = mmq::matrix_bytes(type, N, K), xq_off = up(w_bytes + mmq::overread_bytes(type, K));
    const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
    if (scratch_bytes <= xq_off) return false;
    int64_t R = std::min<int64_t>({T, kRows, kXSliceElems / K});
    while (R >= kMinT && mmq::q8_bytes(R, K) > scratch_bytes - xq_off) R /= 2;
    if (R < kMinT) return false;
    if (!mmq_buf_) {
        const size_t ids_bytes = up((size_t) (kRows + mmq::ids_pad()) * 4);
        if (strata::mem_route::routed_cudaMalloc(&mmq_buf_, ids_bytes + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_buf_ = nullptr;
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) mmq_buf_, kRows + mmq::ids_pad(), stream_);
        std::fprintf(stderr, "prefill gemm: the Q8_0 dense projections read the prompt through the int8 MMQ "
                             "(sm61_dense_mmq=true)\n");
    }
    if (tc_x_elems_ < 2 * R * K) cudaStreamSynchronize(st);
    if (!grow_tc(tc_x_, tc_x_elems_, 2 * R * K)) return false;
    if (ldy <= 0) ldy = N;
    const int32_t* ids = (const int32_t*) mmq_buf_;
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + up((size_t) (kRows + mmq::ids_pad()) * 4));
    float* xf = reinterpret_cast<float*>(tc_x_);
    void* xq = (uint8_t*) scratch_ + xq_off;
    const void* w = W;
    strata::kernels::Q8Planes pl;
    if (strata::kernels::native_q8_0_planes_of(W, pl)) {
        if (pl.n_in != K || pl.n_out != N) return false;
        const int64_t nb = N * K / 32;
        q8_planes_to_blocks_kernel<<<(unsigned) ((nb * 17 + 255) / 256), 256, 0, st>>>(
            (const uint16_t*) pl.qs, (const uint16_t*) pl.d, scratch_, nb);
        w = scratch_;
    }
    for (int64_t t0 = 0; t0 < T; t0 += R) {
        const int64_t n = std::min<int64_t>(R, T - t0);
        f16_to_f32(X + t0 * K, xf, n * K, st);
        mmq::quantize(xf, nullptr, xq, type, K, K, n, stream_);
        mmq_bounds_kernel<<<1, 1, 0, st>>>(bounds, (int32_t) n);
        mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = w_bytes;
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ids;
        p.total_rows = n;
        p.max_rows = n;
        p.dst = Y + t0 * ldy;
        p.ld_dst = ldy;
        static_cast<mmq::Context*>(mmq_ctx_)->run(p, stream_);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "prefill gemm: int8 dense product: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(SAGUARO_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("SAGUARO_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "saguaro prefill: SAGUARO_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, const char* tensor_name) {
#ifdef SAGUARO_USE_HIP
    // S23 (opt-in SAGUARO_PF_PAD=1, with SAGUARO_PF_GEMM=1 on chunks of SAGUARO_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    static const bool pad_on = [] { const char* v = std::getenv("SAGUARO_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("SAGUARO_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("SAGUARO_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
    // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef SAGUARO_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (SAGUARO_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0, tensor_name);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(SAGUARO_PREFILL_MMQ) && defined(__HIPCC__)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy, tensor_name)) return;
#endif
#if defined(SAGUARO_PREFILL_MMQ) && !defined(__HIPCC__) && defined(SAGUARO_PRE75_BUILD)
    if (beta == 0.0f && native_mmq_sm61(X, ggml_type, W_blocks, Y, T, N, K, ldy, tensor_name)) return;
#endif
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

// ---- SAGUARO_GEMM_AUTOTUNE's first-start sweep (autotune_sweep is forward-declared above; this block needs the
// autotune state, the conversion kernels, current_cc and the hipBLASLt descriptors, all above it).  The caller
// (autotune_init) holds autotune_state's mutex while the sweep runs: it touches the state's table without
// locking - the sweep runs at Gemm::init before any request is served, and mode stays 0 until it is over, so no
// reader can race it.

namespace {

constexpr int kSweepWarmups = 2;
constexpr int kSweepReps = 3;

// The sweep buffers' deterministic pattern (non-zero, non-denormal, in range for both formats): a fixed pattern
// makes two runs of the sweep comparable, which a random fill would not.
uint16_t sweep_pattern_bits(float f, bool bf16) {
    if (bf16) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        return (uint16_t) (bits >> 16);   // BF16 is the float's upper half on both backends
    }
    const __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// One variant's timing: kSweepWarmups warmup runs (cuBLAS / hipBLASLt load kernels lazily), then kSweepReps
// event-timed reps, the mean in ms; -1 when a run failed (failed) or the stream died.  The conversions a variant
// needs are inside the timed region: the production call pays them, so the measurement must too.
template <class Run>
double sweep_time_ms(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1, bool& failed, Run&& run) {
    failed = false;
    for (int i = 0; i < kSweepWarmups; ++i) {
        run();
        if (failed) return -1;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    double sum = 0;
    for (int i = 0; i < kSweepReps; ++i) {
        if (cudaEventRecord(ev0, stream) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
        run();
        if (failed) return -1;
        if (cudaEventRecord(ev1, stream) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
        if (cudaEventSynchronize(ev1) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
        sum += ms;
    }
    return sum / kSweepReps;
}

// The sweep's per-shape buffers (freed per shape: the sweep runs once at start and VRAM is not its to hold).
struct SweepBuffers {
    uint16_t *x = nullptr, *w = nullptr;       // the operands (t x k and n x k, 2 bytes each)
    float* y = nullptr;                        // the output (ldy x t, fp32)
    uint16_t *x16 = nullptr, *w16 = nullptr;   // the BF16 route's FP16 conversion targets
    float* x32 = nullptr;                      // the FP32 route's conversion targets
    float* w32 = nullptr;
    ~SweepBuffers() {
        if (x) strata::mem_route::routed_cudaFree(x);
        if (w) strata::mem_route::routed_cudaFree(w);
        if (y) strata::mem_route::routed_cudaFree(y);
        if (x16) strata::mem_route::routed_cudaFree(x16);
        if (w16) strata::mem_route::routed_cudaFree(w16);
        if (x32) strata::mem_route::routed_cudaFree(x32);
        if (w32) strata::mem_route::routed_cudaFree(w32);
    }
};

// A sample of y (the last rep's product): finite or the variant is rejected - a kernel that ran but produced
// garbage must not win.  ev1 is synchronized by the caller, so y's writes are visible to the host copy.
bool sweep_output_finite(const float* y, int64_t elems) {
    float sample[256];
    const size_t take = (size_t) std::min<int64_t>(256, elems);
    if (cudaMemcpy(sample, y, take * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (size_t i = 0; i < take; ++i)
        if (!std::isfinite(sample[i])) return false;
    return true;
}

#if defined(__HIPCC__) && defined(SAGUARO_HIPBLASLT_AVAILABLE)
// The AMD sweep: every shape's choice is hipBLASLt's solution against the plain hipBLAS call (the engine's
// fallback when no solution resolves).  Up to 16 heuristic solutions per shape behind the tuner's gates (state,
// workspace) and a finiteness sample; the winner is "default" or "lt<id>" - the tokens resolve_hipblaslt_algo
// reads.
int autotune_sweep_hip(void* handle_v, void* stream_v) {
    auto stream = (cudaStream_t) stream_v;
    AutotuneState& st = autotune_state();
    hipblasLtHandle_t lt = nullptr;
    if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: hipBLASLt handle creation failed; nothing to measure\n");
        return -1;
    }
    hipblasLtMatmulPreference_t pref = nullptr;
    void* ws = nullptr;
    const size_t ws_bytes = (size_t) 32 << 20;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    const bool ok = hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
                    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                          sizeof(ws_bytes)) == HIPBLAS_STATUS_SUCCESS &&
                    strata::mem_route::routed_hipMalloc(&ws, ws_bytes) == hipSuccess && hipEventCreate(&ev0) == hipSuccess &&
                    hipEventCreate(&ev1) == hipSuccess;
    if (!ok) {
        (void) hipGetLastError();
        std::fprintf(stderr, "saguaro prefill: gemm autotune: the sweep's preference / workspace / events could not "
                             "be created; nothing measured\n");
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (ws) strata::mem_route::routed_hipFree(ws);
        if (ev0) hipEventDestroy(ev0);
        if (ev1) hipEventDestroy(ev1);
        hipblasLtDestroy(lt);
        return -1;
    }
    int measured = 0;
    bool saved = false;
    const float alpha = 1.0f, beta = 0.0f;
    for (const auto& sh : gemm_autotune::sweep_shapes(strata::geo::kQwen4)) {
        const bool bf16 = std::string(sh.dtype) == "bf16";
        const int64_t n = sh.n, k = sh.k, t = sh.t, ldy = n;
        SweepBuffers bufs;
        std::vector<uint16_t> hx((size_t) t * k), hw((size_t) n * k);
        for (size_t i = 0; i < hx.size(); ++i)
            hx[i] = sweep_pattern_bits((float) ((int) (i % 17) - 8) * 0.125f, bf16);
        for (size_t i = 0; i < hw.size(); ++i)
            hw[i] = sweep_pattern_bits((float) ((int) (i % 13) - 6) * 0.0625f, bf16);
        if (strata::mem_route::routed_hipMalloc((void**) &bufs.x, (size_t) t * k * 2) != hipSuccess ||
            strata::mem_route::routed_hipMalloc((void**) &bufs.w, (size_t) n * k * 2) != hipSuccess ||
            strata::mem_route::routed_hipMalloc((void**) &bufs.y, (size_t) ldy * t * 4) != hipSuccess) {
            (void) hipGetLastError();
            std::fprintf(stderr, "saguaro prefill: gemm autotune: no GPU memory for the sweep's %lld x %lld at T "
                                 "%lld; shape skipped\n",
                         (long long) n, (long long) k, (long long) t);
            continue;
        }
        hipMemcpy(bufs.x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(bufs.w, hw.data(), hw.size() * 2, hipMemcpyHostToDevice);
        const hipDataType itype = bf16 ? HIP_R_16BF : HIP_R_16F;
        double best_ms = -1;
        std::string best;
        // the plain hipBLAS call: the engine's fallback, and the baseline every solution must beat
        {
            bool failed = false;
            const double ms = sweep_time_ms(stream, ev0, ev1, failed, [&] {
                const hipblasStatus_t s = hipblasGemmEx((hipblasHandle_t) handle_v, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                                        (int) n, (int) t, (int) k, &alpha, bufs.w, itype, (int) k,
                                                        bufs.x, itype, (int) k, &beta, bufs.y, HIP_R_32F, (int) ldy,
                                                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                if (s != HIPBLAS_STATUS_SUCCESS) failed = true;
            });
            if (ms > 0 && sweep_output_finite(bufs.y, ldy * t)) { best_ms = ms; best = "default"; }
        }
        // hipBLASLt's heuristic solutions, the tuner's gates
        HipLtDescriptors desc;
        if (desc.init(itype, (int) t, (int) n, (int) k, (int) ldy)) {
            hipblasLtMatmulHeuristicResult_t hs[16]{};
            int count = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(lt, desc.op, desc.a, desc.b, desc.c, desc.c, pref, 16, hs,
                                                &count) == HIPBLAS_STATUS_SUCCESS) {
                for (int h = 0; h < count; ++h) {
                    if (hs[h].state != HIPBLAS_STATUS_SUCCESS || hs[h].workspaceSize > ws_bytes) continue;
                    auto algo = hs[h].algo;   // (non-const: hipblaslt_ext::getIndexFromAlgo takes a reference)
                    const int64_t id = hipblaslt_ext::getIndexFromAlgo(algo);
                    if (id <= 0) continue;
                    bool failed = false;
                    const double ms = sweep_time_ms(stream, ev0, ev1, failed, [&] {
                        const hipblasStatus_t s = hipblasLtMatmul(lt, desc.op, &alpha, bufs.w, desc.a, bufs.x,
                                                                  desc.b, &beta, bufs.y, desc.c, bufs.y, desc.c,
                                                                  &algo, ws, ws_bytes, stream);
                        if (s != HIPBLAS_STATUS_SUCCESS) failed = true;
                    });
                    if (ms <= 0 || !sweep_output_finite(bufs.y, ldy * t)) continue;
                    if (best.empty() || ms < best_ms) { best_ms = ms; best = "lt" + std::to_string(id); }
                }
            }
        }
        if (!best.empty()) {
            const gemm_autotune::Row r{sh.phase, sh.dtype, n, k, ldy, t, best, best_ms};
            if (st.table.add_if_absent(r)) {
                ++measured;
                std::string serr;
                saved = st.table.save(st.path, st.fp, serr);
                if (!saved)
                    std::fprintf(stderr, "saguaro prefill: gemm autotune: could not save %s (%s)\n",
                                 st.path.c_str(), serr.c_str());
            }
        }
    }
    if (!saved) {   // nothing on disk yet (no shape had a choice, or every save failed): persist the (possibly
                    // empty) table so later starts load it instead of measuring again
        std::string serr;
        saved = st.table.save(st.path, st.fp, serr);
        if (!saved)
            std::fprintf(stderr, "saguaro prefill: gemm autotune: could not save %s (%s)\n", st.path.c_str(),
                         serr.c_str());
    }
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);
    strata::mem_route::routed_hipFree(ws);
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtDestroy(lt);
    return measured;
}
#endif

#if !defined(__HIPCC__)
// The CUDA sweep: the variants a card's default policy leaves a choice between - BF16 on 7.0-7.4 (cuBLAS's BF16
// call against the FP16 tensor-core route, bf16_path()'s own choice) and FP16 on a pre-sm_75 build's Pascal (the
// FP16 call against the FP32 route, where dense_f32_min_t says the two agree bitwise).  Every other card / dtype
// has one route per shape: no row, and the table stays honest about what was measured.
int autotune_sweep_cuda(void* handle_v, void* stream_v) {
    auto handle = (cublasHandle_t) handle_v;
    auto stream = (cudaStream_t) stream_v;
    AutotuneState& st = autotune_state();
    const int cc = current_cc();
    if (cc <= 0) {
        std::fprintf(stderr, "saguaro prefill: gemm autotune: this card's compute capability could not be read; "
                             "nothing to measure\n");
        return -1;
    }
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "saguaro prefill: gemm autotune: the sweep's timing events could not be created; "
                             "nothing measured\n");
        return -1;
    }
    int measured = 0;
    bool saved = false;
    const float alpha = 1.0f, beta = 0.0f;
    for (const auto& sh : gemm_autotune::sweep_shapes(strata::geo::kQwen4)) {
        const bool bf16 = std::string(sh.dtype) == "bf16";
        const int64_t n = sh.n, k = sh.k, t = sh.t, ldy = n;
        std::vector<std::string> variants;
        if (bf16) {
            if (cc >= 70 && cc < 75) variants = {"cublas", "fp16tc"};   // bf16_path()'s 7.0-7.4 choice
        }
#if defined(SAGUARO_PRE75_BUILD)
        else if (cc >= 60 && cc < 70 && dense_f32_min_t(n, k) > 0 && t >= dense_f32_min_t(n, k)) {
            variants = {"fp16", "fp32"};   // the dense_f32 route's bitwise gate (min_t) holds
        }
#endif
        if (variants.empty()) continue;   // one route on this card for this shape: nothing to measure
        const bool need16 = std::find(variants.begin(), variants.end(), "fp16tc") != variants.end();
        const bool need32 = std::find(variants.begin(), variants.end(), "fp32") != variants.end();
        SweepBuffers bufs;
        std::vector<uint16_t> hx((size_t) t * k), hw((size_t) n * k);
        for (size_t i = 0; i < hx.size(); ++i)
            hx[i] = sweep_pattern_bits((float) ((int) (i % 17) - 8) * 0.125f, bf16);
        for (size_t i = 0; i < hw.size(); ++i)
            hw[i] = sweep_pattern_bits((float) ((int) (i % 13) - 6) * 0.0625f, bf16);
        bool oom = strata::mem_route::routed_cudaMalloc((void**) &bufs.x, (size_t) t * k * 2) != cudaSuccess ||
                   strata::mem_route::routed_cudaMalloc((void**) &bufs.w, (size_t) n * k * 2) != cudaSuccess ||
                   strata::mem_route::routed_cudaMalloc((void**) &bufs.y, (size_t) ldy * t * 4) != cudaSuccess;
        if (!oom && need16 && (strata::mem_route::routed_cudaMalloc((void**) &bufs.w16, (size_t) n * k * 2) != cudaSuccess ||
                               strata::mem_route::routed_cudaMalloc((void**) &bufs.x16, (size_t) t * k * 2) != cudaSuccess))
            oom = true;
        if (!oom && need32 && (strata::mem_route::routed_cudaMalloc((void**) &bufs.w32, (size_t) n * k * 4) != cudaSuccess ||
                               strata::mem_route::routed_cudaMalloc((void**) &bufs.x32, (size_t) t * k * 4) != cudaSuccess))
            oom = true;
        if (oom) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "saguaro prefill: gemm autotune: no GPU memory for the sweep's %lld x %lld at T "
                                 "%lld; shape skipped\n",
                         (long long) n, (long long) k, (long long) t);
            continue;
        }
        cudaMemcpy(bufs.x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bufs.w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        double best_ms = -1;
        std::string best;
        for (const std::string& variant : variants) {
            bool failed = false;
            double ms = -1;
            if (variant == "cublas" || variant == "fp16") {
                const cudaDataType_t dt = variant == "cublas" ? CUDA_R_16BF : CUDA_R_16F;
                ms = sweep_time_ms(stream, ev0, ev1, failed, [&] {
                    const cublasStatus_t s = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) t,
                                                          (int) k, &alpha, bufs.w, dt, (int) k, bufs.x, dt, (int) k,
                                                          &beta, bufs.y, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F,
                                                          CUBLAS_GEMM_DEFAULT);
                    if (s != CUBLAS_STATUS_SUCCESS) failed = true;
                });
            } else if (variant == "fp16tc") {
                ms = sweep_time_ms(stream, ev0, ev1, failed, [&] {
                    bf16_to_f16(bufs.w, bufs.w16, n * k, stream);
                    bf16_to_f16(bufs.x, bufs.x16, t * k, stream, 1);
                    const cublasStatus_t s = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) t,
                                                          (int) k, &alpha, bufs.w16, CUDA_R_16F, (int) k, bufs.x16,
                                                          CUDA_R_16F, (int) k, &beta, bufs.y, CUDA_R_32F, (int) ldy,
                                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (s != CUBLAS_STATUS_SUCCESS) failed = true;
                });
            }
#if defined(SAGUARO_PRE75_BUILD)
            else if (variant == "fp32") {
                ms = sweep_time_ms(stream, ev0, ev1, failed, [&] {
                    f16_to_f32(bufs.w, bufs.w32, n * k, stream);
                    f16_to_f32(bufs.x, bufs.x32, t * k, stream);
                    const cublasStatus_t s = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) t, (int) k,
                                                         &alpha, bufs.w32, (int) k, bufs.x32, (int) k, &beta, bufs.y,
                                                         (int) ldy);
                    if (s != CUBLAS_STATUS_SUCCESS) failed = true;
                });
            }
#endif
            if (failed || ms <= 0) continue;
            if (!sweep_output_finite(bufs.y, ldy * t)) continue;
            if (best.empty() || ms < best_ms) { best_ms = ms; best = variant; }
        }
        if (!best.empty()) {
            const gemm_autotune::Row r{sh.phase, sh.dtype, n, k, ldy, t, best, best_ms};
            if (st.table.add_if_absent(r)) {
                ++measured;
                std::string serr;
                saved = st.table.save(st.path, st.fp, serr);
                if (!saved)
                    std::fprintf(stderr, "saguaro prefill: gemm autotune: could not save %s (%s)\n",
                                 st.path.c_str(), serr.c_str());
            }
        }
    }
    if (!saved) {   // nothing on disk yet (no shape had a choice, or every save failed): persist the (possibly
                    // empty) table so later starts load it instead of measuring again
        std::string serr;
        saved = st.table.save(st.path, st.fp, serr);
        if (!saved)
            std::fprintf(stderr, "saguaro prefill: gemm autotune: could not save %s (%s)\n", st.path.c_str(),
                         serr.c_str());
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return measured;
}
#endif

int autotune_sweep(void* cublas_handle, void* stream) {
#if defined(__HIPCC__) && !defined(SAGUARO_HIPBLASLT_AVAILABLE)
    // No hipBLASLt in this build: the plain hipBLAS call is the only route, so there is no per-shape choice to
    // measure.  An empty table (right fingerprint) is written so later starts load it instead of re-measuring.
    AutotuneState& st = autotune_state();
    std::string serr;
    st.table.save(st.path, st.fp, serr);
    std::fprintf(stderr, "saguaro prefill: gemm autotune: this build has no hipBLASLt; no per-shape choice to "
                         "measure (an empty table is written)\n");
    return 0;
#elif defined(__HIPCC__)
    return autotune_sweep_hip(cublas_handle, stream);
#else
    return autotune_sweep_cuda(cublas_handle, stream);
#endif
}

}  // namespace

}  // namespace strata::prefill
