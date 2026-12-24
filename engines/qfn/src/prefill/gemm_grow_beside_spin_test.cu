// src/prefill/gemm_grow_beside_spin_test.cu - stall-132: a prompt GEMM whose conversion buffer grows must not wait for
// a verify window's spin kernel on the same card (GPU, synthetic, no model).
//
// The 12-05 batched-read stalls: Gemm::bf16 grew its FP16 conversion buffer for a larger chunk with cudaFree +
// cudaMalloc on the read's thread.  cudaFree synchronizes the whole device while holding the driver's lock; a doorbell
// window spinning on that card for a host word never ends, so the free never returns, and every other thread's CUDA
// call (the pump's cudaGraphLaunch) waits for the lock - nobody raises the word (gdb 16:29: cuMemFree under
// Gemm::bf16 vs cuGraphLaunch in pthread_rwlock_rdlock, the card at 100 %).
//
// Here: a spin kernel on its own stream waits for a mapped host word; on another thread a Gemm::bf16 whose buffers were
// reserved (Gemm::reserve_bf16, as Prefill::init now does) runs a full chunk and a short one of another shape; each must
// finish within 5 s while the spinner spins, with no allocation (the word is raised afterwards, or at the timeout, so a
// failing build still exits); and an unreserved grow there must retire its old buffer, not cudaFree it.  --old shows
// the pre-fix grow (cudaFree) blocking, --grow an unreserved grow, --lazy a first-use module load under
// CUDA_MODULE_LOADING=LAZY blocking (the engine loads every module at start; T4, CUDA 13.1).
// Exit 0 pass, 1 fail, 77 skip (a card whose BF16 products take no conversion buffer).
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace {

__device__ __forceinline__ void nap(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void) ns;
#endif
}

__global__ void spin_until(volatile unsigned* word, unsigned want) {
    if (threadIdx.x == 0)
        while (*word < want) nap(1000);
}

bool ok_or(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// One case: `gemm` runs a T x N x K product on `st` from a thread of its own while a spinner holds the card.
bool beside_spinner(strata::prefill::Gemm& gemm, cudaStream_t st, int64_t T, int64_t N, int64_t K, const uint16_t* X,
                    const uint16_t* W, float* Y, const char* what) {
    unsigned* h_word = nullptr;
    unsigned* d_word = nullptr;
    if (!ok_or(strata::mem_route::routed_cudaHostAlloc((void**) &h_word, 64, cudaHostAllocMapped), "mapped word") ||
        !ok_or(cudaHostGetDevicePointer((void**) &d_word, h_word, 0), "mapped word pointer"))
        return false;
    *(volatile unsigned*) h_word = 0;
    cudaStream_t spin = nullptr;
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);   // (the windows' streams are at the top priority, verify.cpp)
    if (!ok_or(cudaStreamCreateWithPriority(&spin, cudaStreamNonBlocking, hi), "spin stream")) return false;
    spin_until<<<1, 32, 0, spin>>>(d_word, 1);
    if (!ok_or(cudaGetLastError(), "spin launch")) return false;

    std::atomic<bool> done{false};
    std::thread reader([&] {
        gemm.bf16(X, W, Y, T, N, K);
        cudaStreamSynchronize(st);
        done.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    while (!done.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool finished = done.load();
    *(volatile unsigned*) h_word = 1;   // the release (a host store: no CUDA call, so it works even when the free hangs)
    reader.join();
    cudaStreamSynchronize(spin);
    cudaStreamDestroy(spin);
    strata::mem_route::routed_cudaFreeHost(h_word);
    std::printf("%s: %s (T %lld, %zu buffer(s) retired)\n", what,
                finished ? "finished beside the spinner" : "FAIL - waited for the spinner (a device-wide sync)",
                (long long) T, gemm.retired_count());
    return finished;
}

}  // namespace

// --old: the pre-fix grow (cudaFree + cudaMalloc of a 2-byte buffer) beside the spinner, for showing the mechanism; the
// ctest does not run it (it waits the 5 s timeout and reports FAIL by design)
bool old_grow_beside_spinner() {
    unsigned* h_word = nullptr;
    unsigned* d_word = nullptr;
    strata::mem_route::routed_cudaHostAlloc((void**) &h_word, 64, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**) &d_word, h_word, 0);
    *(volatile unsigned*) h_word = 0;
    void* buf = nullptr;
    strata::mem_route::routed_cudaMalloc(&buf, 1 << 20);
    cudaStream_t spin = nullptr;
    cudaStreamCreateWithFlags(&spin, cudaStreamNonBlocking);
    spin_until<<<1, 32, 0, spin>>>(d_word, 1);
    std::atomic<bool> done{false};
    std::thread t([&] {
        strata::mem_route::routed_cudaFree(buf);                    // the old grow: free the outgrown buffer ...
        strata::mem_route::routed_cudaMalloc(&buf, 2 << 20);        // ... and take the larger one
        done.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    while (!done.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool finished = done.load();
    *(volatile unsigned*) h_word = 1;
    t.join();
    cudaDeviceSynchronize();
    std::printf("old grow (cudaFree + cudaMalloc) beside a spinning window: %s\n",
                finished ? "finished (no device-wide wait on this driver)" : "BLOCKED until the release (the stall's mechanism)");
    return finished;
}

int main(int argc, char** argv) {
    // as the engine (generate.cpp sets it before any CUDA call): every kernel loaded with the context - except --lazy,
    // which shows what a first-use module load does beside the spinner
    if (!(argc > 1 && std::string(argv[1]) == "--lazy")) setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    if (argc > 1 && std::string(argv[1]) == "--old") return old_grow_beside_spinner() ? 0 : 1;
    setenv("SAGUARO_BF16_TC", "2", 0);   // the FP16 conversion path on any card (bf16_path's test mode)
    int dev = 0, maj = 0, min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    cudaStream_t st = nullptr;
    if (!ok_or(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream")) return 1;
    constexpr int64_t kT = 4096, kN = 512, kK = 2048;
    uint16_t *X = nullptr, *W = nullptr;
    float* Y = nullptr;
    if (!ok_or(strata::mem_route::routed_cudaMalloc((void**) &X, kT * kK * 2), "X") || !ok_or(strata::mem_route::routed_cudaMalloc((void**) &W, kN * kK * 2), "W") ||
        !ok_or(strata::mem_route::routed_cudaMalloc((void**) &Y, kT * kN * 4), "Y"))
        return 1;
    cudaMemset(X, 0, kT * kK * 2);
    cudaMemset(W, 0, kN * kK * 2);
    std::string err;
    bool pass = true;
    const bool show_grow = argc > 1 && std::string(argv[1]) == "--grow";
    if (argc > 1 && std::string(argv[1]) == "--lazy") {   // a GEMM shape never run before, beside the spinner: under
        // CUDA_MODULE_LOADING=LAZY (the default) its first kernel's module load waits for the device too
        strata::prefill::Gemm gemm;
        if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
        gemm.reserve_bf16(kT, kK, kN * kK);
        gemm.bf16(X, W, Y, 64, kN, kK);
        if (!ok_or(cudaStreamSynchronize(st), "warm-up")) return 1;
        return beside_spinner(gemm, st, 6, kN, kK / 8, X, W, Y, "a first-run GEMM shape beside a spinning window") ? 0 : 1;
    }
    if (show_grow) {   // --grow: an unreserved buffer growing beside the spinner (no cudaFree any more, but the cudaMalloc
                       // still waits for the spinner on a T4: why the reserve, not the retire, is the fix)
        strata::prefill::Gemm gemm;
        if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
        gemm.bf16(X, W, Y, 64, kN, kK);
        if (!ok_or(cudaStreamSynchronize(st), "warm-up")) return 1;
        return beside_spinner(gemm, st, kT, kN, kK, X, W, Y, "unreserved grow beside a spinning window") ? 0 : 1;
    }
    {   // 1. reserved at init (Prefill::init's call): a full chunk beside the spinner allocates nothing and finishes
        strata::prefill::Gemm gemm;
        if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
        if (!gemm.bf16_converts_x()) {
            std::printf("gemm_grow_beside_spin_test: SKIP - compute capability %d.%d takes no conversion buffer\n", maj, min);
            return 77;
        }
        if (!gemm.reserve_bf16(kT, kK, kN * kK)) { std::printf("FAIL: reserve_bf16\n"); return 1; }
        // the stage has read before any window runs: the GEMM shapes (and their cuBLAS kernels, which CUDA's lazy module
        // loading loads at first use - a load also waits for the device, see --lazy) have run once, at smaller sizes
        gemm.bf16(X, W, Y, 64, kN, kK);
        gemm.bf16(X, W, Y, 6, kN, kK / 8);
        if (!ok_or(cudaStreamSynchronize(st), "warm-up")) return 1;
        pass = beside_spinner(gemm, st, kT, kN, kK, X, W, Y, "reserved full chunk beside a spinning window") && pass;
        // a short chunk with a narrower K (another product's path, as the 6-token chunk of the 16:29 stall)
        pass = beside_spinner(gemm, st, 6, kN, kK / 8, X, W, Y, "reserved short chunk beside a spinning window") && pass;
        if (gemm.late_grows() != 0 || gemm.retired_count() != 0) {
            std::printf("FAIL: %lld grow(s) after the reserve, %zu buffer(s) retired\n", (long long) gemm.late_grows(),
                        gemm.retired_count());
            pass = false;
        }
    }
    {   // 2. an unreserved buffer that grows beside the spinner: the outgrown one is retired, not freed (a cudaFree here
        // waits for the whole device - the 16:29 backtrace); the allocation alone does not wait with every module loaded
        strata::prefill::Gemm gemm;
        if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
        gemm.bf16(X, W, Y, 64, kN, kK);
        gemm.bf16(X, W, Y, kT / 2, kN, kK);   // (the shapes' kernels, as the stage's earlier reads ran them)
        if (!ok_or(cudaStreamSynchronize(st), "warm-up")) return 1;
        pass = beside_spinner(gemm, st, kT, kN, kK, X, W, Y, "unreserved grow beside a spinning window") && pass;
        gemm.release_retired();
    }
    {   // 3. a size the reserve missed is counted and said (no spinner here: the allocation itself is the finding)
        strata::prefill::Gemm gemm;
        if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
        if (!gemm.reserve_bf16(64, kK, kN * kK)) { std::printf("FAIL: reserve_bf16\n"); return 1; }
        gemm.bf16(X, W, Y, kT, kN, kK);
        if (!ok_or(cudaStreamSynchronize(st), "late grow")) return 1;
        const bool counted = gemm.late_grows() == 1 && gemm.retired_count() == 1;
        gemm.release_retired();   // (a quiet point: nothing spins here)
        std::printf("a chunk past the reserve: %s\n", counted && gemm.retired_count() == 0
                                                         ? "counted, its old buffer retired then freed at the quiet point"
                                                         : "FAIL - not counted / not retired");
        pass = counted && gemm.retired_count() == 0 && pass;
    }
    strata::mem_route::routed_cudaFree(X);
    strata::mem_route::routed_cudaFree(W);
    strata::mem_route::routed_cudaFree(Y);
    std::printf("gemm_grow_beside_spin_test (cc %d.%d): %s\n", maj, min, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
