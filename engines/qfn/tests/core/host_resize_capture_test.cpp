// GitHub #43, no card: resizing a host K/V copy (and giving the YaRN rows back) beside another thread's open graph
// capture.  The engine's own code (layer.cpp) runs on a stand-in runtime with CUDA's rule: a device-wide wait while a
// stream of that card captures is refused and invalidates the capture.  The linker puts it in the runtime's place (--wrap,
// CMakeLists.txt).  One run per mode: prefix | pieces.
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/layer.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
std::atomic<int> capturing{0}, spoiled{0}, waits{0}, refused{0}, refuse_register{0};
thread_local cudaError_t last = cudaSuccess;
}  // namespace

// ---- the stand-in runtime
extern "C" {
cudaError_t __wrap_cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
cudaError_t __wrap_cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 1; return cudaSuccess; }
cudaError_t __wrap_cudaGetLastError(void) { const cudaError_t e = last; last = cudaSuccess; return e; }
cudaError_t __wrap_cudaHostRegister(void*, size_t, unsigned) {
    int n = refuse_register.load();
    while (n > 0 && !refuse_register.compare_exchange_weak(n, n - 1)) {}
    return n > 0 ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t __wrap_cudaHostUnregister(void*) { return cudaSuccess; }
cudaError_t __wrap_cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceSynchronize(void) {
    ++waits;
    if (capturing.load() == 0) return cudaSuccess;
    ++spoiled;
    ++refused;
    return last = cudaErrorStreamCaptureUnsupported;
}
cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { spoiled = 0; ++capturing; return cudaSuccess; }
cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    --capturing;
    *g = nullptr;
    return spoiled.load() > 0 ? cudaErrorStreamCaptureInvalidated : cudaSuccess;
}
}

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
// `resize` starts while another thread's capture is open for 200 ms (the pull request's delay)
template <class F>
void beside_capture(const char* what, F&& resize) {
    std::atomic<bool> open{false};
    cudaError_t end = cudaSuccess;
    waits = refused = 0;
    std::thread capture([&] {
        cudaGraph_t g = nullptr;
        (void) strata::core::begin_capture(nullptr, cudaStreamCaptureModeThreadLocal);
        open = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        end = strata::core::end_capture(nullptr, &g);
    });
    while (!open) std::this_thread::yield();
    const bool did = resize();
    capture.join();
    check(did && waits > 0, std::string(what) + ": resized, after a device-wide wait");
    check(end == cudaSuccess, std::string(what) + ": the other thread's capture ends well");
    check(refused == 0, std::string(what) + ": the wait is not refused");
}
}  // namespace

int main(int argc, char** argv) {
    const bool prefix = argc > 1 && std::strcmp(argv[1], "prefix") == 0;
#if defined(_WIN32)
    _putenv_s("SAGUARO_KV_HOST_PREFIX", prefix ? "1" : "0");
#else
    setenv("SAGUARO_KV_HOST_PREFIX", prefix ? "1" : "0", 1);
#endif
    using namespace strata::core;
    static QsaState st;
    check(qsa_test_host_pool(st, {1024, 1024}, 1 << 20, 4), "the pool stands");
    check(qsa_host_grow(st, 32768), "the first step");
    if (prefix) {
        beside_capture("grow", [&] { return qsa_host_grow(st, 400000) && qsa_host_backed_cells(st) >= 400000; });
        // a refused registration, and nobody gives RAM: one wait, not a second one with nothing to try
        waits = 0;
        refuse_register = 64;
        (void) qsa_host_grow(st, 1200000);
        refuse_register = 0;
        check(waits == 1, "a grow that got no RAM waits for the card once (" + std::to_string(waits) + ")");
        check(qsa_host_grow(st, 1200000), "and the next one grows");
    } else {
        check(qsa_host_grow(st, 1200000), "a larger copy");
    }
    beside_capture("trim", [&] { return qsa_host_trim(st, 4096) > 0; });
    qsa_test_yarn_rows();   // a card's YaRN rows, given back on a read's set-up thread
    beside_capture("YaRN rows", [&] { (void) qsa_rope_yarn_trim(); return true; });
    std::printf("host_resize_capture_test %s: %d failures\n", prefix ? "prefix" : "pieces", failures);
    return failures == 0 ? 0 : 1;
}
