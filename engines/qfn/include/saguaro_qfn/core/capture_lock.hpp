#pragma once
// A device-wide synchronize while any thread captures a graph invalidates that capture (stage threads capture batch
// windows while the main thread restores checkpoints): captures hold this lock shared, device syncs hold it exclusive.
#include <cuda_runtime.h>

#include <saguaro_qfn/core/window_guard.hpp>

#include <mutex>
#include <shared_mutex>

namespace strata::core {

inline std::shared_mutex& capture_mutex() {
    static std::shared_mutex m;
    return m;
}

inline std::shared_lock<std::shared_mutex>& capture_hold() {
    thread_local std::shared_lock<std::shared_mutex> hold;
    return hold;
}

// Held from begin_capture to end_capture only (instantiate and VRAM relief run after it); never device_sync() inside.
inline cudaError_t begin_capture(cudaStream_t s, cudaStreamCaptureMode mode) {
    auto& hold = capture_hold();
    if (!hold.owns_lock()) hold = std::shared_lock<std::shared_mutex>(capture_mutex());
    const cudaError_t e = cudaStreamBeginCapture(s, mode);
    if (e != cudaSuccess) hold.unlock();
    return e;
}

inline cudaError_t end_capture(cudaStream_t s, cudaGraph_t* graph) {
    const cudaError_t e = cudaStreamEndCapture(s, graph);
    auto& hold = capture_hold();
    if (hold.owns_lock()) hold.unlock();
    return e;
}

// A blocking copy / fill on the legacy stream that another thread's open capture tolerates.  HIP (ROCm <= 7.1) fails a
// plain hipMemcpy / hipMemset from ANY thread while ANY thread captures, in every capture mode, and invalidates every
// open capture with it (CHECK_STREAM_CAPTURING); the async call on the same legacy stream, waited out, is the same
// order and done on return, and is not checked.  CUDA (thread-local captures) and Metal: the plain call.
inline cudaError_t legacy_copy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
    const cudaError_t e = cudaMemcpyAsync(dst, src, n, kind, nullptr);
    return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
#else
    return cudaMemcpy(dst, src, n, kind);
#endif
}
inline cudaError_t legacy_memset(void* dst, int value, size_t n) {
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
    const cudaError_t e = cudaMemsetAsync(dst, value, n, nullptr);
    return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
#else
    return cudaMemset(dst, value, n);
#endif
}

// SAGUARO_FAST_LANE's save of an idle slot: on this thread, device_sync() waits only for the streams that can write
// that slot (set by a scope around the save; null: the whole device, as always)
inline cudaError_t (*&device_sync_override())(void*) {
    thread_local cudaError_t (*f)(void*) = nullptr;
    return f;
}
inline void*& device_sync_override_arg() {
    thread_local void* a = nullptr;
    return a;
}

// the whole device, whatever scope this thread is in (memory every conversation reads is given back)
inline cudaError_t device_sync_whole() {
    // off the serving thread: in the gap between two windows (else this would hold the capture lock for as long as a
    // window spins, and the serving thread, in want of that lock for its next graph, would never answer the window)
    int dev = 0;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) return e;
    const QuietDevice quiet(dev);
    if (!quiet.ok()) return cudaErrorNotReady;
    std::unique_lock<std::shared_mutex> lock(capture_mutex());
    return cudaDeviceSynchronize();
}

inline cudaError_t device_sync() {
    if (auto f = device_sync_override()) return f(device_sync_override_arg());
    return device_sync_whole();
}

}  // namespace strata::core
