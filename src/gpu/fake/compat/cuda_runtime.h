#pragma once
// src/gpu/fake/compat/cuda_runtime.h - the CUDA RUNTIME names the engines' host files use, on the fake device.
//
// The Metal build's approach (engines/qfn/metal/include/metal_compat/cuda_runtime.h - "the CUDA runtime names the
// host files use, on Metal"), applied to the fake: this directory goes first on the include path, so the shared
// host sources - engines/qfn's expert_cache.cpp and vmm.cpp first, the admission and the give-way's segment
// machinery - compile UNCHANGED, and every name forwards to maya::gpu::fake (src/gpu/fake/gpu_fake.hpp), whose
// semantics are the CUDA ones.  The CUDA / HIP / Metal builds never see this file.
//
// Only the names the fake's consumers use are provided; a host file that uses another one fails to compile
// against the fake, which is the point (the metal_compat header's rule).
//
// p3-mem-thread-pregrow extended the consumers: the engine's host files (generate.cpp, layer.cpp,
// session.cpp) join them so they can be COMPILE-CHECKED cpu-only (-fsyntax-only) in a tree with no GPU
// toolkit - item 3 moves the growth's memory work onto the mem worker thread at those call sites, and a
// rewiring nobody can compile is a rewiring nobody can stand behind.  The names those files use beyond
// the fake's own consumers are provided below, mirroring the metal_compat header's numbering and shapes
// (engines/qfn/metal/include/metal_compat/cuda_runtime.h - this header's cited model); where the fake
// models nothing (a graph replay, a peer path, a PCI topology, a pitched copy, a pointer's owner) the
// answer is inert and says so per name.  The CUDA / HIP / Metal builds never see this file.

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "cuda.h"   // the driver's types the entry-point query's result enum lives with here
#include "gpu_fake.hpp"

// The runtime version the engine's #if CUDART_VERSION reads: 12.5+ took the versioned entry-point query, and
// cuda_compat.cpp answers both spellings.
#define CUDART_VERSION 12060

namespace maya_gpu_fake_compat {
inline constexpr ::maya::gpu::fake::Error bad() { return ::maya::gpu::fake::kErrorInvalidValue; }
}  // namespace maya_gpu_fake_compat

// ---- types and constants
using cudaError_t = ::maya::gpu::fake::Error;
using cudaStream_t = ::maya::gpu::fake::Stream;
using cudaEvent_t = ::maya::gpu::fake::Event;
using cudaGraph_t = ::maya::gpu::fake::Graph;
inline constexpr cudaError_t cudaSuccess = ::maya::gpu::fake::kSuccess;
inline constexpr cudaError_t cudaErrorInvalidValue = ::maya::gpu::fake::kErrorInvalidValue;
inline constexpr cudaError_t cudaErrorMemoryAllocation = ::maya::gpu::fake::kErrorMemoryAllocation;
inline constexpr cudaError_t cudaErrorNotReady = ::maya::gpu::fake::kErrorNotReady;
inline constexpr cudaError_t cudaErrorUnknown = 999;
inline constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = 704;   // (CUDA's value; the fake enables no peer paths - see below)

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};

// The device attributes the engines' memory code reads (the Metal compat's numbering: cudaDevAttrIntegrated is 18).
// The p3-mem-thread-pregrow additions carry the same Metal numbers (ClockRate 13, MultiProcessorCount 16,
// ComputeCapability 75/76, CanUseHostPointerForRegisteredMem 91); the fake answers 18 and 91 (below), and
// the rest through device_get_attribute's unsupported path - the fake models no clock, no SM count and no
// compute capability, and an unsupported answer is the honest one (the Metal compat answers the capability
// pair the same way: "no answer here").
enum cudaDeviceAttr {
    cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrCanUseHostPointerForRegisteredMem = 91,
};

inline constexpr unsigned cudaHostAllocDefault = 0;
inline constexpr unsigned cudaHostAllocPortable = 1;
inline constexpr unsigned cudaHostAllocMapped = 2;
inline constexpr unsigned cudaHostAllocWriteCombined = 4;
inline constexpr unsigned cudaHostRegisterDefault = 0;   // (MU-4: the mem:: backend - runtime/mem/src/backend_cuda.cpp, compiled against this shim on the fake - registers with the default flags)
inline constexpr unsigned cudaHostRegisterPortable = 1;
inline constexpr unsigned cudaHostRegisterMapped = 2;
inline constexpr unsigned cudaHostRegisterReadOnly = 8;
inline constexpr unsigned cudaEventDefault = 0;
inline constexpr unsigned cudaEventBlockingSync = 1;
inline constexpr unsigned cudaEventDisableTiming = 2;
inline constexpr unsigned cudaStreamDefault = 0;
inline constexpr unsigned cudaStreamNonBlocking = 1;

// ---- errors, devices
inline cudaError_t cudaGetLastError() { return ::maya::gpu::fake::last_error(); }
inline const char* cudaGetErrorString(cudaError_t e) { return ::maya::gpu::fake::error_string(e); }
inline cudaError_t cudaGetDevice(int* d) { return ::maya::gpu::fake::get_device(d); }
inline cudaError_t cudaSetDevice(int d) { return ::maya::gpu::fake::set_device(d); }
inline cudaError_t cudaGetDeviceCount(int* n) { return ::maya::gpu::fake::get_device_count(n); }
inline cudaError_t cudaDeviceSynchronize() { return ::maya::gpu::fake::device_synchronize(); }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { return ::maya::gpu::fake::mem_get_info(f, t); }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int d) {
    // The fake's host memory IS the device's (host_get_device_pointer aliases host to device, unified as
    // the Mac's): a registered page's GPU address is its host address, so the attribute answers 1 here
    // (the Metal compat answers 0 - its registered pages carry a separate gpuAddress; its model differs).
    if (a == cudaDevAttrCanUseHostPointerForRegisteredMem) {
        if (v == nullptr) return maya_gpu_fake_compat::bad();
        *v = 1;
        return cudaSuccess;
    }
    return ::maya::gpu::fake::device_get_attribute(a, v, d);
}

// ---- memory and copies
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    return ::maya::gpu::fake::malloc_device((void**) (void*) p, n);
}
inline cudaError_t cudaFree(void* p) { return ::maya::gpu::fake::free_device(p); }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { return ::maya::gpu::fake::memset_device(p, v, n); }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s = nullptr) {
    (void) s;   // immediate streams
    return ::maya::gpu::fake::memset_device(p, v, n);
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
    return ::maya::gpu::fake::memcpy_sync(d, s, n, k);
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = nullptr) {
    (void) st;   // immediate streams
    return ::maya::gpu::fake::memcpy_sync(d, s, n, k);
}
template <class T> inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned) {
    return ::maya::gpu::fake::host_alloc((void**) (void*) p, n);
}
template <class T> inline cudaError_t cudaMallocHost(T** p, size_t n) {
    return ::maya::gpu::fake::host_alloc((void**) (void*) p, n);
}
inline cudaError_t cudaFreeHost(void* p) { return ::maya::gpu::fake::free_host(p); }
inline cudaError_t cudaHostRegister(void* p, size_t n, unsigned) { return ::maya::gpu::fake::host_register(p, n); }
inline cudaError_t cudaHostUnregister(void* p) { return ::maya::gpu::fake::host_unregister(p); }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) {
    return ::maya::gpu::fake::host_get_device_pointer(d, h);
}

// ---- streams, events (immediate: every wait is already done)
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return ::maya::gpu::fake::stream_create(s); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned f) {
    return ::maya::gpu::fake::stream_create(s, f);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { return ::maya::gpu::fake::stream_destroy(s); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return ::maya::gpu::fake::stream_synchronize(s); }
inline cudaError_t cudaStreamQuery(cudaStream_t s) { return ::maya::gpu::fake::stream_query(s); }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return ::maya::gpu::fake::event_create(e); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned f) {
    return ::maya::gpu::fake::event_create(e, f);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return ::maya::gpu::fake::event_destroy(e); }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    return ::maya::gpu::fake::event_record(e, s);
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return ::maya::gpu::fake::event_query(e); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { return ::maya::gpu::fake::event_synchronize(e); }

// ---- graph capture (the fake records nothing; the capture_lock's discipline runs unchanged)
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode m) {
    return ::maya::gpu::fake::stream_begin_capture(s, m);
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    return ::maya::gpu::fake::stream_end_capture(s, g);
}

// ---- the driver's entry-point query (cuda_compat.cpp): the engine's VMM code resolves cuMem* through these
cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** func, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* status);
cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** func, int cudaVersion,
                                             unsigned long long flags, cudaDriverEntryPointQueryResult* status);

// ---- the engine host files' names (p3-mem-thread-pregrow's CPU-only compile check)
//
// generate.cpp / layer.cpp / session.cpp read these; the fake's own consumers (expert_cache.cpp, vmm.cpp,
// the segment machinery) never do.  Shapes and numbers mirror the metal_compat header; the fake's answers
// forward to maya::gpu::fake where the fake models the thing, and are inert - documented per name - where
// it models nothing.  No fake test links the engine's TUs, so no fake test's behaviour can change here.

using cudaGraphExec_t = ::maya::gpu::fake::GraphExec;   // (gpu_fake.hpp: the fake's opaque exec handle - it replays nothing)
using cudaGraphNode_t = void*;
using cudaHostFn_t = void (*)(void*);

// The device properties the engine's host files read (the metal_compat's DeviceProp's shape, plus the two
// fields its HIP-guarded blocks read - integrated, maxThreadsPerMultiProcessor - so the compile check holds
// under any flag combination).
struct cudaDeviceProp {
    char name[256] = {};
    char gcnArchName[256] = {};
    int major = 0, minor = 0, warpSize = 32, multiProcessorCount = 0;
    int maxThreadsPerMultiProcessor = 0;
    int integrated = 0;
    size_t totalGlobalMem = 0;
};

// Where a pointer lives (the conversation park's threaded copy and the YaRN re-rotation ask; the metal_compat's shape).
enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3,
};
struct cudaPointerAttributes {
    cudaMemoryType type = cudaMemoryTypeUnregistered;
    int device = -1;
    void* devicePointer = nullptr;
    void* hostPointer = nullptr;
};

// Errors and version: the fake's error state is a plain thread-local read for get and peek alike (its
// consumers never depend on the clearing), and it has no separate error name (as Metal's has none).
inline cudaError_t cudaPeekAtLastError() { return ::maya::gpu::fake::last_error(); }
inline const char* cudaGetErrorName(cudaError_t e) { return ::maya::gpu::fake::error_string(e); }
inline cudaError_t cudaRuntimeGetVersion(int* v) {
    if (v == nullptr) return maya_gpu_fake_compat::bad();
    *v = CUDART_VERSION;
    return cudaSuccess;
}

// Device properties: the fake answers the shape it models - its configured VRAM and integrated flag - and
// fixed placeholders for the rest (a fake GPU has no architecture: an empty gcnArchName reads as "not an
// AMD card", the capability pair as 0.0, the counts as 0; no fake consumer reads any of it).
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    if (p == nullptr) return maya_gpu_fake_compat::bad();
    int n = 0;
    const cudaError_t e = ::maya::gpu::fake::get_device_count(&n);
    if (e != cudaSuccess) return e;
    if (d < 0 || d >= n) return cudaErrorInvalidValue;
    *p = cudaDeviceProp{};
    std::snprintf(p->name, sizeof p->name, "saguaro fake GPU %d", d);
    const ::maya::gpu::fake::Config& cfg = ::maya::gpu::fake::config();
    p->totalGlobalMem = cfg.vram_bytes;
    p->integrated = cfg.integrated ? 1 : 0;
    return cudaSuccess;
}

// Peer paths and PCI topology: the fake models neither.  CanAccessPeer answers 0 (every pair is one fake
// pool with no P2P path), EnablePeerAccess refuses rather than pretending, and the bus id refuses - the
// metal_compat's answer for the same absence, and its comment: callers keep their "-" / no-NUMA fallback.
inline cudaError_t cudaDeviceCanAccessPeer(int* v, int, int) {
    if (v == nullptr) return maya_gpu_fake_compat::bad();
    *v = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaErrorUnknown; }
inline cudaError_t cudaDeviceGetPCIBusId(char*, int, int) { return maya_gpu_fake_compat::bad(); }

// Pointer ownership: the fake classifies no pointers (its allocator's ranges are not exposed as a query),
// so it answers unsupported and the callers keep their fallback (layer.cpp's dev_of reads -1).
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a, const void*) {
    if (a == nullptr) return maya_gpu_fake_compat::bad();
    *a = cudaPointerAttributes{};
    return maya_gpu_fake_compat::bad();
}

// Pitched copies: the fake models no pitches, so a 2-D copy is refused rather than guessed - layer.cpp's
// call checks the answer and takes its error path, and no fake consumer reaches it.
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind,
                                     cudaStream_t = nullptr) {
    return maya_gpu_fake_compat::bad();
}

// Streams and events are immediate (the section above's own words: every wait is already done), so waiting
// on an event forwards to the fake's stream_wait_event (which answers at once), a host function runs now on
// the calling thread (the fake has no callback thread; generate.cpp's warm-up passes an empty lambda), and
// two immediately-completed events have no elapsed time between them: 0 is what immediate completion
// measures.
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned f = 0) {
    return ::maya::gpu::fake::stream_wait_event(s, e, f);
}
inline cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t fn, void* ud) {
    if (fn != nullptr) fn(ud);
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
    if (ms == nullptr) return maya_gpu_fake_compat::bad();
    *ms = 0.0f;
    return cudaSuccess;
}

// Graph execution: the fake records nothing and replays nothing (stream_end_capture's own comment), so an
// instantiated exec is the captured graph's opaque handle re-typed, a launch or upload is accepted and does
// nothing, and the destroys free nothing - the fake's capture handles are leaked by design, as they already
// are (stream_end_capture news an int(0) that nothing frees today).
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t g, unsigned long long = 0) {
    if (x == nullptr) return maya_gpu_fake_compat::bad();
    *x = (cudaGraphExec_t) g;
    return cudaSuccess;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
