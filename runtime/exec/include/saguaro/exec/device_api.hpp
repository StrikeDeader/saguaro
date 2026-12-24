// runtime/exec/include/saguaro/exec/device_api.hpp - the device layer the Comm implementations call
// (PLAN-migration P9 item 2's "cudaMemcpyPeerAsync/hipMemcpyPeerAsync where cudaDeviceCanAccessPeer says
// yes, host bounce through pinned staging otherwise").  A vtable, so the CPU test's fake device layer
// records every call (comm_test.cpp) and the real layers below are the only code that touches a toolkit:
//
//   SAGUARO_EXEC_CUDA -> <cuda_runtime.h>: cudaMemcpyPeerAsync, cudaDeviceCanAccessPeer, cudaMemcpyAsync,
//                        cudaHostAlloc / cudaFreeHost (the pinned staging), cudaStreamSynchronize;
//   SAGUARO_EXEC_HIP  -> <hip/hip_runtime.h>: the hip* names for the same five (hipMemcpyPeerAsync and
//                        friends - include/saguaro/hip_compat maps the cuda spellings for the tree's shared
//                        sources; this library spells HIP's own, so it needs no compat header).
//
// Neither flag (a CPU-only build): device_api() returns nullptr and the interface, the per-pair pick and
// the bounce path's chunking (comm_impl.hpp) compile and test with no toolkit at all.  The flags are the
// plan's "behind their build flags"; nothing here reads a device at configure time.
//
// Peer access is the probe's to enable: the figures that fill LinkFacts (facts.hpp) come from a load-time
// probe that enables peer access and times the copy (src/kernels/peer_probe.cu's ladder is the measured
// shape; peer_experts.cpp enables it at load today), so a Comm built from those facts finds the pair
// ready.  Errors are the toolkit's own codes as ints - the vtable stays header-only and CUDA/HIP-free.
#pragma once

#include <cstddef>

#include "saguaro/exec/comm.hpp"

// The toolkit headers at global scope (a namespace-scoped <cuda_runtime.h> drags every cuda name into
// saguaro::exec and breaks the toolkit's own ::cudaLaunchKernel forwarders).
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
#include <cuda_runtime.h>
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
#include <hip/hip_runtime.h>
#endif

namespace saguaro::exec {

/// The copy's direction (the cudaMemcpyKind the device layer maps).
enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice };

/// The device layer: the five operations the Comms need, and nothing else.
struct DeviceApi {
    virtual ~DeviceApi() = default;

    /// cudaDeviceCanAccessPeer / hipDeviceCanAccessPeer: the pair can copy straight between cards.
    virtual bool can_access_peer(int a, int b) = 0;

    /// Copy `bytes`: dst on `dst_dev`, src on `src_dev`, on `s`.  CopyKind::DeviceToDevice is the peer
    /// copy (cudaMemcpyPeerAsync / hipMemcpyPeerAsync) - the two buffers live in the unified address
    /// space peer access gives (the same pointer serves both cards, as peer_experts.cpp's copies do).
    /// 0 on success, the toolkit's error code otherwise.
    virtual int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind,
                     Stream s) = 0;

    /// Pinned host staging (cudaHostAlloc / hipHostMalloc): the bounce path's ring slots.
    virtual int host_pin(void** p, size_t bytes) = 0;
    virtual void host_unpin(void* p) = 0;

    /// Wait for `s`'s queued copies (the fake's immediate streams make it a no-op, as gpu::fake's are).
    virtual void stream_sync(Stream s) = 0;
};

// ---- the CUDA layer (SAGUARO_EXEC_CUDA, never in a HIP build) ----------------------------------------------

#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)

namespace detail {

struct CudaDeviceApi final : DeviceApi {
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        cudaError_t e;
        switch (kind) {
            case CopyKind::HostToDevice:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(s));
                break;
            case CopyKind::DeviceToHost:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(s));
                break;
            case CopyKind::DeviceToDevice:
                e = cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, static_cast<cudaStream_t>(s));
                break;
        }
        return static_cast<int>(e);
    }
    int host_pin(void** p, size_t bytes) override {
        return static_cast<int>(cudaHostAlloc(p, bytes, cudaHostAllocPortable));
    }
    void host_unpin(void* p) override { cudaFreeHost(p); }
    void stream_sync(Stream s) override { cudaStreamSynchronize(static_cast<cudaStream_t>(s)); }
};

}  // namespace detail

/// The CUDA device layer (the header's flag note; compile-only until a card runs it).
inline DeviceApi& cuda_device_api() {
    static detail::CudaDeviceApi kApi;
    return kApi;
}

#endif  // SAGUARO_EXEC_CUDA

// ---- the HIP layer (SAGUARO_EXEC_HIP, or the tree's own MAYA_USE_HIP) ---------------------------------------

#if (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)

namespace detail {

struct HipDeviceApi final : DeviceApi {
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return hipDeviceCanAccessPeer(&can, a, b) == hipSuccess && can != 0;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        hipError_t e;
        switch (kind) {
            case CopyKind::HostToDevice:
                e = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(s));
                break;
            case CopyKind::DeviceToHost:
                e = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(s));
                break;
            case CopyKind::DeviceToDevice:
                e = hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, static_cast<hipStream_t>(s));
                break;
        }
        return static_cast<int>(e);
    }
    int host_pin(void** p, size_t bytes) override {
        return static_cast<int>(hipHostMalloc(p, bytes, hipHostMallocPortable));
    }
    void host_unpin(void* p) override { hipHostFree(p); }
    void stream_sync(Stream s) override { hipStreamSynchronize(static_cast<hipStream_t>(s)); }
};

}  // namespace detail

/// The HIP device layer (mortar's 9070 XT builds it; Comm is a no-op there - one card, ARCH 6).
inline DeviceApi& hip_device_api() {
    static detail::HipDeviceApi kApi;
    return kApi;
}

#endif  // SAGUARO_EXEC_HIP || MAYA_USE_HIP

// ---- the pick ---------------------------------------------------------------------------------------------

/// The build's device layer: cuda_device_api() under SAGUARO_EXEC_CUDA, hip_device_api() under
/// SAGUARO_EXEC_HIP / MAYA_USE_HIP, nullptr in a CPU-only build (neither flag - the tests run there).
inline DeviceApi* device_api() {
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
    return &cuda_device_api();
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
    return &hip_device_api();
#else
    return nullptr;
#endif
}

}  // namespace saguaro::exec