// models/glimmer/glm_mem.cu - glm_mem.hpp on the CUDA runtime (hipcc through the compat header,
// LANGUAGE HIP): device memory, pinned host memory, synchronous copies.
#include "glimmer/glm_mem.hpp"

#include <cuda_runtime.h>

#include "saguaro/exec/device_api.hpp"

#include <stdexcept>
#include <string>

namespace glimmer::model {
namespace {

void ok(cudaError_t e, const char* what, size_t bytes = 0) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("glimmer model: ") + what + " (" + std::to_string(bytes) +
                                 " B): " + cudaGetErrorString(e));
}

}  // namespace

bool device_backend() { return true; }

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    ok(cudaMalloc(&p, bytes > 0 ? bytes : 1), "cudaMalloc", bytes);
    return p;
}
void dev_free(void* p) {
    if (p) cudaFree(p);
}
void dev_zero(void* p, size_t bytes) {
    if (bytes) ok(cudaMemset(p, 0, bytes), "cudaMemset", bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy h2d", bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy d2h", bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "cudaMemcpy d2d", bytes);
}
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows) {
    if (width && rows)
        ok(cudaMemcpy2D(dst, dpitch, src, spitch, width, rows, cudaMemcpyDefault), "cudaMemcpy2D d2d",
           width * rows);
}
void* pinned_alloc(size_t bytes) {
    void* p = nullptr;
    ok(cudaMallocHost(&p, bytes > 0 ? bytes : 1), "cudaMallocHost", bytes);
    return p;
}
void pinned_free(void* p) {
    if (p) cudaFreeHost(p);
}
void sync() { ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

void set_device(int dev) { ok(cudaSetDevice(dev), "cudaSetDevice", (size_t) dev); }
void sync_dev(int dev) {
    int cur = 0;
    ok(cudaGetDevice(&cur), "cudaGetDevice");
    ok(cudaSetDevice(dev), "cudaSetDevice", (size_t) dev);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    ok(cudaSetDevice(cur), "cudaSetDevice", (size_t) cur);
}

namespace {

// The family's device layer for GlmTpComm (the runtime's CudaDeviceApi's calls; the compat header maps
// them to HIP on a HIP build): peer copies on the default stream, portable pinned slots, stream syncs.
struct CardDeviceApi final : saguaro::exec::DeviceApi {
    bool can_access_peer(int a, int b) override {
        if (a == b) return true;
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, saguaro::exec::CopyKind kind,
             saguaro::exec::Stream s) override {
        cudaError_t e;
        switch (kind) {
            case saguaro::exec::CopyKind::HostToDevice:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) s);
                break;
            case saguaro::exec::CopyKind::DeviceToHost:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t) s);
                break;
            default:
                e = cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, (cudaStream_t) s);
                break;
        }
        return (int) e;
    }
    int host_pin(void** p, size_t bytes) override { return (int) cudaHostAlloc(p, bytes, cudaHostAllocPortable); }
    void host_unpin(void* p) override { cudaFreeHost(p); }
    void stream_sync(saguaro::exec::Stream s) override { cudaStreamSynchronize((cudaStream_t) s); }
};

}  // namespace

saguaro::exec::DeviceApi* device_api() {
    static CardDeviceApi api;
    return &api;
}

}  // namespace glimmer::model
