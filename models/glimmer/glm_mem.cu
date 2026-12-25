// models/glimmer/glm_mem.cu - glm_mem.hpp on the CUDA runtime (hipcc through the compat header,
// LANGUAGE HIP): device memory, pinned host memory, synchronous copies.
#include "glimmer/glm_mem.hpp"

#include <cuda_runtime.h>

#include "saguaro/exec/device_api.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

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

bool device_backend() {
    (void) maya::kernels::glm_mmvq_on();   // (asked at the bind, so its line is in the load's log)
    return true;
}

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

// ---- the route's backend half (glm_graphs.hpp): streams, capture / replay, the async copies ------------

bool graph_backend() { return true; }

int device_cc(int dev) {
    int maj = 0, mnr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return maj * 10 + mnr;
}

bool graphs_native() {
#if defined(MAYA_USE_HIP)
    return true;   // upstream's HIP backend carries graphs on by default; no pre-Volta class (the header)
#else
    return false;  // the CUDA build: the caller applies the Volta guard to device_cc's answer
#endif
}

void* stream_create() {
    cudaStream_t s = nullptr;
    // Blocking, not cudaStreamNonBlocking: the TP protocol's legacy-stream copies and the hand-off's
    // syncs order on these streams through the legacy stream's implicit sync (glm_mem.hpp's note) - a
    // non-blocking stream would take that ordering away from the protocol.
    ok(cudaStreamCreate(&s), "cudaStreamCreate");
    return (void*) s;
}
void stream_destroy(void* p) {
    if (p) cudaStreamDestroy((cudaStream_t) p);
}
void stream_sync(void* p) {
    ok(cudaStreamSynchronize((cudaStream_t) p), "cudaStreamSynchronize");
}

bool capture_begin(void* p) {
    return cudaStreamBeginCapture((cudaStream_t) p, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
}
bool capture_end(void* p, void** graph) {
    cudaGraph_t g = nullptr;
    const cudaError_t e = cudaStreamEndCapture((cudaStream_t) p, &g);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *graph = (void*) g;
    return true;
}
bool graph_instantiate(void* graph, void** exec) {
    cudaGraphExec_t e = nullptr;
    if (cudaGraphInstantiate(&e, (cudaGraph_t) graph, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *exec = (void*) e;
    return true;
}
bool graph_upload(void* exec, void* s) {
    if (cudaGraphUpload((cudaGraphExec_t) exec, (cudaStream_t) s) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
void graph_launch(void* exec, void* s) {
    ok(cudaGraphLaunch((cudaGraphExec_t) exec, (cudaStream_t) s), "cudaGraphLaunch");
}
void graph_destroy(void* graph) {
    if (graph) cudaGraphDestroy((cudaGraph_t) graph);
}
void graph_exec_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t) exec);
}

void h2d_async(void* dst, const void* src, size_t bytes, void* s) {
    if (bytes)
        ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) s), "cudaMemcpyAsync h2d", bytes);
}
void d2d_async(void* dst, const void* src, size_t bytes, void* s) {
    if (bytes)
        ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) s), "cudaMemcpyAsync d2d",
           bytes);
}
void d2d_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, void* s) {
    if (bytes)
        ok(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, (cudaStream_t) s), "cudaMemcpyPeerAsync", bytes);
}
void d2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void* s) {
    if (width && rows)
        ok(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, rows, cudaMemcpyDeviceToDevice, (cudaStream_t) s),
           "cudaMemcpy2DAsync d2d", width * rows);
}

}  // namespace glimmer::model
