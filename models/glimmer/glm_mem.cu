// models/glimmer/glm_mem.cu - glm_mem.hpp on the CUDA runtime (hipcc through the compat header,
// LANGUAGE HIP): device memory, pinned host memory, synchronous copies.
#include "glimmer/glm_mem.hpp"

#include <cuda_runtime.h>

#include "saguaro/exec/device_api.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::model {
namespace {

void ok(cudaError_t e, const char* what, size_t bytes = 0) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("glimmer model: ") + what + " (" + std::to_string(bytes) +
                                 " B): " + cudaGetErrorString(e));
}

// Every queued launch on the current card.  The Metal runtime's device sync waits for the null stream alone, so the
// family's own streams are waited for by name there.
#if defined(SAGUARO_GPU_METAL)
std::vector<cudaStream_t>& own_streams() {
    static std::vector<cudaStream_t> v;
    return v;
}
#endif
void wait_card() {
#if defined(SAGUARO_GPU_METAL)
    for (cudaStream_t s : own_streams()) ok(cudaStreamSynchronize(s), "cudaStreamSynchronize");
#endif
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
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
void sync() { wait_card(); }

void set_device(int dev) { ok(cudaSetDevice(dev), "cudaSetDevice", (size_t) dev); }
void sync_dev(int dev) {
    int cur = 0;
    ok(cudaGetDevice(&cur), "cudaGetDevice");
    ok(cudaSetDevice(dev), "cudaSetDevice", (size_t) dev);
    wait_card();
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

size_t kernel_room() {
#if defined(MAYA_USE_HIP)
    return 160u << 20;   // measured on an RX 9070 XT (ROCm 7.1): up to 154 MiB
#else
    return 48u << 20;   // measured on a T4
#endif
}
int device_cc(int dev) {
#if defined(MAYA_USE_HIP)
    // 0 takes the streams without a capture: on an RX 9070 XT (ROCm 7.1) a captured step was no faster (one row 27.3
    // against 27.4 tok/s) and a step of two or more rows did not capture.  SAGUARO_GLM_GRAPHS=2 still captures.
    (void) dev;
    return 0;
#else
    int maj = 0, mnr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return maj * 10 + mnr;
#endif
}

bool graphs_native() {
#if defined(SAGUARO_GPU_METAL)
    return true;
#else
    return false;  // CUDA: the caller applies the Volta guard to device_cc's answer; HIP: device_cc's note
#endif
}

void* stream_create(bool first) {
    cudaStream_t s = nullptr;
    // Blocking, not cudaStreamNonBlocking: the TP protocol's legacy-stream copies and the hand-off's
    // syncs order on these streams through the legacy stream's implicit sync (glm_mem.hpp's note) - a
    // non-blocking stream would take that ordering away from the protocol.
#if !defined(SAGUARO_GPU_METAL) && !defined(MAYA_USE_HIP)
    int low = 0, top = 0;
    if (first && cudaDeviceGetStreamPriorityRange(&low, &top) == cudaSuccess) {
        ok(cudaStreamCreateWithPriority(&s, 0, top), "cudaStreamCreateWithPriority");
        return (void*) s;
    }
#endif
    ok(cudaStreamCreate(&s), "cudaStreamCreate");
#if defined(SAGUARO_GPU_METAL)
    own_streams().push_back(s);
#endif
    return (void*) s;
}
void stream_destroy(void* p) {
#if defined(SAGUARO_GPU_METAL)
    std::erase(own_streams(), (cudaStream_t) p);
#endif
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
void events_destroy(std::vector<void*>& ev) {
    for (void* e : ev) cudaEventDestroy((cudaEvent_t) e);
    ev.clear();
}
void stream_after(int to_dev, void* to, int from_dev, void* from, std::vector<void*>& ev) {
    cudaEvent_t e = nullptr;
    set_device(from_dev);
    ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    ev.push_back((void*) e);
    ok(cudaEventRecord(e, (cudaStream_t) from), "cudaEventRecord");
    set_device(to_dev);
    ok(cudaStreamWaitEvent((cudaStream_t) to, e, 0), "cudaStreamWaitEvent");
}
void* event_create(int dev) {
    cudaEvent_t e = nullptr;
    set_device(dev);
    ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync), "cudaEventCreateWithFlags");
    return (void*) e;
}
void event_destroy(void* e) {
    if (e) cudaEventDestroy((cudaEvent_t) e);
}
void event_record(int dev, void* e, void* s) {
    set_device(dev);
    ok(cudaEventRecord((cudaEvent_t) e, (cudaStream_t) s), "cudaEventRecord");
}
void event_wait(int dev, void* s, void* e) {
    set_device(dev);
    ok(cudaStreamWaitEvent((cudaStream_t) s, (cudaEvent_t) e, 0), "cudaStreamWaitEvent");
}
bool event_done(void* e) { return cudaEventQuery((cudaEvent_t) e) != cudaErrorNotReady; }
void event_sync(void* e) { ok(cudaEventSynchronize((cudaEvent_t) e), "cudaEventSynchronize"); }
bool capture_begin_all(const std::vector<int>& devs, const std::vector<void*>& streams, std::vector<void*>& ev) {
#if defined(MAYA_USE_HIP)
    if (devs.size() > 1) return false;   // (HIP records one card's stream)
#endif
    set_device(devs[0]);
    if (cudaStreamBeginCapture((cudaStream_t) streams[0], cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    for (size_t i = 1; i < streams.size(); ++i) stream_after(devs[i], streams[i], devs[0], streams[0], ev);
    return true;
}
bool capture_end_all(const std::vector<int>& devs, const std::vector<void*>& streams, std::vector<void*>& ev,
                     void** graph) {
    try {
        for (size_t i = 1; i < streams.size(); ++i) stream_after(devs[0], streams[0], devs[i], streams[i], ev);
    } catch (const std::exception&) {
        void* g = nullptr;   // the capture still has to be closed
        if (capture_end(streams[0], &g)) graph_destroy(g);
        return false;
    }
    set_device(devs[0]);
    return capture_end(streams[0], graph);
}
void copy_cards_async(void* dst, const void* src, size_t bytes, void* s) {
    if (bytes) ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, (cudaStream_t) s), "cudaMemcpyAsync cards", bytes);
}
void d2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void* s) {
    if (width && rows)
        ok(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, rows, cudaMemcpyDeviceToDevice, (cudaStream_t) s),
           "cudaMemcpy2DAsync d2d", width * rows);
}

void d2h_async(void* dst, const void* src, size_t bytes, void* s) {
    if (bytes) ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t) s), "cudaMemcpyAsync d2h", bytes);
}
void h2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void* s) {
    if (width && rows)
        ok(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, rows, cudaMemcpyHostToDevice, (cudaStream_t) s),
           "cudaMemcpy2DAsync h2d", width * rows);
}

struct PreparedStage {
    void* exec = nullptr;
    std::vector<void*> ev;   // the capture's events live as long as its graph
};
PreparedStage* stage_prepare(const std::vector<int>& devs, const std::vector<void*>& streams, const StageBody& body) {
    auto* p = new PreparedStage;
    if (!capture_begin_all(devs, streams, p->ev)) {
        stage_destroy(p);
        return nullptr;
    }
    std::exception_ptr err;
    try {
        body(p->ev);
    } catch (...) {
        err = std::current_exception();   // the capture still has to be closed
    }
    void* graph = nullptr;
    const bool made = capture_end_all(devs, streams, p->ev, &graph) && !err && graph_instantiate(graph, &p->exec);
    if (graph) graph_destroy(graph);
    if (made) {
        graph_upload(p->exec, streams[0]);
        return p;
    }
    stage_destroy(p);
    if (err) std::rethrow_exception(err);
    return nullptr;
}
void stage_launch(PreparedStage* p, int front_dev, void* front_stream) {
    set_device(front_dev);
    graph_launch(p->exec, front_stream);
}
void stage_destroy(PreparedStage* p) {
    if (!p) return;
    graph_exec_destroy(p->exec);
    events_destroy(p->ev);
    delete p;
}

}  // namespace glimmer::model
