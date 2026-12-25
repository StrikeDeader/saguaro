// models/nemochonk/model/nc_graph.cpp - the decode step's graph capture (nc_graph.hpp): the cache's logic is
// backend-independent (it is what gpu::fake's test exercises); the capturing is the backend's.  Under a GPU build
// the same cudaGraph* names run on CUDA and on HIP through include/saguaro/hip_compat (the tree's single-source rule:
// nc_dev.cpp's memory seat is written the same way).  The QFN reference for the capture discipline is
// engines/qfn/src/core/graph.cpp (CapturedGraph::begin / end / launch / reset, GraphRegistry::record); the
// invalidation the placement's changes call is PLAN-nc-speed-graphs step 3 (EP on/off, give_way / take_back).
#include "nemochonk/model/nc_graph.hpp"

#include "nemochonk/model/nc_dev.hpp"

#include <string>
#include <utility>

#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
#include <cuda_runtime.h>
#endif

namespace nemochonk::model::graph {
namespace {

// A captured graph's device bytes, estimated from its node count.  The driver exposes no per-exec byte figure and
// the step allocates nothing inside a capture (the kernels' scratch is reserved at bind, nc_ops.hpp:39-52), so a
// graph's own device memory is its instantiated launch records - small, and this estimate is the cache's byte cap's
// input only.  The manager's card A/B measures the real figure (REPORT-nc-speed-graphs.md); the cap is a safety
// net, the count cap (max_graphs) the practical bound.
constexpr size_t kGraphBytePerNode = 2048;

#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
inline const char* errstr(cudaError_t e) { return cudaGetErrorString(e); }
#endif

}  // namespace

std::string StepKey::str() const {
    return "rows=" + std::to_string(rows) + " width=" + std::to_string(width) + " ep=" + (ep ? "1" : "0") +
           " split=" + (split ? "1" : "0") + " gdp_fused=" + (gdp_fused ? "1" : "0") +
           " gdp_replay=" + (gdp_replay ? "1" : "0");
}

// ---- StepGraph -------------------------------------------------------------------------------------------

StepGraph::StepGraph(StepGraph&& o) noexcept
    : graph_(o.graph_), exec_(o.exec_), nodes_(o.nodes_), bytes_(o.bytes_) {
    o.graph_ = nullptr, o.exec_ = nullptr, o.nodes_ = 0, o.bytes_ = 0;
}
StepGraph& StepGraph::operator=(StepGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_, exec_ = o.exec_, nodes_ = o.nodes_, bytes_ = o.bytes_;
        o.graph_ = nullptr, o.exec_ = nullptr, o.nodes_ = 0, o.bytes_ = 0;
    }
    return *this;
}

void StepGraph::reset() {
#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
    // ORDER MATTERS (QFN's graph.cpp:37-46): destroying an exec blocks until its launch has completed, so the
    // exec goes before the graph.
    if (exec_) { cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec_)); exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(graph_)); graph_ = nullptr; }
#endif
    nodes_ = 0, bytes_ = 0;
}

#if NEMOCHONK_MODEL_FAKE
// gpu::fake: the capture primitives record nothing and replay nothing (src/gpu/fake/gpu_fake.cpp:576-588), so the
// fake backend's begin / launch are no-ops that succeed - the cache's logic (the key, the caps, the invalidation,
// the counters) is what tests/graph_fake_test.cpp exercises, not the capturing.
bool StepGraph::begin(void*, const std::function<void()>& body, std::string&) {
    body();   // the fake's device ops are host ops: running the body is the whole "capture"
    nodes_ = 1;
    bytes_ = kGraphBytePerNode;
    exec_ = reinterpret_cast<void*>(0x1);   // a marker: recorded
    return true;
}
bool StepGraph::launch(void*, std::string&) const {
    return exec_ != nullptr;
}
#elif NEMOCHONK_MODEL_GPU
bool StepGraph::begin(void* stream, const std::function<void()>& body, std::string& err) {
    if (exec_ || graph_) { err = "begin: this StepGraph is already recorded"; return false; }
    cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : nullptr;
    cudaStream_t own = nullptr;
    if (!s) {   // a capture needs a non-legacy stream: one of ours for the capture (the body must launch into it)
        if (cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreateWithFlags";
            return false;
        }
        s = own;
    }
    cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        if (own) cudaStreamDestroy(own);
        err = std::string("cudaStreamBeginCapture: ") + errstr(e);
        return false;
    }
    body();   // the caller launches into the captured stream (the card's stream, or the per-thread default)
    const cudaError_t body_err = cudaGetLastError();
    if (body_err != cudaSuccess) {   // an error left on the stream would make EndCapture succeed with a broken graph
        cudaGraph_t junk = nullptr;
        cudaStreamEndCapture(s, &junk);
        if (junk) cudaGraphDestroy(junk);
        if (own) cudaStreamDestroy(own);
        err = "the capture body left a CUDA error";
        return false;
    }
    cudaGraph_t g = nullptr;
    e = cudaStreamEndCapture(s, &g);
    if (e != cudaSuccess) {
        if (own) cudaStreamDestroy(own);
        err = std::string("cudaStreamEndCapture: ") + errstr(e);
        return false;
    }
    if (own) cudaStreamDestroy(own);   // the graph is complete; the capture stream is no longer needed
    nodes_ = 0;
    e = cudaGraphGetNodes(g, nullptr, &nodes_);
    if (e != cudaSuccess) {
        err = std::string("cudaGraphGetNodes: ") + errstr(e);
        cudaGraphDestroy(g);
        return false;
    }
    // A capture that recorded NOTHING is a wiring mistake (QFN's graph.cpp:62-64): a graph that replays nothing
    // produces no error and no output - the silent kind this project keeps paying for.
    if (nodes_ == 0) {
        err = "end: the capture recorded ZERO nodes - the body launched into no captured stream";
        cudaGraphDestroy(g);
        return false;
    }
    cudaGraphExec_t ex = nullptr;
    e = cudaGraphInstantiate(&ex, g, 0);
    cudaGraphDestroy(g);
    if (e != cudaSuccess) {
        err = std::string("cudaGraphInstantiate: ") + errstr(e);
        return false;
    }
    graph_ = nullptr;   // the graph itself is not kept after instantiate (QFN keeps it; the exec is what replays)
    exec_ = ex;
    bytes_ = nodes_ * kGraphBytePerNode;
    return true;
}
bool StepGraph::launch(void* stream, std::string& err) const {
    if (!exec_) { err = "launch: not recorded"; return false; }
    cudaStream_t s = stream ? static_cast<cudaStream_t>(stream) : nullptr;
    const cudaError_t e = cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec_), s);
    if (e != cudaSuccess) {
        err = std::string("cudaGraphLaunch: ") + errstr(e);
        return false;
    }
    return true;
}
#else
// The CPU build: no graph backend.  run() is never reached there (can_capture() checks supported(), which is
// false), but a direct call is answered, not silently dropped.
bool StepGraph::begin(void*, const std::function<void()>&, std::string& err) {
    err = "the CPU build has no graph backend";
    return false;
}
bool StepGraph::launch(void*, std::string& err) const {
    err = "the CPU build has no graph backend";
    return false;
}
#endif

// ---- GraphCache ------------------------------------------------------------------------------------------

GraphCache::GraphCache() : GraphCache(Options{}) {}

GraphCache::GraphCache(Options o) : o_(o) {
#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
    int major = 0, minor = 0;
    compute_capability(dev::current_device(), &major, &minor);
    supported_ = major >= 0 && !(major == 6 && minor == 1);   // not sm_61 (the P40)
#else
    supported_ = false;   // the CPU build and gpu::fake: no graph backend (the fake replays nothing)
#endif
}

GraphCache::~GraphCache() = default;

void GraphCache::invalidate() {
    graphs_.clear();
    bytes_ = 0;
    ++invalidations_;
}

void GraphCache::evict_to_cap() {
    // over the count cap, or the byte cap: drop the least recently inserted until both hold (the graph just
    // captured carries the highest seq, so it is the last to go)
    while (!graphs_.empty() && (graphs_.size() > o_.max_graphs || bytes_ > o_.max_bytes)) {
        auto oldest = graphs_.begin();
        for (auto it = graphs_.begin(); it != graphs_.end(); ++it)
            if (it->second.seq < oldest->second.seq) oldest = it;
        bytes_ -= oldest->second.g.bytes();
        graphs_.erase(oldest);
        ++evictions_;
    }
}

bool GraphCache::run(const StepKey& key, void* stream, const std::function<void()>& body, std::string& err) {
    auto it = graphs_.find(key);
    if (it != graphs_.end()) {   // a hit: replay (the point of a registry - QFN's graph.cpp:107)
        if (!it->second.g.launch(stream, err)) return false;
        ++replays_;
        return true;
    }
    StepGraph g;
    if (!g.begin(stream, body, err)) return false;   // the caller runs the step eagerly
    const size_t nb = g.bytes();
    graphs_.emplace(key, Entry{std::move(g), seq_++});
    bytes_ += nb;
    ++captures_;
    evict_to_cap();
    auto sit = graphs_.find(key);
    if (sit == graphs_.end()) {   // the cap took the graph straight back (max_graphs == 0): the caller goes eager
        err = "the graph cache holds no graphs (max_graphs == 0)";
        return false;
    }
    if (!sit->second.g.launch(stream, err)) return false;   // replay what we just captured, so the work runs now
    ++replays_;
    return true;
}

// ---- the card's capability ------------------------------------------------------------------------------

#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
void compute_capability(int dev, int* major, int* minor) {
    *major = *minor = -1;
    if (dev < 0) dev = 0;
    int ma = 0, mi = 0;
    if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    *major = ma, *minor = mi;
}
bool graphs_supported(int dev) {
    int major = 0, minor = 0;
    compute_capability(dev, &major, &minor);
    if (major < 0) return false;
    return !(major == 6 && minor == 1);   // sm_61 (the P40): graphs are not taken there (upstream, ggml-cuda.cu:4408)
}
#else
void compute_capability(int, int* major, int* minor) { *major = *minor = -1; }
bool graphs_supported(int) { return false; }
#endif

}  // namespace nemochonk::model::graph