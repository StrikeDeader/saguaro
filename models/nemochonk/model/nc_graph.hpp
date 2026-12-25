// models/nemochonk/model/nc_graph.hpp - the decode step's CUDA / HIP graph capture (PLAN-nc-speed-graphs R1, the
// tree's port of QFN's decode graph capture and of upstream's ggml-cuda graph machinery).  One decode step is ~1603
// dependent launches (ref/NEXT-nc-speed.md); replaying it as one graph removes the launch latency and the
// inter-kernel bubbles (ref/UPSTREAM-nemochonk.md R1).  This header is the mechanism: the key a graph is captured
// under, the cache that holds the captured graphs under a cap, the invalidation the placement's changes call, and
// the backend that does the capturing.  The QFN reference is engines/qfn/src/core/graph.cpp (CapturedGraph's
// begin / end / launch / reset and GraphRegistry::record's "already recorded: the point of a registry") and the
// per-layout cache in engines/qfn/src/program/generate.cpp; the upstream second source is the ggml-cuda.cu graph
// key (first node), the property diff and the warmup (ref/UPSTREAM-nemochonk.md R1).  Like QFN, a key change
// re-captures (the tree carries no cudaGraphExecUpdate anywhere: grep finds none under engines/, src/, models/),
// so this port re-captures too rather than diffing node properties.
//
// The capture is opt-in per step: NcModel::can_capture() decides whether a given step is pure device work today
// (the DSA layer's n0 / position is still a host launch parameter and the A_SCORE width grows with the context, so
// the whole step is not capturable yet - see REPORT-nc-speed-graphs.md).  The cache, the key, the caps and the
// invalidation are the parts that are backend-independent and are tested on gpu::fake (tests/graph_fake_test.cpp);
// the capturing itself runs under CUDA and HIP (the same cudaGraph* names, HIP through include/saguaro/hip_compat).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>

namespace nemochonk::model::graph {

// The shape a captured graph is keyed by (PLAN-nc-speed-graphs step 1: "keyed by (rows, ep on/off, split on/off)";
// speed-int-141's graph-key audit adds the two GDP switches the newer code put on the captured path).
// `rows` is the step's token count T (rows x width) - what the kernels' launch shapes are planned for; `width` is
// the step's tokens per row (1: a decode step; > 1: the verify window, whose state indexing and GDP window path
// differ, so it is part of the shape even at the same T); `ep` and `split` are the placement's two switches - a
// change to either changes which kernels run (expert parallel's far-card tables; the pair split's column-parallel
// projections); `gdp_fused` and `gdp_replay` are the decode chain's two - the fused prep/step
// (NEMOCHONK_GDP_FUSED) and the verify window's replay-rollback arm (NEMOCHONK_GDP_ROLLBACK) - each swaps the
// plain chain's launches for different ones, so a change to any of the four forces a re-capture (a key that misses
// one replays the wrong chain and gives wrong text).  QFN's registry keys by (layer type, n_tokens) the same way
// (engines/qfn/src/core/graph.cpp:105-107); this is that pattern over the decode step's shape.
struct StepKey {
    int64_t rows = 0;    // T: the tokens the step's kernels process
    int width = 1;       // tokens per row (1: decode; > 1: the verify window)
    bool ep = false;     // expert parallel on for the step's pairs
    bool split = false;  // the pair split on
    bool gdp_fused = false;   // the fused decode chain on (NEMOCHONK_GDP_FUSED)
    bool gdp_replay = false;  // the verify window's replay-rollback arm on (NEMOCHONK_GDP_ROLLBACK)
    bool operator<(const StepKey& o) const {
        if (rows != o.rows) return rows < o.rows;
        if (width != o.width) return width < o.width;
        if (ep != o.ep) return ep < o.ep;
        if (split != o.split) return split < o.split;
        if (gdp_fused != o.gdp_fused) return gdp_fused < o.gdp_fused;
        return gdp_replay < o.gdp_replay;
    }
    bool operator==(const StepKey& o) const {
        return rows == o.rows && width == o.width && ep == o.ep && split == o.split && gdp_fused == o.gdp_fused &&
               gdp_replay == o.gdp_replay;
    }
    std::string str() const;
};

// One captured graph and its bookkeeping.  The handles are the backend's (a cudaGraph_t / cudaGraphExec_t under
// CUDA / HIP, an opaque marker under gpu::fake).  `bytes` is the device memory the instantiated exec holds, booked
// against the cache's byte cap (the plan's "count + bytes"); the real backend estimates it from the node count
// (the driver exposes no per-exec byte figure - the manager's card A/B measures the real figure, REPORT).
class StepGraph {
public:
    StepGraph() = default;
    ~StepGraph() { reset(); }
    StepGraph(const StepGraph&) = delete;
    StepGraph& operator=(const StepGraph&) = delete;
    StepGraph(StepGraph&& o) noexcept;
    StepGraph& operator=(StepGraph&& o) noexcept;

    // Record on `stream`: begin the capture, run `body` (it launches into the captured stream), end and
    // instantiate.  A capture that records nothing, or leaves an error on the stream, is refused (QFN's
    // graph.cpp:62-64 - "a graph that replays nothing produces no error and no output").  Returns false and sets
    // `err`; the caller then runs the step eagerly.
    bool begin(void* stream, const std::function<void()>& body, std::string& err);
    // Replay the recorded work on `stream`.  Returns false and sets `err` if not recorded.
    bool launch(void* stream, std::string& err) const;
    void reset();

    bool recorded() const { return exec_ != nullptr; }
    size_t nodes() const { return nodes_; }
    size_t bytes() const { return bytes_; }

private:
    friend class GraphCache;
    void* graph_ = nullptr;   // cudaGraph_t
    void* exec_ = nullptr;    // cudaGraphExec_t
    size_t nodes_ = 0;
    size_t bytes_ = 0;
};

// The cache: the captured graphs under their keys, a cap on the count and on the device bytes they hold, a
// re-capture on a key change, and the invalidation the placement's changes call.  The logic here is
// backend-independent (it is what gpu::fake's test exercises); the capturing is the backend's.
class GraphCache {
public:
    struct Options {
        size_t max_graphs = 8;            // the cap on cached graphs (count)
        size_t max_bytes = 96ull << 20;   // the cap on the device bytes they hold (booked in the plan's scratch)
    };

    // The default ctor is out-of-line (nc_graph.cpp): Options' default member initializers cannot seed an
    // in-class default argument (GCC: "default member initializer required before the end of its enclosing
    // class"), so GraphCache() delegates to GraphCache(Options{}) after the class is complete.
    explicit GraphCache(Options o);
    GraphCache();
    ~GraphCache();
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    // The graph for `key`: replay it on `stream` when it is cached, else capture it with `body` (which launches
    // into the captured stream), cache it under the cap, and replay it.  Returns false and sets `err` when the
    // backend cannot capture or the capture failed - the caller then runs the step eagerly (the eager path is
    // always correct; a graph is only an optimization).  `stream` is the card's capture stream (null: the
    // backend's own).
    bool run(const StepKey& key, void* stream, const std::function<void()>& body, std::string& err);

    // Drop every cached graph (the placement changed: expert parallel toggled, a give-way / take-back moved an
    // expert's card).  The next run re-captures.  Idempotent; safe when empty.
    void invalidate();
    void invalidate_if(bool changed) {
        if (changed) invalidate();
    }

    // Whether this build's backend can capture at all (false on the CPU build; under a GPU backend, false on a
    // card that does not take graphs - sm_61 / the P40, as upstream disables below Volta, ggml-cuda.cu:4408).
    bool supported() const { return supported_; }

    size_t count() const { return graphs_.size(); }
    size_t bytes() const { return bytes_; }
    uint64_t captures() const { return captures_; }
    uint64_t replays() const { return replays_; }
    uint64_t invalidations() const { return invalidations_; }
    uint64_t evictions() const { return evictions_; }
    const Options& options() const { return o_; }
    // the byte budget the cache holds itself under (bind() books it in the plan's scratch)
    size_t budget_bytes() const { return o_.max_bytes; }

private:
    struct Entry {
        StepGraph g;
        uint64_t seq = 0;   // insertion order: the cap evicts the least recently inserted
    };
    void evict_to_cap();

    Options o_;
    std::map<StepKey, Entry> graphs_;
    size_t bytes_ = 0;
    uint64_t seq_ = 0;
    uint64_t captures_ = 0, replays_ = 0, invalidations_ = 0, evictions_ = 0;
    bool supported_ = false;
};

// The card `dev`'s compute capability as (major, minor); (-1, -1) where the runtime does not answer (the CPU
// build, gpu::fake).  Under a GPU backend this is cudaDeviceGetAttribute's compute capability.
void compute_capability(int dev, int* major, int* minor);

// Whether graphs are taken on the card `dev`: a GPU backend on a card that is not sm_61 (the P40 - upstream
// disables graphs below Volta without a stated reason, ggml-cuda.cu:4408, and the tree's sm_61 builds run CUDA
// 12.x; whether capture works there is the manager's one-hour card experiment, ref/UPSTREAM-nemochonk.md R1's
// open risk).  False on the CPU build and under gpu::fake (the fake replays nothing).
bool graphs_supported(int dev);

}  // namespace nemochonk::model::graph