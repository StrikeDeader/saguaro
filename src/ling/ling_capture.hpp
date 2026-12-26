// src/ling/ling_capture.hpp - one decode segment's first capture, with the failure path the
// CK-throwing inline form lacked: a throw from the segment, or a failed EndCapture /
// Instantiate, used to leave the stream in capture mode and graph_ready false, so the next
// step re-entered cudaStreamBeginCapture on a capturing stream.  The pattern is mm3's
// (src/mm3/mm3_model.cu:4517-4532): EndCapture always runs, the half graph is destroyed,
// and the segment runs once more without recording.  glm does the same through
// src/core/glm_layer_graphs.hpp:85-88 and the fallback in src/core/glm_fast_path.cu:8696-8704.
//
// Host code only, no CUDA: the capture calls go through an Ops object, so
// tests/ling_capture_test.cpp drives this with a fake and a card-free check of the
// stream-leaving-capture and fallback order.  The CUDA / HIP adapter lives in ling_model.cu.
#pragma once

namespace ling::capture {

struct State {
    void* graph = nullptr;
    void* exec = nullptr;
    bool ready = false;
};

// Capture `capture_body` once into `state`.  Returns true when the graph instantiated
// (`state` holds it and `ready` is set; the caller launches it).  On any capture failure
// - BeginCapture, the body, EndCapture, or Instantiate - `end_capture` has run, the half
// graph is destroyed, `broken` is set, `fallback_body` runs once, and false is returned.
// A throw from `fallback_body` propagates; the stream is not capturing by then.
template <class Ops, class CaptureBody, class FallbackBody>
bool capture_or_fallback(Ops& ops, State& state, bool& broken, CaptureBody&& capture_body, FallbackBody&& fallback_body) {
    if (!ops.begin_capture()) {
        ops.clear_error();
        broken = true;
        fallback_body();
        return false;
    }
    bool body_ok = true;
    try {
        capture_body();
    } catch (...) {
        body_ok = false;
    }
    void* graph = nullptr;
    const bool end_ok = ops.end_capture(graph);   // (always: the stream leaves capture)
    if (!end_ok || !body_ok || graph == nullptr) {
        if (graph != nullptr) ops.destroy_graph(graph);
        ops.clear_error();
        broken = true;
        fallback_body();
        return false;
    }
    void* exec = nullptr;
    if (!ops.instantiate(exec, graph)) {
        ops.destroy_graph(graph);
        if (exec != nullptr) ops.destroy_exec(exec);
        ops.clear_error();
        broken = true;
        fallback_body();
        return false;
    }
    state.graph = graph;
    state.exec = exec;
    state.ready = true;
    return true;
}

}  // namespace ling::capture
