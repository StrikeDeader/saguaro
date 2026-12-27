// The calls that wait for the whole device, checked (window_guard.hpp).  Include it LAST, in .cpp files only: from
// here on the names below are the checked ones.  tests/core/guarded_waits_test.py keeps the engine's files on it.
//
// p2-route-allocs: the mem_route include comes FIRST (it must predate the guard macros below - the route's
// wrappers capture the raw calls while it is preprocessed), and the checked frees go through the route, so a
// guarded free stays guarded AND reaches the Ledger (MEM-1: every free of a tracked pointer un-records it).
#include <saguaro_qfn/core/mem_route.hpp>
#include <saguaro_qfn/core/window_guard.hpp>

namespace strata::core::raw_wait {
inline cudaError_t device_synchronize() { return cudaDeviceSynchronize(); }
inline cudaError_t free_device(void* p) { return strata::mem_route::routed_cudaFree(p); }
inline cudaError_t free_host(void* p) { return strata::mem_route::routed_cudaFreeHost(p); }
inline cudaError_t host_unregister(void* p) { return strata::mem_route::routed_cudaHostUnregister(p); }
inline cudaError_t graph_exec_destroy(cudaGraphExec_t g) { return cudaGraphExecDestroy(g); }
inline cudaError_t graph_instantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long f) { return cudaGraphInstantiate(e, g, f); }

// window_guard.hpp's device_gate(): a graph or memory let go beside a window is kept for a quiet moment; what must
// happen now is done by another thread in the gap between two windows.
inline int gate_dev() {
    int dev = 0;
    if (!device_gate().load(std::memory_order_acquire)) return -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return (void) cudaGetLastError(), -1;
    return dev;
}
inline cudaError_t gated_destroy(cudaGraphExec_t g) {
    if (const int dev = gate_dev(); dev >= 0 && beside_windows(dev))
        return keep_for_later(dev, [](void* p) { return (int) raw_wait::graph_exec_destroy((cudaGraphExec_t) p); }, (void*) g), cudaSuccess;
    return raw_wait::graph_exec_destroy(g);   // (named in full: Metal's own graph type brings another of this name)
}
template <class F>
cudaError_t in_the_gap(const char* what, F&& call) {
    const int dev = gate_dev();
    if (dev < 0) return call();
    const BlockingCall at(what);
    const QuietDevice quiet(dev);
    return call();
}
inline cudaError_t gated_free(void* p) {
    const int dev = gate_dev();
    if (dev < 0 || !beside_windows(dev)) return free_device(p);
    if (off_window_server()) {
        const BlockingCall at("cudaFree");
        const QuietDevice quiet(dev);
        if (quiet.ok()) return free_device(p);
    }
    return keep_for_later(dev, [](void* q) { return (int) free_device(q); }, p), cudaSuccess;
}
}  // namespace strata::core::raw_wait

#undef cudaDeviceSynchronize
#undef cudaFree
#undef cudaFreeHost
#undef cudaHostUnregister
#undef cudaGraphExecDestroy
#define cudaGraphExecDestroy(g) strata::core::raw_wait::gated_destroy(g)
#define cudaDeviceSynchronize() ([&] { SAGUARO_GUARD_WAIT("cudaDeviceSynchronize"); return strata::core::raw_wait::device_synchronize(); }())
#define cudaFree(p) ([&](void* q_) { if (!strata::core::device_gate().load()) SAGUARO_GUARD_WAIT("cudaFree"); return strata::core::raw_wait::gated_free(q_); }((void*) (p)))
#define cudaFreeHost(p) ([&](void* q_) { return strata::core::raw_wait::in_the_gap("cudaFreeHost", [&] { SAGUARO_GUARD_WAIT("cudaFreeHost"); return strata::core::raw_wait::free_host(q_); }); }((void*) (p)))
#define cudaHostUnregister(p) ([&](void* q_) { return strata::core::raw_wait::in_the_gap("cudaHostUnregister", [&] { SAGUARO_GUARD_WAIT("cudaHostUnregister"); return strata::core::raw_wait::host_unregister(q_); }); }((void*) (p)))
