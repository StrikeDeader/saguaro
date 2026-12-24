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
}  // namespace strata::core::raw_wait

#undef cudaDeviceSynchronize
#undef cudaFree
#undef cudaFreeHost
#undef cudaHostUnregister
#define cudaDeviceSynchronize() ([&] { SAGUARO_GUARD_WAIT("cudaDeviceSynchronize"); return strata::core::raw_wait::device_synchronize(); }())
#define cudaFree(p) ([&](void* q_) { SAGUARO_GUARD_WAIT("cudaFree"); return strata::core::raw_wait::free_device(q_); }((void*) (p)))
#define cudaFreeHost(p) ([&](void* q_) { SAGUARO_GUARD_WAIT("cudaFreeHost"); return strata::core::raw_wait::free_host(q_); }((void*) (p)))
#define cudaHostUnregister(p) ([&](void* q_) { SAGUARO_GUARD_WAIT("cudaHostUnregister"); return strata::core::raw_wait::host_unregister(q_); }((void*) (p)))
