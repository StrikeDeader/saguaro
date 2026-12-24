// tools/mem_route_mini/stub/cuda_runtime.h - the stub of <cuda_runtime.h> the route mini test compiles
// over: the names mem_route.hpp uses, CPU-only (p2-route-allocs; stub_malloc is std::malloc, the frees
// only report, and stub_free_fails injects the F2 failed-free case).
#pragma once
#include <cstddef>

typedef enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorInvalidValue = 1 } cudaError_t;

inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }

template <class T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    extern void* stub_malloc(size_t);
    *p = (T*) stub_malloc(n);
    return *p != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) {
    extern void stub_free_report(void*);
    extern bool stub_free_fails(void*);
    if (stub_free_fails(p)) return cudaErrorInvalidValue;
    stub_free_report(p);
    return cudaSuccess;
}
template <class T>
inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned) {
    extern void* stub_malloc(size_t);
    *p = (T*) stub_malloc(n);
    return *p != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFreeHost(void* p) {
    extern void stub_free_report(void*);
    stub_free_report(p);
    return cudaSuccess;
}
template <class T>
inline cudaError_t cudaMallocHost(T** p, size_t n) {
    extern void* stub_malloc(size_t);
    *p = (T*) stub_malloc(n);
    return *p != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaHostRegister(void* p, size_t n, unsigned) {
    extern bool stub_register(void*, size_t);
    return stub_register(p, n) ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaHostUnregister(void* p) {
    extern void stub_free_report(void*);
    stub_free_report(p);
    return cudaSuccess;
}