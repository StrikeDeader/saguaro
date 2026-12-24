// src/gpu/fake/compat/cuda_compat.cpp - the fake's driver entry points and the runtime's entry-point query.
//
// The engines' VMM code (engines/qfn's expert_cache.cpp and vmm.cpp) resolves the driver's cuMem* names through
// the runtime's query - cudaGetDriverEntryPoint / ...ByVersion - so nothing links the driver library. The query
// here answers with the fake's own implementations below, which forward to maya::gpu::fake. The signatures are
// the ones the engines' function-pointer tables hold (cuda.h's declarations).

#include "cuda_runtime.h"

#include <cstring>

namespace {

struct Entry {
    const char* name;
    void* fn;
};

const Entry* find_entry(const char* name) {
    static const Entry entries[] = {
        {"cuDeviceGet", (void*) &cuDeviceGet},
        {"cuDeviceGetAttribute", (void*) &cuDeviceGetAttribute},
        {"cuGetErrorString", (void*) &cuGetErrorString},
        {"cuMemGetAllocationGranularity", (void*) &cuMemGetAllocationGranularity},
        {"cuMemAddressReserve", (void*) &cuMemAddressReserve},
        {"cuMemAddressFree", (void*) &cuMemAddressFree},
        {"cuMemCreate", (void*) &cuMemCreate},
        {"cuMemRelease", (void*) &cuMemRelease},
        {"cuMemMap", (void*) &cuMemMap},
        {"cuMemUnmap", (void*) &cuMemUnmap},
        {"cuMemSetAccess", (void*) &cuMemSetAccess},
    };
    for (const Entry& e : entries)
        if (std::strcmp(e.name, name) == 0) return &e;
    return nullptr;
}

}  // namespace

cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** func, unsigned long long,
                                    cudaDriverEntryPointQueryResult* status) {
    if (symbol == nullptr || func == nullptr || status == nullptr) return cudaErrorInvalidValue;
    const Entry* e = find_entry(symbol);
    if (e == nullptr) {
        *status = cudaDriverEntryPointMissing;
        *func = nullptr;
        return cudaSuccess;   // the caller reads the status: a missing name is its failure, not the query's
    }
    *func = e->fn;
    *status = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** func, int, unsigned long long,
                                             cudaDriverEntryPointQueryResult* status) {
    return cudaGetDriverEntryPoint(symbol, func, 0, status);   // the fake answers every version alike
}

extern "C" {

CUresult CUDAAPI cuDeviceGet(CUdevice* dev, int ordinal) {
    if (dev == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *dev = ordinal;   // the fake's CUdevice is the runtime's index
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int* value, CUdevice_attribute attr, CUdevice) {
    if (value == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (attr == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED) {
        *value = 1;   // the fake offers VMM: the segmented cache and the elastic K/V run on it
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGetErrorString(CUresult result, const char** str) {
    if (str == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *str = ::maya::gpu::fake::error_string(result);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp*,
                                                    CUmemAllocationGranularity_flags) {
    if (granularity == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *granularity = (size_t) ::maya::gpu::fake::vmm_granularity();
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t, CUdeviceptr, unsigned long long) {
    if (ptr == nullptr) return CUDA_ERROR_INVALID_VALUE;
    uint64_t va = 0;
    const int e = ::maya::gpu::fake::vmm_address_reserve(&va, size);
    *ptr = va;
    return e;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    return ::maya::gpu::fake::vmm_address_free((uint64_t) ptr, size);
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp*,
                                  unsigned long long) {
    if (handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
    uint64_t h = 0;
    const int e = ::maya::gpu::fake::vmm_create(&h, size);
    *handle = h;
    return e;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
    return ::maya::gpu::fake::vmm_release(handle);
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                               unsigned long long) {
    return ::maya::gpu::fake::vmm_map((uint64_t) ptr, size, offset, handle);
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
    return ::maya::gpu::fake::vmm_unmap((uint64_t) ptr, size);
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) {
    return ::maya::gpu::fake::vmm_set_access(0, 0);
}

}  // extern "C"