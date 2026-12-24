#pragma once
// src/gpu/fake/compat/cuda.h - the CUDA DRIVER names the engines' memory code uses, on the fake device.
//
// The Metal build's approach (engines/qfn/metal/include/metal_compat/cuda_runtime.h), applied to the fake: this
// directory goes first on the include path, so the shared host sources - engines/qfn's expert_cache.cpp and
// vmm.cpp first - compile UNCHANGED, and every name forwards to maya::gpu::fake (src/gpu/fake/gpu_fake.hpp).
// The CUDA / HIP / Metal builds never see this file.
//
// The driver's virtual-memory entry points (cuMem*) are reached the way the engine reaches them: through the
// runtime's entry-point query (cudaGetDriverEntryPoint / ...ByVersion, cuda_runtime.h below), which
// cuda_compat.cpp answers with the fake's own implementations.  The enum values below are the fake's own on
// both sides of every query (nothing outside this shim compares them against a card's), except where CUDA's
// public numbering is stated.

#include <cstddef>
#include <cstdint>

// The calling convention the engine's function-pointer tables spell (empty on every platform the fake runs on:
// x86-64 Linux and Windows, where CUDA's own CUDAAPI is empty too).
#ifndef CUDAAPI
#define CUDAAPI
#endif

using CUresult = int;
inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY = 2;   // the fake's refusals carry CUDA's own number
inline constexpr CUresult CUDA_ERROR_INVALID_VALUE = 1;

using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;

enum CUdevice_attribute {
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 48,   // the fake's own number, both sides of the query
};

enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1,
};
inline constexpr unsigned long long CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3;

struct CUmemLocation {
    CUmemLocationType type = CU_MEM_LOCATION_TYPE_DEVICE;
    int id = 0;
};

// The fields the engine's code sets and reads (prop.type, prop.location.type, prop.location.id); the fake's
// cuMemCreate ignores the rest.
struct CUmemAllocationProp {
    CUmemAllocationType type = CU_MEM_ALLOCATION_TYPE_PINNED;
    CUmemLocation location{};
};

struct CUmemAccessDesc {
    CUmemLocation location{};
    unsigned long long flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
};

// The runtime's entry-point query (cuda_runtime.h declares these; cuda_compat.cpp implements them).
enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointUnknown = 0,
    cudaDriverEntryPointMissing = 1,
    cudaDriverEntryPointVersionNotSufficent = 2,   // (CUDA's own spelling of this enumerator)
    cudaDriverEntryPointSuccess = 3,
};
inline constexpr unsigned long long cudaEnableDefault = 0;

extern "C" {
// The fake's driver entry points (cuda_compat.cpp): the CUDA driver's own names and shapes - the engines' VMM
// code resolves them through the runtime's entry-point query (cudaGetDriverEntryPoint) and holds them in
// function-pointer tables typed with decltype(&cuMemCreate) and friends, so the declarations must be the real
// ones; the fake's implementations carry the same names (nothing else defines them off-card).
CUresult CUDAAPI cuDeviceGet(CUdevice* dev, int ordinal);
CUresult CUDAAPI cuDeviceGetAttribute(int* value, CUdevice_attribute attr, CUdevice dev);
CUresult CUDAAPI cuGetErrorString(CUresult result, const char** str);
CUresult CUDAAPI cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                               CUmemAllocationGranularity_flags flags);
CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr,
                                     unsigned long long flags);
CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size);
CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                             unsigned long long flags);
CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle);
CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                          unsigned long long flags);
CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size);
CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count);
}