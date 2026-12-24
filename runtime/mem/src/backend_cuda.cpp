// runtime/mem/src/backend_cuda.cpp - the Ledger's CUDA backend (p2-ledger-lib item 1,
// ref/ARCH-saguaro.md 14 + 17.1; SPEC MEM-1).
//
// MEM-1: this file is where the raw allocation calls live - everywhere else in the runtime goes through
// saguaro::mem::Backend. One source for three builds (ARCH 14: "CUDA and HIP from one source, one
// hip_compat"):
//   - CUDA: <cuda_runtime.h> as it is;
//   - HIP:  the same source through include/saguaro/hip_compat (the AMD build forces those headers in,
//           cmake/hip_backend.cmake), so every cudaX name below is a hipX;
//   - Metal: the same source through engines/qfn/metal/include/metal_compat, first on the include path
//           (ARCH 17.1: "mem:: gets a Metal backend under that shim"), where cudaMalloc and friends
//           forward to strata::gpu's Metal implementation.
// So this one file IS the CUDA, the HIP and the Metal backend; the tools/lint/raw_alloc allowlist
// (MEM-1) names this path as the one place the raw calls are allowed.
#include "saguaro/mem/backend.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <set>

namespace saguaro::mem {
namespace {

class CudaBackend final : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        if (ptr == nullptr || dev < 0) return BackendError::invalid_argument;
        *ptr = nullptr;
        if (bytes == 0) return BackendError::ok;
        cudaError_t e = cudaMalloc(ptr, bytes);
        return from_cuda(e);
    }

    BackendError free_device(void* ptr) override {
        if (ptr == nullptr) return BackendError::invalid_argument;
        return from_cuda(cudaFree(ptr));
    }

    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        if (ptr == nullptr) return BackendError::invalid_argument;
        *ptr = nullptr;
        if (bytes == 0) return BackendError::ok;
        if (!pinned) {
            *ptr = std::malloc(bytes);
            return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
        }
        cudaError_t e = cudaHostAlloc(ptr, bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) return from_cuda(e);
        {
            std::lock_guard lock(pinned_mu_);
            pinned_.insert(*ptr);
        }
        return BackendError::ok;
    }

    BackendError free_host(void* ptr) override {
        if (ptr == nullptr) return BackendError::invalid_argument;
        {
            std::lock_guard lock(pinned_mu_);
            if (pinned_.count(ptr) > 0) {
                // un-track only once the free succeeded (review F2): the Ledger retries a failed backend
                // free, and a pointer that left pinned_ would reach the std::free branch below
                cudaError_t e = cudaFreeHost(ptr);
                if (e == cudaSuccess) pinned_.erase(ptr);
                return from_cuda(e);
            }
        }
        std::free(ptr);
        return BackendError::ok;
    }

    BackendError register_host(void* ptr, size_t bytes) override {
        if (ptr == nullptr || bytes == 0) return BackendError::invalid_argument;
        return from_cuda(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault));
    }

    BackendError unregister_host(void* ptr) override {
        if (ptr == nullptr) return BackendError::invalid_argument;
        return from_cuda(cudaHostUnregister(ptr));
    }

    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        if (free_bytes == nullptr || total_bytes == nullptr) return BackendError::invalid_argument;
        int current = -1;
        cudaError_t e = cudaGetDevice(&current);
        if (e != cudaSuccess) return from_cuda(e);
        if (dev >= 0 && dev != current) {
            e = cudaSetDevice(dev);
            if (e != cudaSuccess) return from_cuda(e);
        }
        size_t free_b = 0, total_b = 0;
        e = cudaMemGetInfo(&free_b, &total_b);
        if (dev >= 0 && dev != current) cudaSetDevice(current);   // best effort: restore the caller's device
        if (e != cudaSuccess) return from_cuda(e);
        *free_bytes = free_b;
        *total_bytes = total_b;
        return BackendError::ok;
    }

    const char* name() const override { return "cuda"; }

private:
    static BackendError from_cuda(cudaError_t e) {
        if (e == cudaSuccess) return BackendError::ok;
        if (e == cudaErrorMemoryAllocation) return BackendError::out_of_memory;
        if (e == cudaErrorInvalidValue) return BackendError::invalid_argument;
        return BackendError::unknown;
    }

    // The pointers this backend allocated pinned (cudaHostAlloc / hipHostMalloc): free_host frees those
    // with cudaFreeHost and everything else with std::free, so the Ledger never has to know which is which.
    std::mutex pinned_mu_;
    std::set<void*> pinned_;
};

}  // namespace

Backend* make_cuda_backend() { return new CudaBackend(); }

}  // namespace saguaro::mem