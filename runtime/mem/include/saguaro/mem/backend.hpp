// runtime/mem/backend.hpp - the device-memory backend the Ledger allocates through (p2-ledger-lib,
// ref/ARCH-saguaro.md 5.1 + 14; SPEC MEM-1).
//
// MEM-1: raw allocation calls live ONLY in the backend files (runtime/mem/src/backend_cuda.cpp for CUDA and
// HIP - one source, one hip_compat, ARCH 14 - and the Metal build's copy of it under metal_compat, ARCH 17.1);
// everywhere else goes through this interface. The CPU unit test injects a fake backend (no GPU).
#pragma once

#include <cstddef>
#include <cstdint>

namespace saguaro::mem {

enum class BackendError : uint8_t {
    ok = 0,
    invalid_argument,
    out_of_memory,
    unsupported,
    unknown,
};

const char* backend_error_name(BackendError e);

// The memory primitives the Ledger calls. Every call is synchronous; `ptr` is set only on success.
//   alloc_device   - device (VRAM) bytes on `dev`
//   free_device    - the matching free
//   alloc_host     - host bytes; pinned = the device can reach them without a copy (cudaHostAlloc /
//                    hipHostMalloc; on Metal every buffer is unified and host_alloc returns contents())
//   free_host      - the matching free (the backend knows whether the pointer was pinned or pageable)
//   register_host  - pin an EXISTING host buffer (cudaHostRegister / hipHostRegister)
//   unregister_host- the matching unpin
//   mem_get_info   - free/total bytes of `dev`; the MEM-3 approximate source on the platforms with no
//                    per-process figure (Windows WDDM, HIP on Windows), labelled approximate there
class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendError alloc_device(int dev, size_t bytes, void** ptr) = 0;
    virtual BackendError free_device(void* ptr) = 0;
    virtual BackendError alloc_host(size_t bytes, bool pinned, void** ptr) = 0;
    virtual BackendError free_host(void* ptr) = 0;
    virtual BackendError register_host(void* ptr, size_t bytes) = 0;
    virtual BackendError unregister_host(void* ptr) = 0;
    virtual BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) = 0;

    virtual const char* name() const = 0;
};

// The CUDA backend (runtime/mem/src/backend_cuda.cpp). The HIP build compiles the SAME source through
// include/saguaro/hip_compat (ARCH 14: "CUDA and HIP from one source"), and the Metal build compiles it
// through engines/qfn/metal/include/metal_compat (ARCH 17.1: "mem:: gets a Metal backend under that
// shim"), so on both of those builds this one function IS their backend.
Backend* make_cuda_backend();

}  // namespace saguaro::mem