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
#include "saguaro/mem/vmm_step.hpp"   // the HIP branch's G15/G16 arithmetic (pure, no device)

#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP) && !defined(SAGUARO_GPU_METAL)
#include <cuda.h>   // the CUDA driver API's types + cuMem* declarations (the CUDA branch's entry-point query)
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <set>

namespace saguaro::mem {
namespace {

// ---- the VMM family's implementations (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4: "mem/ owns VMM") ----
// The shapes src/ds4/ds4_elastic.hpp carried (its CUDA Vmm driver-entry block and its HIP hipMem* block,
// hy4's G12/G15/G16 rules) live here now - one home, not a second implementation.  Each branch defines the
// vmm_op_* helpers the Backend VMM family's overrides delegate to; the DS4 elastic pool calls the family
// through a Backend*, never these directly.  Three branches: CUDA's driver-entry form; HIP's hipMem* form
// where this ROCm ships it (the configure-time probe, SAGUARO_MEM_HIP_VMM); and a refusing stub where it does
// not, so a HIP build without the API keeps the pre-family behaviour (the granule 0, the pool refusing).

#if !defined(MAYA_USE_HIP) && !defined(SAGUARO_GPU_METAL)
// CUDA: the driver's virtual-memory entry points, resolved through the runtime's entry-point query (no link
// to libcuda) - ds4_elastic.hpp's Vmm, moved.  Resolved once; a driver without them reports no VMM.
struct VmmApi {
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&::cuDeviceGetAttribute) attribute = nullptr;
    bool ok = false;
};
inline const VmmApi& vmm_api() {
    static const VmmApi v = [] {
        VmmApi r;
        const auto get = [](const char* name, void** fn) {
            cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
            return cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                   q == cudaDriverEntryPointSuccess && *fn != nullptr;
#else
            return cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q) == cudaSuccess &&
                   q == cudaDriverEntryPointSuccess && *fn != nullptr;
#endif
        };
        r.ok = get("cuMemAddressReserve", (void**) &r.reserve) && get("cuMemAddressFree", (void**) &r.addr_free) &&
               get("cuMemCreate", (void**) &r.create) && get("cuMemRelease", (void**) &r.release) &&
               get("cuMemMap", (void**) &r.map) && get("cuMemUnmap", (void**) &r.unmap) &&
               get("cuMemSetAccess", (void**) &r.access) &&
               get("cuMemGetAllocationGranularity", (void**) &r.granularity) &&
               get("cuDeviceGetAttribute", (void**) &r.attribute);
        return r;
    }();
    return v;
}
inline CUmemAllocationProp vmm_prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}
inline BackendError from_cu(CUresult r) {
    if (r == CUDA_SUCCESS) return BackendError::ok;
    if (r == CUDA_ERROR_OUT_OF_MEMORY) return BackendError::out_of_memory;
    if (r == CUDA_ERROR_INVALID_VALUE) return BackendError::invalid_argument;
    return BackendError::unknown;
}
inline BackendError vmm_op_supported(int dev, bool* supported) {
    if (supported == nullptr) return BackendError::invalid_argument;
    *supported = false;
    const VmmApi& v = vmm_api();
    if (!v.ok) return BackendError::ok;   // the entry points did not resolve: no VMM here
    int sup = 0;
    if (v.attribute(&sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS)
        return BackendError::unknown;
    *supported = sup != 0;
    return BackendError::ok;
}
inline BackendError vmm_op_granularity(int dev, size_t* gran) {
    if (gran == nullptr) return BackendError::invalid_argument;
    *gran = 0;
    bool sup = false;
    const BackendError e = vmm_op_supported(dev, &sup);
    if (e != BackendError::ok || !sup) return e;   // 0: this device does not manage virtual memory
    const CUmemAllocationProp p = vmm_prop(dev);
    size_t g = 0;
    const CUresult r = vmm_api().granularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS) return from_cu(r);
    *gran = g;
    return BackendError::ok;
}
inline BackendError vmm_op_reserve(int dev, size_t bytes, size_t alignment, void** ptr) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    *ptr = nullptr;
    (void) dev;   // a VA reservation is device-less; the granule's prop is created per device below
    if (bytes == 0) return BackendError::ok;
    CUdeviceptr p = 0;
    const CUresult r = vmm_api().reserve(&p, bytes, alignment, 0, 0);
    if (r != CUDA_SUCCESS) return from_cu(r);
    *ptr = (void*) (uintptr_t) p;
    return BackendError::ok;
}
inline BackendError vmm_op_addr_free(void* ptr, size_t bytes) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    return from_cu(vmm_api().addr_free((CUdeviceptr) (uintptr_t) ptr, bytes));
}
inline BackendError vmm_op_create(int dev, size_t bytes, uint64_t* handle) {
    if (handle == nullptr) return BackendError::invalid_argument;
    *handle = 0;
    if (bytes == 0) return BackendError::ok;
    CUmemGenericAllocationHandle h = 0;
    const CUmemAllocationProp p = vmm_prop(dev);
    const CUresult r = vmm_api().create(&h, bytes, &p, 0);
    if (r != CUDA_SUCCESS) return from_cu(r);
    *handle = (uint64_t) h;
    return BackendError::ok;
}
inline BackendError vmm_op_release(uint64_t handle) {
    if (handle == 0) return BackendError::ok;
    return from_cu(vmm_api().release((CUmemGenericAllocationHandle) handle));
}
inline BackendError vmm_op_map(int dev, void* ptr, size_t bytes, uint64_t handle) {
    if (ptr == nullptr || handle == 0) return BackendError::invalid_argument;
    (void) dev;   // CUDA names the mapping by pointer alone; the device is the HIP branch's logging concern
    return from_cu(vmm_api().map((CUdeviceptr) (uintptr_t) ptr, bytes, 0, (CUmemGenericAllocationHandle) handle, 0));
}
inline BackendError vmm_op_unmap(int dev, void* ptr, size_t bytes) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    (void) dev;
    return from_cu(vmm_api().unmap((CUdeviceptr) (uintptr_t) ptr, bytes));
}
inline BackendError vmm_op_set_access(int dev, void* base, size_t off, size_t bytes) {
    if (base == nullptr) return BackendError::invalid_argument;
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return from_cu(vmm_api().access((CUdeviceptr) ((uintptr_t) base + off), bytes, &d, 1));
}

#elif defined(SAGUARO_MEM_HIP_VMM)  // MAYA_USE_HIP with the configure-time probe's verdict - ROCm's own virtual
// memory API (hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess), the shapes
// src/ds4/ds4_elastic.hpp's HIP branch carried (hy4's G12/G15/G16), moved here.  Available only where this ROCm
// ships them (the probe, cmake's DS4_HIP_HAS_VMM check, behind the definition) and the card reports virtual
// memory management; otherwise the stub branch below refuses and the granule is 0 (the DS4 pool refuses, every
// conversation's KV allocated whole, as before).

// the driver's last answer in its own words, on stderr: the call, hipGetErrorString, the bytes and where
// (ds4_elastic.hpp's hip_why - the refusal a VMM call leaves is named here, the runtime's last error clean)
inline void hip_why(int dev, const char* what, int rc, uint64_t bytes, uint64_t off) {
    char wb[224];
    std::snprintf(wb, sizeof wb, "saguaro mem: cuda backend: HIP%d: %s refused: hip %d (%s), %llu KiB at %llu.%03llu MiB",
                  dev, what, rc, hipGetErrorString((hipError_t) rc), (unsigned long long) (bytes >> 10),
                  (unsigned long long) ((off >> 20)), (unsigned long long) ((off % (1ull << 20)) / 1024));
    std::fprintf(stderr, "%s\n", wb);
}
// the granule this backend rounds every reservation and grow to (hy4's G15 over hip_alloc_step: the 2 MiB
// floor the sibling engines never go under, a power-of-two RECOMMENDED above the driver's MINIMUM wins;
// 0: this GPU's driver does not manage virtual memory)
inline size_t hip_granule(int dev) {
    int vm = 0;
    if (hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || vm == 0) {
        hipGetLastError();
        return 0;
    }
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    size_t min = 0;
    if (hipMemGetAllocationGranularity(&min, &p, hipMemAllocationGranularityMinimum) != hipSuccess || min == 0) {
        hipGetLastError();
        return 0;
    }
    const size_t step = (size_t) hip_alloc_step(min);
    size_t rec = 0;
    if (hipMemGetAllocationGranularity(&rec, &p, hipMemAllocationGranularityRecommended) == hipSuccess &&
        rec >= min && (rec & (rec - 1)) == 0)
        return rec > step ? rec : step;
    hipGetLastError();
    return step;
}
// the G16 grant over a freshly mapped run of [base + off, base + off + bytes): prefix-first from the
// reservation's base over the run's whole backed prefix where the run extends it, the run's own span as the
// retry, the form a driver takes remembered per process and said once (hy4's G16, glm_multi.cu's copy)
inline bool hip_grant(int dev, uint64_t base, size_t off, size_t bytes) {
    hipMemAccessDesc a{};
    a.location.type = hipMemLocationTypeDevice;
    a.location.id = dev;
    a.flags = hipMemAccessFlagsProtReadWrite;
    static std::atomic<int> g_form{0};   // 0: prefix first, 1: the run's span first
    const uint64_t prefix = vram_grant_bytes(off, bytes);
    const bool prefix_first = g_form.load(std::memory_order_relaxed) == 0 || off == 0;
    int rc1 = hipSuccess, rc2 = hipSuccess;
    bool tried2 = false;
    if (prefix_first) {
        rc1 = hipMemSetAccess((hipDeviceptr_t) (uintptr_t) base, (size_t) prefix, &a, 1);
        if (rc1 != hipSuccess && off != 0) {
            rc2 = hipMemSetAccess((hipDeviceptr_t) (uintptr_t) (base + off), bytes, &a, 1);
            tried2 = true;
        }
    } else {
        rc1 = hipMemSetAccess((hipDeviceptr_t) (uintptr_t) (base + off), bytes, &a, 1);
        if (rc1 != hipSuccess) {
            rc2 = hipMemSetAccess((hipDeviceptr_t) (uintptr_t) base, (size_t) prefix, &a, 1);
            tried2 = true;
        }
    }
    const bool granted = rc1 == hipSuccess || (tried2 && rc2 == hipSuccess);
    if (granted && rc1 != hipSuccess) {   // (the other form is the one this driver takes: remember, say once)
        g_form.store(prefix_first ? 1 : 0, std::memory_order_relaxed);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "saguaro mem: cuda backend: HIP%d: hipMemSetAccess took the %s grant (the %s one "
                             "said hip %d); later grows ask it first\n",
                         dev, prefix_first ? "run's span" : "whole backed prefix",
                         prefix_first ? "whole backed prefix" : "run's span", rc1);
    }
    if (!granted) {
        hip_why(dev, prefix_first ? (off == 0 ? "hipMemSetAccess" : "hipMemSetAccess on the whole backed prefix")
                                  : "hipMemSetAccess on the run's span",
                rc1, prefix_first ? prefix : bytes, prefix_first ? 0 : off);
        if (tried2)
            hip_why(dev, prefix_first ? "and on the run's span" : "and on the whole backed prefix", rc2,
                    prefix_first ? bytes : prefix, prefix_first ? off : 0);
        hipGetLastError();
        return false;
    }
    return true;
}
// one hipMemCreate per granule, the handle kept until the give-back (0: the driver has nothing to give)
inline uint64_t hip_create(int dev, size_t bytes) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    hipMemGenericAllocationHandle_t h = 0;
    const int rc = hipMemCreate(&h, bytes, &p, 0);
    if (rc != hipSuccess) {
        hip_why(dev, "hipMemCreate", rc, bytes, 0);
        hipGetLastError();
        return 0;
    }
    return (uint64_t) h;
}
inline void hip_release(uint64_t h) {
    if (h != 0 && hipMemRelease((hipMemGenericAllocationHandle_t) h) != hipSuccess) hipGetLastError();
}
// a reservation at alignment 0 (the proven shape, whatever the granule); 0: no address space
inline uint64_t hip_reserve(int dev, size_t bytes) {
    hipDeviceptr_t p = 0;
    const int rc = hipMemAddressReserve(&p, bytes, 0, 0, 0);
    if (rc != hipSuccess || p == 0) {
        if (rc != hipSuccess) hip_why(dev, "hipMemAddressReserve", rc, bytes, 0);
        hipGetLastError();
        return 0;
    }
    return (uint64_t) p;
}
inline void hip_addr_free(uint64_t base, size_t bytes) {
    if (base != 0 && hipMemAddressFree((hipDeviceptr_t) (uintptr_t) base, bytes) != hipSuccess) hipGetLastError();
}
// one hipMemMap per granule at its own offset (on ROCm one mapping IS one allocation - ik2's batch 6 rule)
inline bool hip_map(int dev, uint64_t base, size_t off, size_t bytes, uint64_t h) {
    const int rc = hipMemMap((hipDeviceptr_t) (uintptr_t) (base + off), bytes, 0, (hipMemGenericAllocationHandle_t) h, 0);
    if (rc != hipSuccess) {
        hip_why(dev, "hipMemMap", rc, bytes, off);
        hipGetLastError();
        return false;
    }
    return true;
}
inline bool hip_unmap(int dev, uint64_t base, size_t off, size_t bytes) {
    const int rc = hipMemUnmap((hipDeviceptr_t) (uintptr_t) (base + off), bytes);
    if (rc != hipSuccess) {
        hip_why(dev, "hipMemUnmap", rc, bytes, off);
        hipGetLastError();
        return false;
    }
    return true;
}
inline BackendError vmm_op_supported(int dev, bool* supported) {
    if (supported == nullptr) return BackendError::invalid_argument;
    int vm = 0;
    if (hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess) {
        hipGetLastError();
        return BackendError::unknown;
    }
    *supported = vm != 0;
    return BackendError::ok;
}
inline BackendError vmm_op_granularity(int dev, size_t* gran) {
    if (gran == nullptr) return BackendError::invalid_argument;
    *gran = hip_granule(dev);   // 0: this device does not manage virtual memory
    return BackendError::ok;
}
inline BackendError vmm_op_reserve(int dev, size_t bytes, size_t alignment, void** ptr) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    *ptr = nullptr;
    if (bytes == 0) return BackendError::ok;
    // (the HIP reservation is always at alignment 0 - the proven shape, whatever the caller asks: a
    // recommended-aligned reservation lands its offset-0 step and nothing past it, and QFN has always asked
    // 0 - so the alignment parameter is not passed through here; the CUDA branch's vmm_op_reserve above
    // passes it to cuMemAddressReserve)
    const uint64_t base = hip_reserve(dev, bytes);
    if (base == 0) return BackendError::out_of_memory;
    (void) alignment;
    *ptr = (void*) (uintptr_t) base;
    return BackendError::ok;
}
inline BackendError vmm_op_addr_free(void* ptr, size_t bytes) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    hip_addr_free((uint64_t) (uintptr_t) ptr, bytes);
    return BackendError::ok;
}
inline BackendError vmm_op_create(int dev, size_t bytes, uint64_t* handle) {
    if (handle == nullptr) return BackendError::invalid_argument;
    *handle = 0;
    if (bytes == 0) return BackendError::ok;
    const uint64_t h = hip_create(dev, bytes);
    if (h == 0) return BackendError::out_of_memory;
    *handle = h;
    return BackendError::ok;
}
inline BackendError vmm_op_release(uint64_t handle) {
    hip_release(handle);
    return BackendError::ok;
}
inline BackendError vmm_op_map(int dev, void* ptr, size_t bytes, uint64_t handle) {
    if (ptr == nullptr || handle == 0) return BackendError::invalid_argument;
    if (!hip_map(dev, (uint64_t) (uintptr_t) ptr, 0, bytes, handle)) return BackendError::unknown;
    return BackendError::ok;
}
inline BackendError vmm_op_unmap(int dev, void* ptr, size_t bytes) {
    if (ptr == nullptr) return BackendError::invalid_argument;
    if (!hip_unmap(dev, (uint64_t) (uintptr_t) ptr, 0, bytes)) return BackendError::unknown;
    return BackendError::ok;
}
inline BackendError vmm_op_set_access(int dev, void* base, size_t off, size_t bytes) {
    if (base == nullptr) return BackendError::invalid_argument;
    if (!hip_grant(dev, (uint64_t) (uintptr_t) base, off, bytes)) return BackendError::unknown;
    return BackendError::ok;
}
#else  // Metal, and MAYA_USE_HIP without the configure-time probe's verdict - this ROCm does not ship the hipMem* virtual
// memory API: the family refuses with BackendError::unsupported and writes the out-params, exactly as the
// interface's additive default does (backend.hpp), so the granule is 0, the DS4 pool's init refuses, and every
// conversation's KV is allocated whole - the behaviour a HIP build without the API had before the family existed.
inline BackendError vmm_op_supported(int dev, bool* supported) {
    (void) dev;
    if (supported != nullptr) *supported = false;
    return BackendError::unsupported;
}
inline BackendError vmm_op_granularity(int dev, size_t* gran) {
    (void) dev;
    if (gran != nullptr) *gran = 0;
    return BackendError::unsupported;
}
inline BackendError vmm_op_reserve(int dev, size_t bytes, size_t alignment, void** ptr) {
    (void) dev; (void) bytes; (void) alignment;
    if (ptr != nullptr) *ptr = nullptr;
    return BackendError::unsupported;
}
inline BackendError vmm_op_addr_free(void* ptr, size_t bytes) {
    (void) ptr; (void) bytes;
    return BackendError::unsupported;
}
inline BackendError vmm_op_create(int dev, size_t bytes, uint64_t* handle) {
    (void) dev; (void) bytes;
    if (handle != nullptr) *handle = 0;
    return BackendError::unsupported;
}
inline BackendError vmm_op_release(uint64_t handle) {
    (void) handle;
    return BackendError::unsupported;
}
inline BackendError vmm_op_map(int dev, void* ptr, size_t bytes, uint64_t handle) {
    (void) dev; (void) ptr; (void) bytes; (void) handle;
    return BackendError::unsupported;
}
inline BackendError vmm_op_unmap(int dev, void* ptr, size_t bytes) {
    (void) dev; (void) ptr; (void) bytes;
    return BackendError::unsupported;
}
inline BackendError vmm_op_set_access(int dev, void* base, size_t off, size_t bytes) {
    (void) dev; (void) base; (void) off; (void) bytes;
    return BackendError::unsupported;
}
#endif  // MAYA_USE_HIP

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

    // ---- the VMM family: the branch helpers above, behind the interface (MANAGER RULING 12-21 Q3) ----
    BackendError vmm_supported(int dev, bool* supported) override { return vmm_op_supported(dev, supported); }
    BackendError vmm_granularity(int dev, size_t* gran) override { return vmm_op_granularity(dev, gran); }
    BackendError vmm_reserve(int dev, size_t bytes, size_t alignment, void** ptr) override {
        return vmm_op_reserve(dev, bytes, alignment, ptr);
    }
    BackendError vmm_addr_free(void* ptr, size_t bytes) override { return vmm_op_addr_free(ptr, bytes); }
    BackendError vmm_create(int dev, size_t bytes, uint64_t* handle) override {
        return vmm_op_create(dev, bytes, handle);
    }
    BackendError vmm_release(uint64_t handle) override { return vmm_op_release(handle); }
    BackendError vmm_map(int dev, void* ptr, size_t bytes, uint64_t handle) override {
        return vmm_op_map(dev, ptr, bytes, handle);
    }
    BackendError vmm_unmap(int dev, void* ptr, size_t bytes) override { return vmm_op_unmap(dev, ptr, bytes); }
    BackendError vmm_set_access(int dev, void* base, size_t off, size_t bytes) override {
        return vmm_op_set_access(dev, base, off, bytes);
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