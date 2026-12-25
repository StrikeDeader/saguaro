// runtime/mem/src/device_arena_backend.cpp - the DeviceArena's backends (PLAN-rt-device-arena item 3;
// ref/ARCH-saguaro.md 14 "CUDA and HIP from one source", 17.1's Metal note; SPEC MEM-1).
//
// MEM-1: this file is where the DeviceArena's raw calls live - the driver's virtual memory (cuMem* /
// hipMem*) and the pool's plain device allocations (cudaMalloc / hipMalloc).  Everywhere else goes
// through saguaro::mem::DeviceArenaOps, and the CPU unit test injects its own over gpu::fake
// (runtime/mem/tests/device_arena_test.cpp), so no GPU is needed to test the arena.  The lint's
// boundary (tools/lint/raw_alloc.py) names runtime/mem as the ledger's own home, so the raw names are
// allowed here exactly as they are in backend_cuda.cpp.
//
// THE THREE BACKENDS THE PLAN NAMES:
//   * the fake one - every test's.  The test wires DeviceArenaOps over maya::gpu::fake's VMM (its
//     cuMem* entry points, capacity-accounted), the gpu_fake_binding_selftest_test pattern; this file
//     is compiled against that same shim there, so the entry-point resolution below is the code the
//     test exercises.
//   * CUDA VMM - make_vmm_ops(): cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess,
//     resolved through the runtime's entry-point query so nothing links the driver library
//     (engines/qfn/src/core/vmm.cpp:30-44's resolve, the same list).
//   * HIP - make_pool_ops(): a DYNAMIC POOL, as today's engines do where the card has no virtual
//     memory.  Today's engines on such a card fall back to a plain allocation and say so
//     (engines/qfn/src/core/expert_cache.cpp:542's routed_cudaMalloc, vmm.cpp:460-476's "this build has
//     no virtual memory (Metal, gfx906 or ROCm older than 6)", ds4_elastic.hpp:6-9's refusal); this
//     makes that fallback a pool the arena grows and shrinks block by block instead of one whole
//     allocation, which is what the pointer-table binding needs (D-025: the caller asks for the
//     current address per step).  Where the card DOES report virtual memory the same file's HIP branch
//     gives the VMM ops (hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess, ROCm 6+),
//     because QFN's own HIP path is exactly that (vmm.cpp:269-456) - make_device_arena_ops() picks.
//   * Metal - the unified binding, STATED AND NOT WRITTEN: one pool the device and the host share
//     (ARCH 17.1, D-046 / D-049 - the Mac's arena fills to the footprint cap and gives way to K/V).
//     Its ops are the pool's over the Metal build's own allocation, which metal_compat already
//     forwards; nothing here compiles for it and no Metal code is added.
//
// The rules ported from QFN, with their file:line, are listed in device_arena.hpp's header comment.
// Two more live here:
//   * vmm.cpp:64-78 - a driver-API refusal leaves cudaGetLastError() clean, so every failing call
//     records itself for device_arena_last_error() (the grow's failure line, vmm_grow.hpp:16-19).
//   * vmm.cpp:429-438 - ROCm's map does not flush the GPU's translations, so the HIP branch flushes
//     after a map (a shader launched within about 1 ms still held "not mapped" and faulted).
#include "saguaro/mem/device_arena.hpp"

#if defined(MAYA_USE_HIP) || defined(SAGUARO_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#else
#include <cuda_runtime.h>
#include <cuda.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace saguaro::mem {

#if defined(MAYA_USE_HIP) || defined(SAGUARO_USE_HIP)

// ---- HIP ---------------------------------------------------------------------------------------------
//
// The dynamic pool is always available (hipMalloc / hipFree).  The virtual-memory half needs ROCm 6's
// hipMem* and a card that reports it; where either is missing the arena takes the pointer-table shape
// and this file's VMM half collapses to a granularity of 0 (vmm.cpp:269's guard, the same one).

namespace {

thread_local char g_last_err[192] = "";

void note_err(const char* what, hipError_t e) {
    std::snprintf(g_last_err, sizeof g_last_err, "%s failed: %s", what, hipGetErrorString(e));
    (void) hipGetLastError();   // the runtime's error state stays clean; this thread's record is the truth
}

void* pool_alloc(size_t bytes) {
    void* p = nullptr;
    const hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess) {
        note_err("hipMalloc (an arena block)", e);
        return nullptr;
    }
    return p;
}

bool pool_free(void* block) {
    const hipError_t e = hipFree(block);
    if (e != hipSuccess) note_err("hipFree (an arena block)", e);
    return e == hipSuccess;
}

int current_dev() {
    int d = -1;
    return hipGetDevice(&d) == hipSuccess ? d : -1;
}

// The card's virtual memory: what it supports and its chunk granularity (0: it does not).  One line
// per device, the load's reason (vmm.hpp:35-38's vmm_reason).
struct HipFacts {
    bool ok = false;
    uint64_t gran = 0;
    char why[192] = "not queried";
};

#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6 && !defined(SAGUARO_HIP_GFX906)
constexpr bool kHipVmmAvailable = true;
hipMemAllocationProp vmm_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
// ROCm maps a chunk through a call that does not flush the GPU's translations, so a map is followed by
// a flush (vmm.cpp:429-438: a shader launched within about 1 ms still held "not mapped" and faulted;
// freeing a host buffer unmaps it through the driver's other path, which flushes and waits).
bool flush_translations() {
    void* p = nullptr;
    if (hipHostMalloc(&p, 4096, 0) != hipSuccess) return false;
    const hipError_t e = hipHostFree(p);
    if (e != hipSuccess) note_err("the translation flush after a map", e);
    return e == hipSuccess;
}
#else
constexpr bool kHipVmmAvailable = false;   // ROCm older than 6, or gfx906: no virtual memory (vmm.cpp:269)
#endif

HipFacts hip_facts(int dev) {
    HipFacts f;
    if (!kHipVmmAvailable) {
        std::snprintf(f.why, sizeof f.why, "this build has no virtual memory (ROCm older than 6, or gfx906)");
        return f;
    }
    const char* off = std::getenv("SAGUARO_HIP_VMM");
    if (off != nullptr && off[0] == '0') {
        std::snprintf(f.why, sizeof f.why, "SAGUARO_HIP_VMM=0 turned the HIP virtual memory off");
        return f;
    }
    if (dev < 0) dev = current_dev();
    if (dev < 0) {
        std::snprintf(f.why, sizeof f.why, "HIP: no current device to ask about virtual memory");
        return f;
    }
    int vmm = 0;
    const hipError_t ae = hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev);
    if (ae != hipSuccess || !vmm) {
        (void) hipGetLastError();
        std::snprintf(f.why, sizeof f.why,
                      "HIP: hipDeviceAttributeVirtualMemoryManagementSupported %s on this card",
                      ae != hipSuccess ? "failed" : "says it does not do virtual memory");
        return f;
    }
    const hipMemAllocationProp prop = vmm_prop(dev);
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
        std::snprintf(f.why, sizeof f.why, "HIP: hipMemGetAllocationGranularity failed on this card");
        return f;
    }
    // gfx1201 reports a 4 KiB minimum granularity; the range works in 2 MiB chunks like CUDA's
    // (vmm.cpp:330-332: any multiple of the minimum).
    const uint64_t want = kDeviceArenaGranuleBytes;
    f.gran = g >= want ? g : (want + g - 1) / g * g;
    f.ok = true;
    std::snprintf(f.why, sizeof f.why, "available: hipMemAddressReserve/hipMemCreate, %llu MiB chunks",
                  (unsigned long long) (f.gran >> 20));
    return f;
}

}  // namespace

DeviceArenaOps make_pool_ops(int) {
    DeviceArenaOps ops;
    ops.granularity = [](int) -> uint64_t { return 0; };   // no virtual memory: the pointer-table shape
    ops.block_alloc = [](int, size_t bytes) -> void* { return pool_alloc(bytes); };
    ops.block_free = [](void* block, size_t) -> bool { return pool_free(block); };
    return ops;
}

#if kHipVmmAvailable
// The VMM ops over facts already queried (REVIEW-RESULT's nit 5: the load queries the card once -
// make_device_arena_ops passes what it asked; make_vmm_ops asks for callers that come straight here).
static DeviceArenaOps vmm_ops_from(int dev, const HipFacts& f) {
    DeviceArenaOps ops;
    ops.granularity = [f](int) -> uint64_t { return f.ok ? f.gran : 0; };
    if (!f.ok) return ops;   // no virtual memory on this card: the arena takes the pointer-table shape
    const int d = dev >= 0 ? dev : current_dev();
    ops.reserve = [d](int, size_t bytes, void** base) -> bool {
        if (base == nullptr) return false;
        *base = nullptr;
        void* p = nullptr;
        const hipError_t e = hipMemAddressReserve(&p, bytes, 0, nullptr, 0);
        if (e != hipSuccess) {
            note_err("hipMemAddressReserve (the arena's addresses)", e);
            return false;
        }
        *base = p;
        return true;
    };
    ops.free_va = [](void* base, size_t bytes) -> bool {
        const hipError_t e = hipMemAddressFree(base, bytes);
        if (e != hipSuccess) note_err("hipMemAddressFree", e);
        return e == hipSuccess;
    };
    ops.make = [d](int, size_t bytes) -> uint64_t {
        hipMemGenericAllocationHandle_t h = nullptr;
        const hipError_t e = hipMemCreate(&h, bytes, &vmm_prop(d), 0);
        if (e != hipSuccess) {
            note_err("hipMemCreate (an arena granule)", e);
            return 0;
        }
        return (uint64_t) (uintptr_t) h;
    };
    ops.drop = [](uint64_t handle) -> bool {
        const hipError_t e = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) handle);
        if (e != hipSuccess) note_err("hipMemRelease", e);
        return e == hipSuccess;
    };
    ops.map = [](void* at, uint64_t handle, size_t bytes) -> bool {
        const hipError_t e = hipMemMap(at, bytes, 0, (hipMemGenericAllocationHandle_t) (uintptr_t) handle, 0);
        if (e != hipSuccess) {
            note_err("hipMemMap (an arena granule into the range)", e);
            return false;
        }
        return flush_translations();
    };
    ops.unmap = [](void* at, size_t bytes) -> bool {
        const hipError_t e = hipMemUnmap(at, bytes);
        if (e != hipSuccess) note_err("hipMemUnmap", e);
        return e == hipSuccess;
    };
    ops.access = [d](void* at, size_t bytes) -> bool {
        hipMemAccessDesc desc{};
        desc.location.type = hipMemLocationTypeDevice;
        desc.location.id = d;
        desc.flags = hipMemAccessFlagsProtReadWrite;
        const hipError_t e = hipMemSetAccess(at, bytes, &desc, 1);
        if (e != hipSuccess) note_err("hipMemSetAccess (a freshly mapped granule)", e);
        return e == hipSuccess;
    };
    // The pool's half, so a card that refuses the VMM path still has a pointer-table shape to fall to.
    ops.block_alloc = [](int, size_t bytes) -> void* { return pool_alloc(bytes); };
    ops.block_free = [](void* block, size_t) -> bool { return pool_free(block); };
    return ops;
}

DeviceArenaOps make_vmm_ops(int dev) { return vmm_ops_from(dev, hip_facts(dev)); }

DeviceArenaOps make_device_arena_ops(int dev) {
    const HipFacts f = hip_facts(dev);   // the card is queried once per load (REVIEW-RESULT's nit 5)
    return f.ok ? vmm_ops_from(dev, f) : make_pool_ops(dev);
}
#else
DeviceArenaOps make_vmm_ops(int) {
    DeviceArenaOps ops;
    ops.granularity = [](int) -> uint64_t { return 0; };   // this build has no virtual memory at all
    ops.block_alloc = [](int, size_t bytes) -> void* { return pool_alloc(bytes); };
    ops.block_free = [](void* block, size_t) -> bool { return pool_free(block); };
    return ops;
}

DeviceArenaOps make_device_arena_ops(int dev) {
    return hip_facts(dev).ok ? make_vmm_ops(dev) : make_pool_ops(dev);
}
#endif

const char* device_arena_last_error() { return g_last_err; }

std::string device_arena_reason(int dev) { return hip_facts(dev).why; }

#else  // ---- CUDA --------------------------------------------------------------------------------------

namespace {

struct Api {
    bool ok = false;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    decltype(&cuGetErrorString) err_str = nullptr;   // optional: the failure line reads better with it
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// Never destroyed: an arena may outlive the statics of a translation unit that is unloaded first.
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        a.ok = resolve("cuDeviceGetAttribute", a.attr) && resolve("cuMemGetAllocationGranularity", a.granularity) &&
               resolve("cuMemAddressReserve", a.reserve) && resolve("cuMemAddressFree", a.free_va) &&
               resolve("cuMemCreate", a.create) && resolve("cuMemRelease", a.release) &&
               resolve("cuMemMap", a.map) && resolve("cuMemUnmap", a.unmap) && resolve("cuMemSetAccess", a.access);
        (void) resolve("cuGetErrorString", a.err_str);   // optional
    });
    return a;
}

thread_local char g_last_err[192] = "";

// A driver-API refusal leaves the runtime's error state CLEAN (vmm.cpp:64-78), so every failing call
// records itself for device_arena_last_error().
void note_err(const char* what, CUresult r, uint64_t bytes) {
    const char* s = nullptr;
    if (api().err_str != nullptr) (void) api().err_str(r, &s);
    if (s == nullptr) {
        std::snprintf(g_last_err, sizeof g_last_err, "%s failed: CUresult %d (%llu bytes)", what, (int) r,
                      (unsigned long long) bytes);
        return;
    }
    std::snprintf(g_last_err, sizeof g_last_err, "%s failed: %s (%llu bytes)", what, s,
                  (unsigned long long) bytes);
}

int current_dev() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess ? d : -1;
}

CUmemAllocationProp alloc_prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

void* pool_alloc(size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        std::snprintf(g_last_err, sizeof g_last_err, "cudaMalloc (an arena block) failed: %s",
                      cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}

bool pool_free(void* block) {
    const cudaError_t e = cudaFree(block);
    if (e != cudaSuccess) {
        std::snprintf(g_last_err, sizeof g_last_err, "cudaFree (an arena block) failed: %s",
                      cudaGetErrorString(e));
        return false;
    }
    return true;
}

// The card's virtual memory: supported + the chunk granularity (0: not), with the load's one line's
// reason (vmm.cpp:92-122's dev_info, per device and looked up on demand).
struct CudaFacts {
    bool ok = false;
    uint64_t gran = 0;
    char why[192] = "not queried";
};

CudaFacts cuda_facts(int dev) {
    CudaFacts f;
    if (dev < 0) dev = current_dev();
    if (dev < 0) {
        std::snprintf(f.why, sizeof f.why, "no current CUDA device");
        return f;
    }
    const Api& a = api();
    if (!a.ok) {
        std::snprintf(f.why, sizeof f.why, "the CUDA driver's virtual-memory entry points did not resolve");
        return f;
    }
    int vmm = 0;
    if (a.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev) != CUDA_SUCCESS ||
        !vmm) {
        std::snprintf(f.why, sizeof f.why, "CUDA%d does not report virtual memory management support", dev);
        return f;
    }
    const CUmemAllocationProp prop = alloc_prop(dev);
    size_t g = 0;
    if (a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) {
        std::snprintf(f.why, sizeof f.why, "the VMM chunk-granularity query failed on CUDA%d", dev);
        return f;
    }
    // REVIEW-RESULT's nit 4, evaluated and deliberately NOT rounded here: the CUDA driver's VMM minimum
    // granularity is 2 MiB by the driver's own contract, so the HIP branch's rounding (a card reporting a
    // 4 KiB minimum - gfx1201 - rounded up to the arena's 2 MiB chunk, vmm.cpp:330-332) has nothing to
    // round on a CUDA card; and the pass-through is what the CPU tests pin (they configure the fake's
    // granularity and the arena must answer exactly it - device_arena_test.cpp's small-granule ranges).
    // The difference is therefore stated, not aligned away.
    f.gran = g;
    f.ok = true;
    std::snprintf(f.why, sizeof f.why, "available on CUDA%d: cuMemAddressReserve/cuMemCreate, %llu KiB chunks", dev,
                  (unsigned long long) (g >> 10));
    return f;
}

}  // namespace

DeviceArenaOps make_pool_ops(int) {
    DeviceArenaOps ops;
    ops.granularity = [](int) -> uint64_t { return 0; };   // no virtual memory: the pointer-table shape
    ops.block_alloc = [](int, size_t bytes) -> void* { return pool_alloc(bytes); };
    ops.block_free = [](void* block, size_t) -> bool { return pool_free(block); };
    return ops;
}

// The VMM ops over facts already queried (REVIEW-RESULT's nit 5: the load queries the card once -
// make_device_arena_ops passes what it asked; make_vmm_ops asks for callers that come straight here).
static DeviceArenaOps vmm_ops_from(int dev, const CudaFacts& f) {
    DeviceArenaOps ops;
    ops.granularity = [f](int) -> uint64_t { return f.ok ? f.gran : 0; };
    if (!f.ok) return ops;   // no virtual memory on this card: the arena takes the pointer-table shape
    const int d = dev >= 0 ? dev : current_dev();
    ops.reserve = [d](int, size_t bytes, void** base) -> bool {
        if (base == nullptr) return false;
        *base = nullptr;
        CUdeviceptr p = 0;
        const CUresult r = api().reserve(&p, bytes, 0, 0, 0);
        if (r != CUDA_SUCCESS) {
            note_err("cuMemAddressReserve (the arena's addresses)", r, bytes);
            return false;
        }
        *base = (void*) (uintptr_t) p;
        return true;
    };
    ops.free_va = [](void* base, size_t bytes) -> bool {
        const CUresult r = api().free_va((CUdeviceptr) (uintptr_t) base, bytes);
        if (r != CUDA_SUCCESS) note_err("cuMemAddressFree", r, bytes);
        return r == CUDA_SUCCESS;
    };
    ops.make = [d](int, size_t bytes) -> uint64_t {
        CUmemGenericAllocationHandle h = 0;
        const CUmemAllocationProp prop = alloc_prop(d);
        const CUresult r = api().create(&h, bytes, &prop, 0);
        if (r != CUDA_SUCCESS) {
            note_err("cuMemCreate (an arena granule)", r, bytes);
            return 0;
        }
        return (uint64_t) h;
    };
    ops.drop = [](uint64_t handle) -> bool {
        const CUresult r = api().release((CUmemGenericAllocationHandle) handle);
        if (r != CUDA_SUCCESS) note_err("cuMemRelease", r, 0);
        return r == CUDA_SUCCESS;
    };
    ops.map = [](void* at, uint64_t handle, size_t bytes) -> bool {
        const CUresult r =
            api().map((CUdeviceptr) (uintptr_t) at, bytes, 0, (CUmemGenericAllocationHandle) handle, 0);
        if (r != CUDA_SUCCESS) {
            note_err("cuMemMap (an arena granule into the range)", r, bytes);
            return false;
        }
        return true;
    };
    ops.unmap = [](void* at, size_t bytes) -> bool {
        const CUresult r = api().unmap((CUdeviceptr) (uintptr_t) at, bytes);
        if (r != CUDA_SUCCESS) note_err("cuMemUnmap", r, bytes);
        return r == CUDA_SUCCESS;
    };
    ops.access = [d](void* at, size_t bytes) -> bool {
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = d;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const CUresult r = api().access((CUdeviceptr) (uintptr_t) at, bytes, &desc, 1);
        if (r != CUDA_SUCCESS) note_err("cuMemSetAccess (a freshly mapped granule)", r, bytes);
        return r == CUDA_SUCCESS;
    };
    // The pool's half, so a card that refuses the VMM path still has a pointer-table shape to fall to.
    ops.block_alloc = [](int, size_t bytes) -> void* { return pool_alloc(bytes); };
    ops.block_free = [](void* block, size_t) -> bool { return pool_free(block); };
    return ops;
}

DeviceArenaOps make_vmm_ops(int dev) { return vmm_ops_from(dev, cuda_facts(dev)); }

DeviceArenaOps make_device_arena_ops(int dev) {
    const CudaFacts f = cuda_facts(dev);   // the card is queried once per load (REVIEW-RESULT's nit 5)
    return f.ok ? vmm_ops_from(dev, f) : make_pool_ops(dev);
}

const char* device_arena_last_error() { return g_last_err; }

std::string device_arena_reason(int dev) { return cuda_facts(dev).why; }

#endif  // HIP / CUDA

}  // namespace saguaro::mem