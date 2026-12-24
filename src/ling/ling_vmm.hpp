// src/ling/ling_vmm.hpp - the driver's virtual-memory calls, taken from the runtime (no link to libcuda), as
// src/core/glm_multi.cu does for GLM's elastic contexts: reserve a context-wide address range for nothing, then
// back it with physical granules as the conversation grows (the growable KV reservation and the give-way expert
// pool of ling_model.cu).  CUDA always had it; since L11 (1.2.9) ROCm's own API grows the same reservations where
// this ROCm ships hipMemCreate / hipMemMap (SAGUARO_LING_HIP_VMM, checked at configure the way saguaro-hy4's,
// saguaro-ik2's and saguaro-glm's growing caches ask - CMakeLists.txt), in the shapes the RX 9070 XT accepted
// for those engines: 2 MiB-step granules (elastic::hip_alloc_step over the driver's minimum), the reservation at
// alignment 0, one allocation per granule mapped at its own offset with the handle held until the give-back, the
// access grant over the reservation's whole backed prefix from its base where the grow extends that prefix (the
// grow's own span behind gaps), fresh granules zeroed before a kernel names them, and every refusal named by
// call + code.  A HIP build without the API keeps the static cudaMalloc caches it always had.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <string>

#include "ling_elastic.hpp"   // (hip_alloc_step: the HIP grow's 2 MiB floor, pure arithmetic)

#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace ling::vmm {

#if !defined(MAYA_USE_HIP)

struct Api {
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

inline const Api& api() {
    static const Api v = [] {
        Api r;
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

inline CUmemAllocationProp prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

/// The recommended granule of this card, 0 when the card or the driver has no virtual memory management.
inline size_t granule(int dev) {
    const Api& v = api();
    int sup = 0;
    if (!v.ok || v.attribute(&sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
        !sup)
        return 0;
    const CUmemAllocationProp p = prop(dev);
    size_t gr = 0;
    if (v.granularity(&gr, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return gr;
}

inline bool available(int dev) { return granule(dev) != 0; }

inline bool reserve(uint64_t* base, size_t va, size_t gran) {
    return api().reserve((CUdeviceptr*) base, va, gran, 0, 0) == CUDA_SUCCESS;
}
inline void addr_free(uint64_t base, size_t va) { api().addr_free((CUdeviceptr) base, va); }

/// One physical granule-sized chunk of `dev`; the handle is 0 when the driver has nothing to give.  The chunk is
/// HELD unmapped: every chunk a grow needs is taken before any of it is mapped (strata's vmm_grow.hpp order - a
/// granule at a time make/map/refill proved only that ONE granule fits while the card promised more than it had).
/// `why` (L11, the HIP port's ask) takes the driver's answer in its own words where it refused; the CUDA path
/// never fills it - its messages are what they were.
inline bool make(int dev, size_t bytes, uint64_t* h, std::string* why = nullptr) {
    (void) why;
    *h = 0;
    const CUmemAllocationProp p = prop(dev);
    CUmemGenericAllocationHandle hd = 0;
    if (api().create(&hd, bytes, &p, 0) != CUDA_SUCCESS) return false;
    *h = (uint64_t) hd;
    return true;
}
inline void release(uint64_t h) {
    if (h != 0) api().release((CUmemGenericAllocationHandle) h);
}

/// Map a held chunk at base+off and make it readable by `dev`; on any failure the mapping is undone and false
/// returned (the chunk itself stays in the caller's hand to release).  `from_base` says the grow extends the
/// reservation's contiguous backed prefix from its base - the CUDA path grants every chunk's own span whatever
/// it says (what it always did); the HIP branch below reads it for the grant form.
inline bool back(int dev, uint64_t base, size_t off, size_t bytes, uint64_t h, bool from_base,
                 std::string* why = nullptr) {
    (void) from_base;
    (void) why;
    const Api& v = api();
    if (v.map((CUdeviceptr) (base + off), bytes, 0, (CUmemGenericAllocationHandle) h, 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc ad{};
    ad.location = prop(dev).location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.access((CUdeviceptr) (base + off), bytes, &ad, 1) != CUDA_SUCCESS) {
        v.unmap((CUdeviceptr) (base + off), bytes);
        return false;
    }
    return true;
}
inline void unback(uint64_t base, size_t off, size_t bytes) { api().unmap((CUdeviceptr) (base + off), bytes); }

#elif defined(SAGUARO_LING_HIP_VMM)

// (L11, PLAN-l11-ling-hip-elastic) the ROCm that ships hipMemCreate / hipMemMap: ROCm's own virtual memory API,
// in the shapes this card accepted for the
// sibling engines: hy4's vmm_granule rule (G12 + G15: the MINIMUM is the support test, a power-of-two
// RECOMMENDED above it wins, every answer floored at elastic::hip_alloc_step - the 9070 XT reports a 4 KiB
// minimum and grows in whole 2 MiB granules), the reservation at alignment 0 (ik2's card row: a
// recommended-aligned reservation lands its offset-0 step and nothing past it; QFN has always asked 0), one
// hipMemCreate / hipMemMap per granule mapped at its own offset with the handle KEPT until the give-back (the
// QFN/GLM pairing - hy4's refused 12-02 grant abutted a mapping whose handle it had already released), ONE
// access grant per freshly mapped granule over the reservation's whole backed prefix from its base where the
// grow extends that prefix (hy4's G16: a grant starting mid-reservation, flush against an existing mapping, was
// refused hip 1 while a grant from the reservation's own base never was; the grow's own span - ik2's / QFN's
// proven run form - behind gaps, where a prefix grant would name unmapped VA), and fresh granules zeroed with a
// blocking memset before a kernel names them (hy4's HIP rule: what the fresh pages hold is nobody's promise).
// Every refusal names the call and hipGetErrorString's answer (ik2's card-row rule).

inline void hip_why(std::string* why, const char* what, int rc, uint64_t bytes, uint64_t off) {
    if (why == nullptr) return;
    char wb[200];
    std::snprintf(wb, sizeof wb, "%s refused: hip %d (%s), %llu KiB at %llu.%03llu MiB", what, rc,
                  hipGetErrorString((hipError_t) rc), (unsigned long long) (bytes >> 10),
                  (unsigned long long) (off >> 20), (unsigned long long) ((off % (1ull << 20)) / 1024));
    *why = wb;
}

/// The granule the reservation and every grow round to (hy4's rule; 0: this GPU cannot do it, the engine keeps
/// its static caches and the startup line says why).
inline size_t granule(int dev) {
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
    const size_t step = (size_t) elastic::hip_alloc_step(min);
    size_t rec = 0;
    if (hipMemGetAllocationGranularity(&rec, &p, hipMemAllocationGranularityRecommended) == hipSuccess && rec >= min &&
        (rec & (rec - 1)) == 0)
        return rec > step ? rec : step;
    hipGetLastError();
    return step;
}

inline bool available(int dev) { return granule(dev) != 0; }

inline bool reserve(uint64_t* base, size_t va, size_t gran) {
    (void) gran;   // (alignment 0: the proven shape, whatever the granule)
    hipDeviceptr_t p = 0;
    if (hipMemAddressReserve(&p, va, 0, 0, 0) != hipSuccess || p == 0) {
        hipGetLastError();
        return false;
    }
    *base = (uint64_t) p;
    return true;
}
inline void addr_free(uint64_t base, size_t va) {
    if (base != 0 && hipMemAddressFree((hipDeviceptr_t) base, va) != hipSuccess) hipGetLastError();
}

/// One physical granule-sized chunk of `dev`, HELD unmapped like the CUDA branch's (every chunk a grow needs is
/// taken before any of it is mapped).
inline bool make(int dev, size_t bytes, uint64_t* h, std::string* why = nullptr) {
    *h = 0;
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    hipMemGenericAllocationHandle_t hd = 0;
    const int rc = hipMemCreate(&hd, bytes, &p, 0);
    if (rc != hipSuccess) {
        hip_why(why, "hipMemCreate", rc, bytes, 0);
        hipGetLastError();
        return false;
    }
    *h = (uint64_t) hd;
    return true;
}
inline void release(uint64_t h) {
    if (h != 0 && hipMemRelease((hipMemGenericAllocationHandle_t) h) != hipSuccess) hipGetLastError();
}

/// Map a held granule at base+off and grant it access; on any failure the mapping is undone and false returned
/// (the chunk itself stays in the caller's hand to release, as the CUDA branch promises).  The grant form:
/// `from_base` (the grow extends the reservation's contiguous backed prefix - a KV/pool region whose every
/// earlier granule stands mapped) grants from the reservation's base over [0, off + bytes), hy4's G16 shape,
/// with the grow's own span as the retry and the form the driver takes remembered per process; a grow behind a
/// gap only ever sees the span form (a prefix grant would name unmapped VA - no card has ever been asked that).
inline bool back(int dev, uint64_t base, size_t off, size_t bytes, uint64_t h, bool from_base,
                 std::string* why = nullptr) {
    int rc = hipMemMap((hipDeviceptr_t) (base + off), bytes, 0, (hipMemGenericAllocationHandle_t) h, 0);
    if (rc != hipSuccess) {
        hip_why(why, "hipMemMap", rc, bytes, off);
        hipGetLastError();
        return false;
    }
    hipMemAccessDesc a{};
    a.location.type = hipMemLocationTypeDevice;
    a.location.id = dev;
    a.flags = hipMemAccessFlagsProtReadWrite;
    static std::atomic<int> g_form{0};   // 0: prefix first, 1: grow's span first (hy4's learning)
    int rc1 = hipSuccess, rc2 = hipSuccess;
    bool tried2 = false;
    if (from_base) {
        if (g_form.load(std::memory_order_relaxed) == 0 || off == 0) {
            rc1 = hipMemSetAccess((hipDeviceptr_t) base, off + bytes, &a, 1);
            if (rc1 != hipSuccess) {
                rc2 = hipMemSetAccess((hipDeviceptr_t) (base + off), bytes, &a, 1);
                tried2 = true;
            }
        } else {
            rc1 = hipMemSetAccess((hipDeviceptr_t) (base + off), bytes, &a, 1);
            if (rc1 != hipSuccess) {
                rc2 = hipMemSetAccess((hipDeviceptr_t) base, off + bytes, &a, 1);
                tried2 = true;
            }
        }
    } else {
        rc1 = hipMemSetAccess((hipDeviceptr_t) (base + off), bytes, &a, 1);
    }
    const bool granted = rc1 == hipSuccess || (tried2 && rc2 == hipSuccess);
    if (granted && rc1 != hipSuccess) {   // (the other form is the one this driver takes: remember, say once)
        if (g_form.load(std::memory_order_relaxed) == 0) g_form.store(1, std::memory_order_relaxed);
        else g_form.store(0, std::memory_order_relaxed);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "ling elastic: HIP%d: hipMemSetAccess took the %s grant (the %s one said hip %d); "
                         "later grows ask it first\n", dev, g_form.load(std::memory_order_relaxed) == 1 ? "grow's span"
                                                                                                       : "whole backed prefix",
                         g_form.load(std::memory_order_relaxed) == 1 ? "whole backed prefix" : "grow's span", rc1);
    }
    if (!granted) {
        hip_why(why, from_base && g_form.load(std::memory_order_relaxed) == 0 ? "hipMemSetAccess on the whole backed prefix"
                                                                              : "hipMemSetAccess on the grow's span",
                rc1, from_base ? off + bytes : bytes, from_base ? 0 : off);
        if (tried2) {
            std::string w2;
            hip_why(&w2, "and on the other grant form", rc2, from_base ? bytes : off + bytes, from_base ? off : 0);
            if (why != nullptr) *why += ", " + w2;
        }
        hipGetLastError();
        if (hipMemUnmap((hipDeviceptr_t) (base + off), bytes) != hipSuccess) hipGetLastError();
        return false;
    }
    // what the fresh pages hold is nobody's promise: zero this granule before a kernel can name it (hy4's HIP
    // rule; the grow runs ahead of every launch that names these positions, and nothing in flight can reach VA
    // it never had).  The memset is a device call: take the reservation's own GPU, whatever the caller had
    // current, and the blocking kind - every engine stream here is non-blocking, so the wait is what guarantees
    // the granule is zero when a kernel first names it, and it costs one wait per granule of a grow.
    if (hipSetDevice(dev) != hipSuccess) hipGetLastError();
    const int ms = hipMemset((char*) (base + off), 0, bytes);
    if (ms != hipSuccess) {
        hip_why(why, "hipMemset after the map", ms, bytes, off);
        hipGetLastError();
        if (hipMemUnmap((hipDeviceptr_t) (base + off), bytes) != hipSuccess) hipGetLastError();
        return false;
    }
    return true;
}
inline void unback(uint64_t base, size_t off, size_t bytes) {
    // one hipMemUnmap per allocation (on ROCm one mapping IS one allocation - ik2's batch 6 row: a span across
    // mappings is refused whole); the handle rides with it in the caller's release
    if (hipMemUnmap((hipDeviceptr_t) (base + off), bytes) != hipSuccess) hipGetLastError();
}

#else  // MAYA_USE_HIP without SAGUARO_LING_HIP_VMM: this ROCm has no hipMemCreate / hipMemMap

// granule() returning 0 is the gate (ling_model.cu's elastic gate reads it), so nothing on this path ever
// reaches these; they exist because ling_model.cu calls them unconditionally and CMake builds saguaro-ling
// from it on HIP too - without the stubs the HIP compile breaks on the call sites, not on the gate.  The
// engine keeps the static cudaMalloc caches it always had on AMD, as before 1.2.9.
inline size_t granule(int) { return 0; }
inline bool available(int) { return false; }
inline bool reserve(uint64_t*, size_t, size_t) { return false; }
inline void addr_free(uint64_t, size_t) {}
inline bool make(int, size_t, uint64_t*, std::string* = nullptr) { return false; }
inline void release(uint64_t) {}
inline bool back(int, uint64_t, size_t, size_t, uint64_t, bool, std::string* = nullptr) { return false; }
inline void unback(uint64_t, size_t, size_t) {}

#endif

}  // namespace ling::vmm
