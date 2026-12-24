#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/vmm.hpp"
#include "saguaro_qfn/core/window_guard.hpp"
#include "saguaro_qfn/core/vmm_exit.hpp"   // P124e round 9 (manager card): do not call a torn-down runtime at exit

#if !defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906) && !defined(SAGUARO_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <mutex>

namespace strata::core {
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
    decltype(&cuGetErrorString) err_str = nullptr;   // P124e round 6: optional - the failure line reads better with it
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

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        a.ok = resolve("cuDeviceGetAttribute", a.attr) && resolve("cuMemGetAllocationGranularity", a.granularity) &&
               resolve("cuMemAddressReserve", a.reserve) && resolve("cuMemAddressFree", a.free_va) &&
               resolve("cuMemCreate", a.create) && resolve("cuMemRelease", a.release) && resolve("cuMemMap", a.map) &&
               resolve("cuMemUnmap", a.unmap) && resolve("cuMemSetAccess", a.access);
        (void) resolve("cuGetErrorString", a.err_str);   // optional: the failure line names the driver's words with it
        // P124e (round 9, manager card): arm the exit watch HERE - long after the runtime's own atexit teardown is
        // registered, so the LIFO runs it first: once the process is leaving, release() and vmm_chunk_free() below
        // let their chunks go instead of calling into a runtime that may already be gone (the round-8 core).
        vmm_arm_exit_watch();
    });
    return a;
}

// P124e (round 6, manager card): a driver-API refusal leaves the runtime's error state CLEAN, so the follow grow's
// "could not be mapped: no error" was cudaGetLastError() saying nothing about the cuMemCreate/cuMemMap that failed.
// Every failing call here records itself (this thread's last one) for vmm_last_error(); the grow's failure line
// prints it with the bytes asked, the card's free memory and what the expert cache gave.
thread_local char g_last_err[192] = "";
void note_err(const char* what, CUresult r, uint64_t bytes) {
    const char* s = nullptr;
    if (api().err_str != nullptr) (void) api().err_str(r, &s);
    if (s == nullptr) {
        std::snprintf(g_last_err, sizeof g_last_err, "%s failed: CUresult %d (%llu bytes)", what, (int) r,
                      (unsigned long long) bytes);
        return;
    }
    std::snprintf(g_last_err, sizeof g_last_err, "%s failed: %s (%llu bytes)", what, s, (unsigned long long) bytes);
}

// per device (a layer split's stages each map their own): VMM support and the chunk size, looked up once
constexpr int kMaxDev = 64;
struct Dev {
    std::once_flag once;
    bool ok = false;
    uint64_t gran = 0;
    char why[192] = "not queried";   // P124e round 5: what the lookup decided, for the load's one line
};
Dev* dev_slot(int dev) {
    static Dev* d = new Dev[kMaxDev];
    return &d[dev];
}
const Dev* dev_info(int dev) {
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    if (dev < 0 || dev >= kMaxDev) return nullptr;
    Dev& x = *dev_slot(dev);
    std::call_once(x.once, [&x, dev] {
        const Api& a = api();
        if (!a.ok) {
            std::snprintf(x.why, sizeof x.why, "the CUDA driver's virtual-memory entry points did not resolve");
            return;
        }
        int vmm = 0;
        if (a.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev) != CUDA_SUCCESS || !vmm) {
            std::snprintf(x.why, sizeof x.why, "CUDA%d does not report virtual memory management support", dev);
            return;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        size_t g = 0;
        if (a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) {
            std::snprintf(x.why, sizeof x.why, "the VMM chunk-granularity query failed on CUDA%d", dev);
            return;
        }
        x.gran = g;
        x.ok = true;
        std::snprintf(x.why, sizeof x.why, "available on CUDA%d: cuMemAddressReserve/cuMemCreate, %llu KiB chunks",
                      dev, (unsigned long long) (g >> 10));
    });
    return x.ok ? &x : nullptr;
}
int current_dev() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess ? d : -1;
}

}  // namespace

const char* vmm_last_error() { return g_last_err; }

bool vmm_available(int dev) { return dev_info(dev) != nullptr; }
const char* vmm_reason(int dev) {
    (void) dev_info(dev);   // (the lookup writes the why even when it fails; it is the one line's reason)
    int d = dev;
    if (d < 0) d = current_dev();
    if (d < 0 || d >= kMaxDev) return "no current CUDA device";
    return dev_slot(d)->why;
}
uint64_t vmm_granularity(int dev) {
    const Dev* d = dev_info(dev);
    return d ? d->gran : 0;
}

VmmChunk vmm_chunk_new(int dev) {
    if (dev < 0) dev = current_dev();
    const Dev* d = dev_info(dev);
    if (d == nullptr) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUmemGenericAllocationHandle h = 0;
    if (const CUresult r = api().create(&h, (size_t) d->gran, &prop, 0); r != CUDA_SUCCESS) {
        note_err("cuMemCreate (a VMM chunk)", r, d->gran);
        return 0;
    }
    // p2-route-allocs (MEM-1): the driver-API chunk is recorded in the Ledger through the route - the raw
    // cuMemCreate call is behind a resolved function pointer, so the text lint cannot see it; the handle
    // doubles as the tracked pointer (a driver handle is never a process pointer), and vmm_chunk_free
    // un-records it with the bytes and tag stored here. The ambient Scope (kv / experts) tags the owner.
    strata::mem_route::track_alloc((void*) (uintptr_t) h, strata::mem_route::Where::device, dev,
                                   strata::mem_route::kNoNode, d->gran, strata::mem_route::ambient_tag());
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    // P124e round 9: at exit the physical chunk is the kernel's to reclaim - the CUDA runtime may already be
    // gone by the time a static pool lets its chunks go (the driver entry points outlive it, its internals do not).
    if (h == 0 || vmm_exiting()) return;
    if (api().ok) {
        const CUresult r = api().release((CUmemGenericAllocationHandle) h);
        if (r == CUDA_SUCCESS) strata::mem_route::track_free((void*) (uintptr_t) h);
    }
}

bool VmmRange::reserve(uint64_t bytes, int dev) {
    release();
    if (dev < 0) dev = current_dev();
    const Dev* d = dev_info(dev);
    if (d == nullptr || bytes == 0) return false;
    const uint64_t n = (bytes + d->gran - 1) / d->gran;
    CUdeviceptr p = 0;
    if (const CUresult r = api().reserve(&p, (size_t) (n * d->gran), 0, 0, 0); r != CUDA_SUCCESS) {
        note_err("cuMemAddressReserve (the elastic range's addresses)", r, n * d->gran);
        return false;
    }
    base_ = (unsigned long long) p;
    gran_ = d->gran;
    dev_ = dev;
    h_.assign((size_t) n, 0);
    va_log("reserve", dev, (uint64_t) base_, (uint64_t) n * gran_, va_tag_);   // (SAGUARO_DEBUG_VA)
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    // P124e round 9 (manager card): the static pool vectors run their destructors in __run_exit_handlers AFTER
    // the runtime tore itself down - the round-8 core is exactly this function's unmap/free calls landing on a
    // null pointer inside the runtime.  At exit, drop the bookkeeping and leave the range to the kernel.
    if (vmm_exiting()) { base_ = 0; h_.clear(); return; }
    va_log("release", dev_, (uint64_t) base_, (uint64_t) chunks() * gran_, va_tag_);   // (SAGUARO_DEBUG_VA)
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    api().free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * gran_));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    if (const CUresult r =
            api().map((CUdeviceptr) (base_ + (uint64_t) i * gran_), (size_t) gran_, 0, (CUmemGenericAllocationHandle) h,
                      0);
        r != CUDA_SUCCESS) {
        note_err("cuMemMap (a chunk into the elastic range)", r, gran_);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev_;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult r =
        api().access((CUdeviceptr) (base_ + (uint64_t) lo * gran_), (size_t) ((uint64_t) (hi - lo) * gran_), &d, 1);
    if (r != CUDA_SUCCESS) note_err("cuMemSetAccess (the freshly mapped run)", r, (uint64_t) (hi - lo) * gran_);
    return r == CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (api().unmap((CUdeviceptr) (base_ + (uint64_t) i * gran_), (size_t) gran_) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    va_log("unmap", dev_, (uint64_t) base_ + (uint64_t) i * gran_, gran_, va_tag_);   // (SAGUARO_DEBUG_VA)
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (SAGUARO_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    char why[192] = "not queried";   // P124e round 5: what the check decided, for the load's one line
};
// P124e (round 6, manager card): what the last failing call of this thread said, for vmm_last_error() - the same
// discipline as the CUDA branch, where a driver-API refusal leaves cudaGetLastError() clean.
thread_local char g_last_err[192] = "";
void fail(const char* what, hipError_t e) {
    std::snprintf(g_last_err, sizeof g_last_err, "%s failed: %s", what, hipGetErrorString(e));   // P124e round 6: vmm_last_error()
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "saguaro: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        // P124e (round 9, manager card): arm the exit watch at the first VMM use - here that is long after the
        // HIP runtime registered its own teardown, so atexit's LIFO runs ours first: the static pool vectors'
        // ~VmmRange must then skip hipMemUnmap/hipMemRelease/hipMemAddressFree (the round-8 SIGSEGV was exactly
        // that call into a torn-down libamdhip64).
        vmm_arm_exit_watch();
        const char* off = std::getenv("SAGUARO_HIP_VMM");
        if (off != nullptr && off[0] == '0') {
            std::snprintf(a.why, sizeof a.why, "SAGUARO_HIP_VMM=0 turned the HIP virtual memory off");
            return;
        }
        if (hipGetDevice(&a.dev) != hipSuccess) {
            (void) hipGetLastError();
            std::snprintf(a.why, sizeof a.why, "HIP: no current device to ask about virtual memory");
            return;
        }
        int vmm = 0;
        const hipError_t ae = hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev);
        if (ae != hipSuccess || !vmm) {
            (void) hipGetLastError();
            std::snprintf(a.why, sizeof a.why,
                          "HIP: hipDeviceAttributeVirtualMemoryManagementSupported %s on this card",
                          ae != hipSuccess ? "failed" : "says it does not do virtual memory");
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            std::snprintf(a.why, sizeof a.why, "HIP: hipMemGetAllocationGranularity failed on this card");
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
        std::snprintf(a.why, sizeof a.why, "available: hipMemAddressReserve/hipMemCreate, %llu MiB chunks",
                      (unsigned long long) (a.gran >> 20));
    });
    return a;
}
}  // namespace

const char* vmm_last_error() { return g_last_err; }

bool vmm_available(int) { return api().ok; }
const char* vmm_reason(int) { return api().why; }
uint64_t vmm_granularity(int) { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new(int) {
    const Api& a = api();
    if (!a.ok) return 0;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    // p2-route-allocs (MEM-1): as the CUDA branch - the hipMemCreate chunk is recorded through the route,
    // the handle doubles as the tracked pointer, vmm_chunk_free un-records it.
    strata::mem_route::track_alloc((void*) (uintptr_t) h, strata::mem_route::Where::device, a.dev,
                                   strata::mem_route::kNoNode, a.gran, strata::mem_route::ambient_tag());
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0 || vmm_exiting()) return;   // (round 9: at exit the runtime may already be gone - see vmm_exit.hpp)
    if (api().ok) {
        const hipError_t e = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
        if (e == hipSuccess) strata::mem_route::track_free((void*) (uintptr_t) h);
    }
}

bool VmmRange::reserve(uint64_t bytes, int) {   // (one device under HIP)
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    gran_ = a.gran;
    dev_ = a.dev;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    va_log("reserve", a.dev, (uint64_t) base_, (uint64_t) n * a.gran, va_tag_);   // (SAGUARO_DEBUG_VA)
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    // P124e round 9 (manager card): this is the function the round-8 core died in - a static pool's ~VmmRange,
    // run by __run_exit_handlers after the HIP runtime tore itself down (#3 here, #4 ~vector<ScoresPool>).
    // At exit the addresses and chunks are the kernel's; leave them and return with no HIP call.
    if (vmm_exiting()) { base_ = 0; h_.clear(); return; }
    const Api& a = api();
    va_log("release", dev_, (uint64_t) base_, (uint64_t) chunks() * gran_, va_tag_);   // (SAGUARO_DEBUG_VA)
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

// ROCm maps these chunks through a call that does not flush the GPU's translations: a shader launched within about 1 ms
// still held "not mapped" for the new pages and faulted (RX 9070 XT, ROCm 7.1; a device sync does not help).  Freeing a
// host buffer unmaps it through the driver's other path, which flushes them and waits.
bool VmmRange::flush_translations() {
    void* p = nullptr;
    hipError_t e = strata::mem_route::routed_hipHostMalloc(&p, 4096, 0);
    if (e == hipSuccess) e = strata::mem_route::routed_hipHostFree(p);
    if (e != hipSuccess) fail("the translation flush after a map", e);
    return e == hipSuccess;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi) && flush_translations()) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    SAGUARO_GUARD_WAIT("hipMemUnmap");   // (it waits for the card: window_guard.hpp)
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    va_log("unmap", dev_, (uint64_t) base_ + (uint64_t) i * gran_, gran_, va_tag_);   // (SAGUARO_DEBUG_VA)
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available(int) { return false; }
const char* vmm_reason(int) { return "this build has no virtual memory (Metal, gfx906 or ROCm older than 6)"; }
const char* vmm_last_error() { return "this build has no virtual memory (Metal, gfx906 or ROCm older than 6)"; }
uint64_t vmm_granularity(int) { return 0; }
VmmChunk vmm_chunk_new(int) { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t, int) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
