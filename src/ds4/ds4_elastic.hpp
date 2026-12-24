// src/ds4/ds4_elastic.hpp - elastic KV (PLAN-ds4-elastic; on by default where the cards can take, DS4_ELASTIC_CONV
// forces either way): every conversation's compressed KV and index keys are virtual reservations of their whole
// context, backed from their start a granule at a time as the conversation writes it, out of a pool of granules made
// at load (before the experts take the rest of VRAM) and grown with the tail slots the cards give back
// (DS4_ELASTIC_TAKE).  The driver's virtual memory calls come from the runtime (no link to libcuda), as GLM's.
// (PLAN-bl22-ds4-elastic-hip: on HIP the same pool runs on ROCm's own virtual memory API - hipMemAddressReserve /
// hipMemCreate / hipMemMap / hipMemSetAccess - where this ROCm ships them (SAGUARO_DS4_HIP_VMM, checked at
// configure the way the sibling engines' growing caches ask); where it does not, or a card's driver does not
// manage virtual memory, the pool refuses and every conversation's KV is allocated whole, as it always was.)
#pragma once

#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "ds4_elastic_hip.hpp"   // (the HIP port's pure arithmetic: hip_alloc_step, vram_grant_bytes)

namespace maya::ds4::elastic {

#if !defined(MAYA_USE_HIP)
struct Vmm {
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
inline const Vmm& vmm() {
    static const Vmm v = [] {
        Vmm r;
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
inline size_t granule(int dev) {
    const Vmm& v = vmm();
    int sup = 0;
    if (!v.ok || v.attribute(&sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || !sup)
        return 0;
    const CUmemAllocationProp p = prop(dev);
    size_t g = 0;
    return v.granularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS ? g : 0;
}

struct Pool {
    struct Buf {   // one conversation's rows of one source on one device: rows [0, rows(tokens)) backed
        int di = 0;
        CUdeviceptr va = 0;
        size_t cap = 0, rb = 0;   // its reservation's bytes; a row's
        int64_t ratio = 1, max_rows = 0;
        std::vector<CUmemGenericAllocationHandle> h;   // granule i -> its handle
        size_t bytes_for(int64_t tokens) const {
            const int64_t rows = std::min<int64_t>(max_rows, tokens / ratio + 1);
            return (size_t) rows * rb;
        }
    };
    struct Seq {
        std::vector<Buf> b;
        int64_t tokens = 0;   // what every buffer backs
    };
    std::vector<int> ids;                                        // [device index] the CUDA device
    std::vector<std::vector<CUmemGenericAllocationHandle>> idle;  // [device index] granules no buffer holds
    std::vector<size_t> made;                                    // [device index] granules made at load
    std::vector<size_t> taken_in;                                // [device index] tail granules given to it (DS4_ELASTIC_TAKE)
    std::vector<Seq> seqs;                                       // [conversation] (0: none - its own memory)
    size_t gran = 0;

    // the devices' common granule (0: no virtual memory on one of them - the caller allocates as before)
    bool init(const std::vector<int>& dev_ids, int n_seqs) {
        ids = dev_ids;
        for (int id : ids) {
            const size_t g = granule(id);
            if (g == 0) return false;
            gran = std::max(gran, g);
        }
        idle.assign(ids.size(), {});
        made.assign(ids.size(), 0);
        taken_in.assign(ids.size(), 0);
        seqs.assign((size_t) n_seqs, Seq{});
        return gran > 0;
    }
    size_t up(size_t b) const { return (b + gran - 1) / gran * gran; }
    // conversation s's buffer for `max_rows` rows of rb bytes (one row every `ratio` positions) on device di: its
    // address, nothing backed yet (0: no address space)
    uint8_t* add(int s, int di, size_t rb, int64_t ratio, int64_t max_rows) {
        Buf b;
        b.di = di;
        b.rb = rb;
        b.ratio = std::max<int64_t>(1, ratio);
        b.max_rows = max_rows;
        b.cap = up((size_t) max_rows * rb);
        if (vmm().reserve(&b.va, b.cap, gran, 0, 0) != CUDA_SUCCESS) return nullptr;
        seqs[(size_t) s].b.push_back(std::move(b));
        return (uint8_t*) seqs[(size_t) s].b.back().va;
    }
    // device di's pool: `bytes` more, in granules (false: the device has no more memory)
    bool fill(int di, size_t bytes) {
        const CUmemAllocationProp p = prop(ids[(size_t) di]);
        for (size_t n = up(bytes) / gran; n > 0; --n) {
            CUmemGenericAllocationHandle h = 0;
            if (vmm().create(&h, gran, &p, 0) != CUDA_SUCCESS) return false;
            idle[(size_t) di].push_back(h);
            ++made[(size_t) di];
        }
        return true;
    }
    // granules device di still lacks for conversation s to back `tokens`
    size_t lack(int s, int di, int64_t tokens) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b)
            if (b.di == di) {
                const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
                if (want > b.h.size()) n += want - b.h.size();
            }
        return n;
    }
    bool can(int s, int64_t tokens) const {
        for (size_t di = 0; di < ids.size(); ++di)
            if (lack(s, (int) di, tokens) > idle[di].size()) return false;
        return true;
    }
    // conversation s backed to `tokens` positions, its new granules zeroed (false: a device's pool is short or a call
    // failed - what was mapped stays, a later grow or release takes it as it is)
    bool grow(int s, int64_t tokens, size_t& added) {
        added = 0;
        Seq& q = seqs[(size_t) s];
        if (tokens <= q.tokens) return true;
        if (!can(s, tokens)) return false;
        const Vmm& v = vmm();
        for (Buf& b : q.b) {
            const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
            const CUmemAllocationProp p = prop(ids[(size_t) b.di]);
            CUmemAccessDesc ad{};
            ad.location = p.location;
            ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (b.h.size() < want && cudaSetDevice(ids[(size_t) b.di]) != cudaSuccess) return false;
            while (b.h.size() < want) {
                auto& pool = idle[(size_t) b.di];
                const CUmemGenericAllocationHandle h = pool.back();
                const CUdeviceptr at = b.va + b.h.size() * gran;
                if (v.map(at, gran, 0, h, 0) != CUDA_SUCCESS) return false;
                if (v.access(at, gran, &ad, 1) != CUDA_SUCCESS ||
                    cudaMemsetAsync((void*) at, 0, gran, 0) != cudaSuccess) {
                    v.unmap(at, gran);
                    return false;
                }
                pool.pop_back();
                b.h.push_back(h);
                added += gran;
            }
            if (cudaStreamSynchronize(0) != cudaSuccess) return false;
        }
        q.tokens = tokens;
        return true;
    }
    // every granule of conversation s back to its pool (the caller has nothing in flight that reads it)
    size_t release(int s) {
        Seq& q = seqs[(size_t) s];
        size_t freed = 0;
        for (Buf& b : q.b) {
            while (!b.h.empty()) {
                vmm().unmap(b.va + (b.h.size() - 1) * gran, gran);
                idle[(size_t) b.di].push_back(b.h.back());
                b.h.pop_back();
                freed += gran;
            }
        }
        q.tokens = 0;
        return freed;
    }
    size_t held(int s) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b) n += b.h.size() * gran;
        return n;
    }
    size_t idle_bytes() const {
        size_t n = 0;
        for (const auto& p : idle) n += p.size() * gran;
        return n;
    }
    size_t made_bytes() const {
        size_t n = 0;
        for (size_t m : made) n += m * gran;
        return n;
    }
    // what the pool owns now: its own granules and the tails' given to it; what the conversations hold of it
    size_t total_bytes() const {
        size_t n = made_bytes();
        for (size_t m : taken_in) n += m * gran;
        return n;
    }
    size_t held_dev(int di) const {
        size_t n = 0;
        for (const Seq& q : seqs)
            for (const Buf& b : q.b)
                if (b.di == di) n += b.h.size();
        return n;
    }
    // the books against the granules (empty: they agree): per device, owned = idle + held by the conversations; and
    // every handle in one place only - a tail's mapped granules, a conversation's, the free list
    std::string audit() const {
        std::string err;
        std::vector<CUmemGenericAllocationHandle> all;
        for (size_t di = 0; di < ids.size(); ++di) {
            const size_t own = made[di] + taken_in[di], held = held_dev((int) di);
            if (idle[di].size() + held != own)
                err += " CUDA" + std::to_string(ids[di]) + ": owns " + std::to_string(own) + " granules, " +
                       std::to_string(idle[di].size()) + " free + " + std::to_string(held) + " held;";
            all.insert(all.end(), idle[di].begin(), idle[di].end());
        }
        for (const Seq& q : seqs)
            for (const Buf& b : q.b) all.insert(all.end(), b.h.begin(), b.h.end());
        for (const Tail& t : tails)
            for (CUmemGenericAllocationHandle h : t.h)
                if (h != 0) all.push_back(h);
        std::sort(all.begin(), all.end());
        for (size_t i = 1; i < all.size(); ++i)
            if (all[i] == all[i - 1]) {
                err += " a granule in two places;";
                break;
            }
        return err;
    }
    // DS4_ELASTIC_TAKE: a card's expert tail in granules of its own (Tail::h[i]: 0 while given to the conversations)
    struct Tail {
        CUdeviceptr va = 0;
        size_t bytes = 0;
        std::vector<CUmemGenericAllocationHandle> h;
    };
    std::vector<Tail> tails;   // [device index] (va 0: a plain allocation, nothing taken)
    // device di's tail: `bytes` of address space, every granule backed and zeroed (null: no memory / no address space)
    uint8_t* tail_alloc(int di, size_t bytes) {
        if (tails.size() < ids.size()) tails.resize(ids.size());
        Tail& t = tails[(size_t) di];
        const Vmm& v = vmm();
        t.bytes = up(bytes);
        if (v.reserve(&t.va, t.bytes, gran, 0, 0) != CUDA_SUCCESS) {
            t.va = 0;
            return nullptr;
        }
        t.h.assign(t.bytes / gran, 0);
        const CUmemAllocationProp p = prop(ids[(size_t) di]);
        for (size_t i = 0; i < t.h.size(); ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (v.create(&h, gran, &p, 0) != CUDA_SUCCESS || !map_at(di, t.va + i * gran, h)) {
                if (h != 0) v.release(h);
                return nullptr;   // (the destructor frees what was made)
            }
            t.h[i] = h;
        }
        if (cudaSetDevice(ids[(size_t) di]) != cudaSuccess || cudaMemset((void*) t.va, 0, t.bytes) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess)
            return nullptr;
        return (uint8_t*) t.va;
    }
    bool map_at(int di, CUdeviceptr at, CUmemGenericAllocationHandle h) const {
        const Vmm& v = vmm();
        const CUmemAllocationProp p = prop(ids[(size_t) di]);
        CUmemAccessDesc ad{};
        ad.location = p.location;
        ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (v.map(at, gran, 0, h, 0) != CUDA_SUCCESS) return false;
        if (v.access(at, gran, &ad, 1) != CUDA_SUCCESS) {
            v.unmap(at, gran);
            return false;
        }
        return true;
    }
    // tail granule i of device di to the conversations' pool (the caller: nothing in flight reads it)
    bool tail_give(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        if (t.h[i] == 0 || vmm().unmap(t.va + i * gran, gran) != CUDA_SUCCESS) return false;
        idle[(size_t) di].push_back(t.h[i]);
        t.h[i] = 0;
        ++taken_in[(size_t) di];
        return true;
    }
    // a free granule of the pool back into tail granule i (its bytes as they were left: the caller copies them in)
    bool tail_take_back(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        auto& pool = idle[(size_t) di];
        if (t.h[i] != 0 || pool.empty() || !map_at(di, t.va + i * gran, pool.back())) return false;
        t.h[i] = pool.back();
        pool.pop_back();
        --taken_in[(size_t) di];
        return true;
    }
    ~Pool() {
        const Vmm& v = vmm();
        if (!v.ok) return;
        for (Tail& t : tails) {
            for (size_t i = 0; i < t.h.size(); ++i)
                if (t.h[i] != 0) {
                    v.unmap(t.va + i * gran, gran);
                    v.release(t.h[i]);
                }
            if (t.va != 0) v.addr_free(t.va, t.bytes);
        }
        for (size_t s = 0; s < seqs.size(); ++s) release((int) s);
        for (Seq& q : seqs)
            for (Buf& b : q.b)
                if (b.va != 0) v.addr_free(b.va, b.cap);
        for (auto& p : idle)
            for (CUmemGenericAllocationHandle h : p) v.release(h);
    }
};
#elif defined(SAGUARO_DS4_HIP_VMM)
// (PLAN-bl22-ds4-elastic-hip) the same pool on ROCm's own virtual memory API - hipMemAddressReserve / hipMemCreate /
// hipMemMap / hipMemSetAccess - in the shapes the sibling engines' AMD runs proved (src/core/glm_multi.cu's HIP
// elastic over src/hy4/hy4_model.cu's G12/G16 and src/ling/ling_vmm.hpp's L11 port, ik2's card row): the
// reservation at alignment 0 (a recommended-aligned reservation lands its offset-0 step and nothing past it; QFN
// has always asked 0), one hipMemCreate per granule with the handle KEPT until the give-back (the granule is the
// pool's unit of account - the free list, audit() and the tail's given granules all count handles; the QFN/GLM
// pairing: hy4's refused 12-02 grant abutted a mapping whose handle it had already released), ONE access grant per
// freshly mapped run over the reservation's whole backed prefix from its base where the run extends that prefix
// (hy4's G16, elastic::vram_grant_bytes), with the run's own span as the retry and the form a driver takes
// remembered per process and said once (hy4's learning) - and every run this pool maps extends its reservation's
// contiguous backed prefix from its base (grow maps a granule at a time from 0 and release gives from the top; the
// tail is given from its top - el_take's descending a - and taken back from its bottom - el_give_back's ascending
// a), so the prefix grant never names unmapped VA here.  Fresh granules are zeroed with the blocking kind before a
// kernel names them (hy4's HIP rule: every engine stream here is non-blocking, so the wait is what guarantees the
// granule is zero when a kernel first names it), and every refusal is named by call + hipGetErrorString's answer
// on stderr (ik2's card-row rule: a VMM refusal leaves the runtime's last error clean - the 12-01 sweep's lesson -
// and the pool's API has no place for the driver's words the way the callers' err strings do on CUDA).  The
// granule (hy4's G12/G15 rule over elastic::hip_alloc_step - the 2 MiB floor the sibling engines never go under,
// pinned by tests/ds4_elastic_test.cpp): the driver's MINIMUM is the support test along with
// hipDeviceAttributeVirtualMemoryManagementSupported, a power-of-two RECOMMENDED above it wins.  A GPU whose
// driver does not manage virtual memory: hip_granule says 0, init refuses, and every conversation's KV is
// allocated whole - el_open's NOTE is the one message, as on a CUDA card without virtual memory.

// what the driver's last answer was, in its own words, on stderr: hy4's hip_why - the call, hipGetErrorString's
// answer, the bytes and where
inline void hip_why(int dev, const char* what, int rc, uint64_t bytes, uint64_t off) {
    char wb[224];
    std::snprintf(wb, sizeof wb, "saguaro ds4: elastic: HIP%d: %s refused: hip %d (%s), %llu KiB at %llu.%03llu MiB",
                  dev, what, rc, hipGetErrorString((hipError_t) rc), (unsigned long long) (bytes >> 10),
                  (unsigned long long) (off >> 20), (unsigned long long) ((off % (1ull << 20)) / 1024));
    std::fprintf(stderr, "%s\n", wb);
}

// the granule this pool rounds every reservation and grow to (hy4's G12/G15 rule; 0: this GPU's driver does not
// manage virtual memory - init refuses then, and the conversations' KV stands whole)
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

// the G16 grant over a freshly mapped run of [base + off, base + off + bytes): prefix-first from the reservation's
// base over the run's whole backed prefix where the run extends it (every run this pool maps does), the run's own
// span as the retry (a grant that would name unmapped VA is never tried - off 0 has only the one form), the form a
// driver takes remembered per process and said once (hy4's learning, glm_multi.cu's copy)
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
            std::fprintf(stderr, "saguaro ds4: elastic: HIP%d: hipMemSetAccess took the %s grant (the %s one said hip %d); "
                         "later grows ask it first\n", dev, prefix_first ? "run's span" : "whole backed prefix",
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

// the run's fresh bytes zeroed before a kernel can name them (hy4's HIP rule: the blocking kind - every engine
// stream here is non-blocking, so the wait is what guarantees the bytes are zero when a kernel first names them;
// the reservation's own GPU, whatever the caller had current)
inline bool hip_zero(int dev, uint64_t base, size_t off, size_t bytes) {
    if (hipSetDevice(dev) != hipSuccess) hipGetLastError();
    const int ms = hipMemset((void*) (uintptr_t) (base + off), 0, bytes);
    if (ms != hipSuccess) {
        hip_why(dev, "hipMemset after the map", ms, bytes, off);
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
// a reservation at alignment 0 (the proven shape, whatever the granule; the device is bound at hipMemCreate - the
// range itself is deviceless, dev only names a refusal); 0: no address space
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
// one hipMemMap per granule at its own offset (on ROCm one mapping IS one allocation - ik2's batch 6 rule: the
// give-back's unmaps are the same units, and a span across mappings is refused whole)
inline bool hip_map(int dev, uint64_t base, size_t off, size_t bytes, uint64_t h) {
    const int rc = hipMemMap((hipDeviceptr_t) (uintptr_t) (base + off), bytes, 0,
                             (hipMemGenericAllocationHandle_t) h, 0);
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

struct Pool {
    struct Buf {   // one conversation's rows of one source on one device: rows [0, rows(tokens)) backed
        int di = 0;
        uintptr_t va = 0;
        size_t cap = 0, rb = 0;   // its reservation's bytes; a row's
        int64_t ratio = 1, max_rows = 0;
        std::vector<uint64_t> h;   // granule i -> its handle
        size_t bytes_for(int64_t tokens) const {
            const int64_t rows = std::min<int64_t>(max_rows, tokens / ratio + 1);
            return (size_t) rows * rb;
        }
    };
    struct Seq {
        std::vector<Buf> b;
        int64_t tokens = 0;   // what every buffer backs
    };
    std::vector<int> ids;                                        // [device index] the GPU
    std::vector<std::vector<uint64_t>> idle;  // [device index] granules no buffer holds
    std::vector<size_t> made;                                    // [device index] granules made at load
    std::vector<size_t> taken_in;                                // [device index] tail granules given to it (DS4_ELASTIC_TAKE)
    std::vector<Seq> seqs;                                       // [conversation] (0: none - its own memory)
    size_t gran = 0;

    // the devices' common granule (0: no virtual memory on one of them - the caller allocates as before)
    bool init(const std::vector<int>& dev_ids, int n_seqs) {
        ids = dev_ids;
        for (int id : ids) {
            const size_t g = hip_granule(id);
            if (g == 0) return false;
            gran = std::max(gran, g);
        }
        idle.assign(ids.size(), {});
        made.assign(ids.size(), 0);
        taken_in.assign(ids.size(), 0);
        seqs.assign((size_t) n_seqs, Seq{});
        return gran > 0;
    }
    size_t up(size_t b) const { return (b + gran - 1) / gran * gran; }
    // conversation s's buffer for `max_rows` rows of rb bytes (one row every `ratio` positions) on device di: its
    // address, nothing backed yet (0: no address space)
    uint8_t* add(int s, int di, size_t rb, int64_t ratio, int64_t max_rows) {
        Buf b;
        b.di = di;
        b.rb = rb;
        b.ratio = std::max<int64_t>(1, ratio);
        b.max_rows = max_rows;
        b.cap = up((size_t) max_rows * rb);
        b.va = hip_reserve(ids[(size_t) di], b.cap);
        if (b.va == 0) return nullptr;
        seqs[(size_t) s].b.push_back(std::move(b));
        return (uint8_t*) seqs[(size_t) s].b.back().va;
    }
    // device di's pool: `bytes` more, in granules (false: the device has no more memory)
    bool fill(int di, size_t bytes) {
        for (size_t n = up(bytes) / gran; n > 0; --n) {
            const uint64_t h = hip_create(ids[(size_t) di], gran);
            if (h == 0) return false;
            idle[(size_t) di].push_back(h);
            ++made[(size_t) di];
        }
        return true;
    }
    // granules device di still lacks for conversation s to back `tokens`
    size_t lack(int s, int di, int64_t tokens) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b)
            if (b.di == di) {
                const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
                if (want > b.h.size()) n += want - b.h.size();
            }
        return n;
    }
    bool can(int s, int64_t tokens) const {
        for (size_t di = 0; di < ids.size(); ++di)
            if (lack(s, (int) di, tokens) > idle[di].size()) return false;
        return true;
    }
    // conversation s backed to `tokens` positions, its new granules zeroed (false: a device's pool is short or a
    // call failed - a buffer's run of this grow is all or nothing, its handles back in the free list: an earlier
    // buffer's growth stays, as on CUDA, and no mapped-but-ungranted row is left for a kernel to fault on)
    bool grow(int s, int64_t tokens, size_t& added) {
        added = 0;
        Seq& q = seqs[(size_t) s];
        if (tokens <= q.tokens) return true;
        if (!can(s, tokens)) return false;
        for (Buf& b : q.b) {
            const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
            if (b.h.size() >= want) continue;
            auto& pool = idle[(size_t) b.di];
            const size_t first = b.h.size();
            const size_t run = (want - first) * gran;
            while (b.h.size() < want) {
                const uint64_t h = pool.back();
                if (!hip_map(ids[(size_t) b.di], b.va, b.h.size() * gran, gran, h)) break;
                pool.pop_back();
                b.h.push_back(h);
            }
            // (G16) ONE grant over the run's whole backed prefix - every granule below stands mapped and the run
            // extends the reservation's contiguous backed prefix from its base - then the run's fresh bytes zeroed
            if (b.h.size() != want || !hip_grant(ids[(size_t) b.di], b.va, first * gran, run) ||
                !hip_zero(ids[(size_t) b.di], b.va, first * gran, run)) {
                while (b.h.size() > first) {
                    hip_unmap(ids[(size_t) b.di], b.va, (b.h.size() - 1) * gran, gran);
                    pool.push_back(b.h.back());
                    b.h.pop_back();
                }
                return false;
            }
            added += run;
        }
        q.tokens = tokens;
        return true;
    }
    // every granule of conversation s back to its pool (the caller has nothing in flight that reads it)
    size_t release(int s) {
        Seq& q = seqs[(size_t) s];
        size_t freed = 0;
        for (Buf& b : q.b) {
            while (!b.h.empty()) {
                hip_unmap(ids[(size_t) b.di], b.va, (b.h.size() - 1) * gran, gran);
                idle[(size_t) b.di].push_back(b.h.back());
                b.h.pop_back();
                freed += gran;
            }
        }
        q.tokens = 0;
        return freed;
    }
    size_t held(int s) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b) n += b.h.size() * gran;
        return n;
    }
    size_t idle_bytes() const {
        size_t n = 0;
        for (const auto& p : idle) n += p.size() * gran;
        return n;
    }
    size_t made_bytes() const {
        size_t n = 0;
        for (size_t m : made) n += m * gran;
        return n;
    }
    // what the pool owns now: its own granules and the tails' given to it; what the conversations hold of it
    size_t total_bytes() const {
        size_t n = made_bytes();
        for (size_t m : taken_in) n += m * gran;
        return n;
    }
    size_t held_dev(int di) const {
        size_t n = 0;
        for (const Seq& q : seqs)
            for (const Buf& b : q.b)
                if (b.di == di) n += b.h.size();
        return n;
    }
    // the books against the granules (empty: they agree): per device, owned = idle + held by the conversations; and
    // every handle in one place only - a tail's mapped granules, a conversation's, the free list
    std::string audit() const {
        std::string err;
        std::vector<uint64_t> all;
        for (size_t di = 0; di < ids.size(); ++di) {
            const size_t own = made[di] + taken_in[di], held = held_dev((int) di);
            if (idle[di].size() + held != own)
                err += " HIP" + std::to_string(ids[di]) + ": owns " + std::to_string(own) + " granules, " +
                       std::to_string(idle[di].size()) + " free + " + std::to_string(held) + " held;";
            all.insert(all.end(), idle[di].begin(), idle[di].end());
        }
        for (const Seq& q : seqs)
            for (const Buf& b : q.b) all.insert(all.end(), b.h.begin(), b.h.end());
        for (const Tail& t : tails)
            for (uint64_t h : t.h)
                if (h != 0) all.push_back(h);
        std::sort(all.begin(), all.end());
        for (size_t i = 1; i < all.size(); ++i)
            if (all[i] == all[i - 1]) {
                err += " a granule in two places;";
                break;
            }
        return err;
    }
    // DS4_ELASTIC_TAKE: a card's expert tail in granules of its own (Tail::h[i]: 0 while given to the conversations)
    struct Tail {
        uintptr_t va = 0;
        size_t bytes = 0;
        std::vector<uint64_t> h;
    };
    std::vector<Tail> tails;   // [device index] (va 0: a plain allocation, nothing taken)
    // device di's tail: `bytes` of address space, every granule backed and zeroed (null: no memory / no address space)
    uint8_t* tail_alloc(int di, size_t bytes) {
        if (tails.size() < ids.size()) tails.resize(ids.size());
        Tail& t = tails[(size_t) di];
        t.bytes = up(bytes);
        t.va = hip_reserve(ids[(size_t) di], t.bytes);
        if (t.va == 0) return nullptr;
        t.h.assign(t.bytes / gran, 0);
        for (size_t i = 0; i < t.h.size(); ++i) {
            const uint64_t h = hip_create(ids[(size_t) di], gran);
            if (h == 0 || !hip_map(ids[(size_t) di], t.va, i * gran, gran, h)) {
                if (h != 0) hip_release(h);
                return nullptr;   // (the destructor frees what was made)
            }
            t.h[i] = h;
        }
        // (G16) ONE grant over the whole tail - every granule stands mapped and the run starts at the
        // reservation's own base: the first grow's form, every sweep since G12, and QFN's commit_run shape (one
        // hipMemSetAccess over a run of separately made allocations) - then the whole tail zeroed as the CUDA
        // branch does (the blocking kind; its own wait is what the CUDA branch's cudaDeviceSynchronize adds)
        if (!hip_grant(ids[(size_t) di], t.va, 0, t.bytes) || !hip_zero(ids[(size_t) di], t.va, 0, t.bytes)) {
            for (size_t i = 0; i < t.h.size(); ++i)
                if (t.h[i] != 0) {
                    hip_unmap(ids[(size_t) di], t.va, i * gran, gran);
                    hip_release(t.h[i]);
                    t.h[i] = 0;
                }
            return nullptr;   // (the reservation stays for the destructor's addr_free)
        }
        return (uint8_t*) t.va;
    }
    // tail granule i of device di to the conversations' pool (the caller: nothing in flight reads it)
    bool tail_give(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        if (t.h[i] == 0 || !hip_unmap(ids[(size_t) di], t.va, i * gran, gran)) return false;
        idle[(size_t) di].push_back(t.h[i]);
        t.h[i] = 0;
        ++taken_in[(size_t) di];
        return true;
    }
    // a free granule of the pool back into tail granule i (its bytes as they were left: the caller copies them in)
    bool tail_take_back(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        auto& pool = idle[(size_t) di];
        if (t.h[i] != 0 || pool.empty()) return false;
        const uint64_t h = pool.back();
        if (!hip_map(ids[(size_t) di], t.va, i * gran, gran, h)) return false;   // (the handle stays the pool's)
        // (the granule's bytes below stand mapped - the tail is given from its top and taken back from its
        // bottom - so [0, (i + 1) granules) is the reservation's contiguous backed prefix: the G16 grant, the
        // granule's own span as the retry.  No zeroing: the caller copies the given granule's bytes in whole,
        // as on CUDA)
        if (!hip_grant(ids[(size_t) di], t.va, i * gran, gran)) {
            hip_unmap(ids[(size_t) di], t.va, i * gran, gran);
            return false;
        }
        t.h[i] = h;
        pool.pop_back();
        --taken_in[(size_t) di];
        return true;
    }
    ~Pool() {
        for (size_t di = 0; di < tails.size(); ++di) {
            Tail& t = tails[di];
            for (size_t i = 0; i < t.h.size(); ++i)
                if (t.h[i] != 0) {
                    hip_unmap(ids[di], t.va, i * gran, gran);
                    hip_release(t.h[i]);
                }
            if (t.va != 0) hip_addr_free(t.va, t.bytes);
        }
        for (size_t s = 0; s < seqs.size(); ++s) release((int) s);
        for (Seq& q : seqs)
            for (Buf& b : q.b)
                if (b.va != 0) hip_addr_free(b.va, b.cap);
        for (auto& p : idle)
            for (uint64_t h : p) hip_release(h);
    }
};
#else
struct Pool {   // (HIP: no virtual memory calls here - init refuses, every conversation's KV allocated whole)
    // (the members the CUDA pool's callers name, empty: init refuses, so none is ever used on HIP)
    struct Buf {
        int di = 0;
        uintptr_t va = 0;
        size_t cap = 0;
        std::vector<uint64_t> h;
        size_t rb = 0;
        int64_t ratio = 1, max_rows = 0;
        size_t bytes_for(int64_t) const { return 0; }
    };
    struct Seq {
        std::vector<Buf> b;
        int64_t tokens = 0;
    };
    std::vector<size_t> made, taken_in;
    std::vector<Seq> seqs;
    size_t gran = 0;
    bool init(const std::vector<int>&, int) { return false; }
    size_t total_bytes() const { return 0; }
    std::string audit() const { return ""; }
    size_t up(size_t b) const { return b; }
    uint8_t* add(int, int, size_t, int64_t, int64_t) { return nullptr; }
    bool fill(int, size_t) { return false; }
    bool can(int, int64_t) const { return false; }
    bool grow(int, int64_t, size_t& added) { return (added = 0) != 0; }
    size_t release(int) { return 0; }
    size_t held(int) const { return 0; }
    size_t held_dev(int) const { return 0; }
    size_t lack(int, int, int64_t) const { return 0; }
    size_t idle_bytes() const { return 0; }
    size_t made_bytes() const { return 0; }
    struct Tail {
        uintptr_t va = 0;
        size_t bytes = 0;
        std::vector<uint64_t> h;
    };
    std::vector<Tail> tails;
    std::vector<std::vector<int>> idle;
    uint8_t* tail_alloc(int, size_t) { return nullptr; }
    bool tail_give(int, size_t) { return false; }
    bool tail_take_back(int, size_t) { return false; }
};
#endif

}  // namespace maya::ds4::elastic
