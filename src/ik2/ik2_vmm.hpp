// src/ik2/ik2_vmm.hpp - the elastic K / V of the global layers as an address range with physical VRAM behind a
// growing prefix of it (P125o a2 / a3, src/ik2/ik2_plan.hpp): the whole --max-context range is reserved once at the
// load, granule-sized pieces of VRAM stand behind the committed positions, and a request commits more of the range
// (in position order, between its passes - never inside a kernel) before it writes past what is committed.  The
// base pointer never moves, so the kernels' row addressing and the recorded CUDA graphs stay valid.
// CUDA: the driver's virtual memory API through the runtime's entry points (src/mm3/mm3_vmm.hpp's pattern).
// Nothing here bets on what a fresh physical page reads as - cuMemCreate / hipMemCreate document no zeroing
// (cudaMalloc explicitly does not initialize) - the engine memsets each freshly committed span at the commit
// (ik2_main.cu's kv_grow), which is what makes an unwritten row read as zero, as the DEPTH test needs.
// AMD is first-class too: hipMemAddressReserve /
// hipMemCreate / hipMemMap / hipMemSetAccess where this ROCm ships them (SAGUARO_IK2_HIP_VMM, checked at configure
// time); where the HIP build has no piece of it, open() says so and the engine keeps the plain allocation it makes
// today (one stderr line at the load).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>   // (std::max: the unit / cap rounding at both opens - round-4 NIT 2, it was on a transitive include)
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>   // (std::lcm: the unit % gran pin at each open, the round-4 NIT)
#include <string>
#include <vector>

#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#endif

namespace ik2::vmm {

// (the card row 11-29 batch 6: whole units handed back to the driver since the start - every branch counts its
//  successful whole-unit unmaps here and the KVVRAM line prints the figure: the give-back's proof in numbers)
inline std::atomic_size_t& units_returned() {
    static std::atomic_size_t n{0};
    return n;
}

#if !defined(MAYA_USE_HIP)

struct Api {
    CUresult (*dev_get)(CUdevice*, int) = nullptr;
    CUresult (*attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*gran)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*addr_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F>
inline bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
        p = nullptr;
#else
    if (cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess)
        p = nullptr;
#endif
    f = reinterpret_cast<F>(p);
    return p != nullptr;
}

inline const Api& api() {
    static const Api v = [] {
        Api m;
        m.ok = entry("cuDeviceGet", m.dev_get) && entry("cuDeviceGetAttribute", m.attr) &&
               entry("cuMemGetAllocationGranularity", m.gran) && entry("cuMemAddressReserve", m.reserve) &&
               entry("cuMemAddressFree", m.addr_free) && entry("cuMemCreate", m.create) &&
               entry("cuMemRelease", m.release) && entry("cuMemMap", m.map) && entry("cuMemUnmap", m.unmap) &&
               entry("cuMemSetAccess", m.access);
        cudaGetLastError();
        return m;
    }();
    return v;
}

inline const char* api_name() { return "CUDA virtual memory"; }

inline CUmemAllocationProp prop_of(CUdevice cd) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    return p;
}

// the GPU's granule (0: no virtual memory API here)
inline size_t granule(int dev) {
    const Api& v = api();
    CUdevice cd = 0;
    int vm = 0;
    if (!v.ok || v.dev_get(&cd, dev) != CUDA_SUCCESS ||
        v.attr(&vm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || vm == 0)
        return 0;
    const CUmemAllocationProp p = prop_of(cd);
    size_t g = 0;
    if (v.gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 0;
    return g;
}

// this GPU and every GPU that can reach it (as cudaMalloc's memory with peer access on)
inline std::vector<CUmemAccessDesc> access_list(int dev) {
    std::vector<CUmemAccessDesc> d;
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int i = 0; i < n; ++i) {
        int can = i == dev ? 1 : 0;
        if (i != dev && cudaDeviceCanAccessPeer(&can, i, dev) != cudaSuccess) can = 0;
        if (!can) continue;
        CUdevice cd = 0;
        if (api().dev_get(&cd, i) != CUDA_SUCCESS) continue;
        CUmemAccessDesc a{};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = cd;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        d.push_back(a);
    }
    cudaGetLastError();
    return d;
}

// the granularity a chunk's bytes round to: the RECOMMENDED one where the driver reports a usable one (the merge
// review's INFO: a chunk rounding finer than the alignment a reservation is asked to keep can land a commit on a
// VA the backing pages disagree with), else the minimum.  The same rule Range::open's reservation alignment uses -
// and the same sanity check the HIP branch has (the merge review 11-29's NIT: recommended only counts when it is
// at least the minimum and a power of two)
inline size_t granule_rounding(int dev) {
    const size_t g = granule(dev);   // (granule(): the API present, the device, and VMM support on it)
    if (g == 0) return 0;
    const Api& v = api();
    CUdevice cd = 0;
    if (v.dev_get(&cd, dev) != CUDA_SUCCESS) return g;
    const CUmemAllocationProp p = prop_of(cd);
    size_t rec = 0;
    if (v.gran(&rec, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS &&
        rec >= g && (rec & (rec - 1)) == 0) return rec;
    return g;
}

struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0, unit = 0;   // bytes: a granule, the reserved range, what holds VRAM
                                                      //  from its start, the allocation step (a unit)
    CUdeviceptr base = 0;
    std::vector<CUmemAccessDesc> acc;
    size_t align = 0;

    uint8_t* ptr() const { return (uint8_t*) (uintptr_t) base; }
    // (the granule-sized round() is gone with the round-4 NIT 2: since step 3/4 every caller works at unit
    //  boundaries and nothing asked for a granule-rounded figure any more - grep '\.round(' is empty)
    size_t round_unit(size_t b) const { return (b + unit - 1) / unit * unit; }

    bool open(int d, size_t bytes, size_t u, std::string& err) {
        dev = d;
        gran = granule(d);
        if (gran == 0) {
            err = "CUDA" + std::to_string(d) + ": no virtual memory management";
            return false;
        }
        // (the HIP branch's pairing, now on CUDA too (the merge review 11-29's NIT: 076260270 made the
        //  recommended-alignment reservation HIP-only): the reservation is aligned to the RECOMMENDED
        //  granularity where the driver reports a usable one and the cap rounds to the same alignment, so every
        //  chunk boundary a commit or a give-back works at sits on a VA the reservation and the backing pages
        //  agree with.  On NVIDIA drivers recommended is a multiple of the minimum - usually the same figure -
        //  so this is parity and a tightening, not a change of shape on a working driver)
        size_t align_to = gran;
        const Api& v = api();
        CUdevice cd = 0;
        if (v.dev_get(&cd, d) == CUDA_SUCCESS) {
            const CUmemAllocationProp pp = prop_of(cd);
            size_t rec = 0;
            if (v.gran(&rec, &pp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS &&
                rec >= gran && (rec & (rec - 1)) == 0) align_to = rec;
        }
        align = align_to;
        // (the card row 11-29 batch 6's CUDA note: physical memory frees only when every mapping of a handle is
        //  gone, so a span-sized allocation whose give-back stops partway returns no VRAM while its unmaps
        //  "succeed".  One allocation a unit - the caller's figure (the K / V chunk, 64 MiB for the pools), a
        //  multiple of this device's rounding - granule-sized maps inside it at increasing offsets; shrink
        //  returns whole units, and a straddling unit's bytes stay mapped and count as given back nothing)
        unit = (std::max<size_t>(u == 0 ? align : u, 1) + align - 1) / align * align;
        // (the round-4 NIT: commit walks a unit in `gran` steps and the "a chunk IS an allocation" identity
        //  counts in `unit`, so the unit must be a multiple of the MINIMUM granule too, not only of the
        //  reservation's alignment - on a driver reporting e.g. a 3 MiB granule against a 4 MiB alignment
        //  (the plan's own test contemplates one) rounding to the alignment alone would map past the unit's
        //  end and refuse every commit.  Powers of two divide each other on every driver today: this is a pin,
        //  not a change of figure there.  lcm(unit, gran) stays a multiple of align, so the lines hold)
        if (unit % gran != 0) unit = std::lcm(unit, gran);
        cap = (std::max<size_t>(bytes, 1) + unit - 1) / unit * unit;
        const CUresult rs = v.reserve(&base, cap, align, 0, 0);
        if (rs != CUDA_SUCCESS) {
            err = "CUDA" + std::to_string(d) + ": an address range of " + std::to_string(cap >> 20) +
                  " MiB not reserved (cu " + std::to_string((int) rs) + ")";
            base = 0;
            return false;
        }
        acc = access_list(d);
        return true;
    }
    // put VRAM behind [mapped, round_up(bytes, unit)): ONE physical allocation PER UNIT with its granules
    // mapped inside it (the unit's handle released at the maps: the mappings hold the memory), one access grant
    // for the freshly mapped span; a failure unmaps this call's granules (the earlier commit stands) and says
    // why with the driver's code.  (The card review 11-28's fee note stands - one allocation a UNIT, not the
    //  per-granule hundreds that row cost - and the batch 6's CUDA note: give-backs must be whole allocations)
    // The invariant (the merge review 11-29 round 4's FIX-FIRST): `mapped` STANDS ON A UNIT LINE - the granules
    //  of a unit are mapped under a local cursor and `mapped` steps by `unit` only when the unit's last granule
    //  lands; any failure inside a unit unmaps this call's granules back down to the unit line and leaves
    //  `mapped` on a unit line EVEN when the driver refuses one of those unmaps (the code is printed instead, as
    //  shrink does it).  A mid-unit `mapped` is what poisoned the range: shrink indexes its walk at
    //  mapped / unit - 1, and a later commit early-returns true on `mapped >= bytes` - both read the figure as a
    //  unit line.  A rollback refusal leaves the range mapped BELOW its own figure by the leftover granules,
    //  which the caller's least/used floor already accounts for
    bool commit(size_t bytes, std::string& err) {
        const Api& v = api();
        if (bytes >= cap) bytes = cap;
        else bytes = round_unit(bytes);
        if (mapped >= bytes) return true;
        CUdevice cd = 0;
        if (v.dev_get(&cd, dev) != CUDA_SUCCESS) {
            err = "cuDeviceGet failed";
            return false;
        }
        const CUmemAllocationProp p = prop_of(cd);
        const size_t from = mapped;
        size_t next = mapped;   // (the granular cursor: the top of the granules this call has actually mapped)
        bool ok = true;
        for (size_t i = from / unit; i < bytes / unit; ++i) {
            const CUdeviceptr ub = base + i * unit;
            CUmemGenericAllocationHandle h{};
            const CUresult r = v.create(&h, unit, &p, 0);
            if (r != CUDA_SUCCESS) {
                err = r == CUDA_ERROR_OUT_OF_MEMORY
                          ? "CUDA" + std::to_string(dev) + ": out of device memory"
                          : "cuMemCreate failed for the " + std::to_string(unit >> 20) + " MiB unit " +
                                std::to_string(i) + " (cu " + std::to_string((int) r) + ")";
                ok = false;
                break;
            }
            bool unit_no = false;
            for (size_t o = 0; o < unit; o += gran) {
                const CUresult rm = v.map(ub + o, gran, o, h, 0);
                if (rm != CUDA_SUCCESS) {
                    err = "cuMemMap failed at offset " + std::to_string((i * unit + o) >> 20) + " MiB of unit " +
                          std::to_string(i) + " (cu " + std::to_string((int) rm) + ")";
                    unit_no = true;
                    break;
                }
                next += gran;
            }
            v.release(h);   // (the mappings hold the memory: unmapping gives it back)
            if (unit_no) {
                ok = false;
                break;
            }
            mapped = next;   // (the unit landed whole: `mapped` moves on a unit line, never mid-unit)
        }
        if (ok) {
            const CUresult ra = v.access(base + from, next - from, acc.data(), acc.size());
            if (ra != CUDA_SUCCESS) {
                err = "cuMemSetAccess failed for " + std::to_string((next - from) >> 20) + " MiB at offset " +
                      std::to_string(from >> 20) + " MiB (cu " + std::to_string((int) ra) + ")";
                std::fprintf(stderr, "saguaro ik2 vmm: CUDA%d commit refused at unit %zu: cuMemSetAccess (cu %d)\n",
                             dev, from / unit, (int) ra);
                ok = false;
            }
        }
        if (!ok) {   // (this call's granules only, one by one back down to the unit line `from` ...)
            while (next > from) {
                next -= gran;
                const CUresult ru = v.unmap(base + next, gran);
                if (ru != CUDA_SUCCESS) {   // (... and `mapped` goes back to `from` even when the driver refuses
                                            //  one of these unmaps - the code is printed, as shrink does it
                    std::fprintf(stderr, "saguaro ik2 vmm: CUDA%d commit rollback unmap refused at offset %zu MiB"
                                         " (cu %d)\n", dev, next >> 20, (int) ru);
                    break;
                }
            }
            mapped = from;
        }
        cudaGetLastError();
        return ok;
    }
    // give back the VRAM past round_up(bytes, unit) (a4: sessions ending, chunks going back); the GPU must not
    // use it then.  The merge review 11-28 (the MEDIUM): the driver's answer is not discarded - a refused unmap
    // stops the walk, `mapped` steps back only over what actually went, and the caller gets the driver's code to
    // print.  The batch 6: the walk works at UNIT lines (rounded UP, so it never gives back a straddling unit's
    // part) and a unit's granules go one by one - once the last mapping of a unit's allocation is gone its
    // physical memory is the driver's again, which is what the give-back is for
    bool shrink(size_t bytes, int* code = nullptr) {
        if (bytes >= cap) return true;
        bytes = round_unit(bytes);
        const Api& v = api();
        // (the merge review 11-29 round 4's FIX-FIRST, the pin: `mapped` stands on a UNIT line - commit advances
        //  it by `unit` only and every refusal path leaves it there - so `i` below is the unit it means, never
        //  the one under the give-back line, and it cannot underflow when mapped < unit.  The belt: the walk
        //  starts at mapped's unit-aligned floor, so a stray mid-unit figure can point at nothing wrong - its
        //  leftover granules stay mapped, which the caller's least/used floor already accounts for.  With
        //  commit holding the invariant this floor is dead code: kept as the invariant's witness)
        size_t top = mapped / unit * unit;
        mapped = top;
        while (top > bytes) {
            const size_t i = top / unit - 1, u0 = i * unit;
            bool refused = false;
            for (size_t g = unit / gran; g > 0;) {   // (the unit's granules, top down; one round when unit == gran)
                const size_t o = --g * gran;
                const CUresult r = v.unmap(base + u0 + o, gran);
                if (r != CUDA_SUCCESS) {
                    if (code) *code = (int) r;
                    std::fprintf(stderr, "saguaro ik2 vmm: CUDA%d unmap refused at unit %zu (cu %d)\n",
                                 dev, i, (int) r);
                    refused = true;
                    break;
                }
            }
            if (refused) {
                // (this unit's top granules are the driver's again and its bottom ones stayed mapped - and
                //  `mapped` still does not leave a unit line: the caller floors least/used below this unit, so
                //  no counted chunk stands over unmapped VA)
                mapped = top = u0;
                cudaGetLastError();
                return false;
            }
            mapped = top = u0;
            ++units_returned();
        }
        cudaGetLastError();
        return true;
    }
    void close() {
        if (base == 0) return;
        shrink(0);
        api().addr_free(base, cap);
        base = 0, cap = 0, mapped = 0, unit = 0;
    }
};

#elif defined(SAGUARO_IK2_HIP_VMM)   // (ROCm's own virtual memory API: hipMemAddressReserve / hipMemCreate / hipMemMap)

inline const char* api_name() { return "HIP virtual memory"; }

inline hipMemAllocationProp prop_of(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}

inline size_t granule(int dev) {
    const hipMemAllocationProp p = prop_of(dev);
    int vm = 0;
    if (hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || vm == 0)
        return 0;
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityMinimum) != hipSuccess) return 0;
    return g;
}

// the granularity a chunk's bytes round to: the RECOMMENDED one where the driver reports a usable one (the merge
// review's INFO: a reservation aligned to the recommended granularity and commits rounded to the minimum split on
// a driver that prefers the coarser backing - the very whole-allocation-map failure d443fd23f is about), else the
// minimum.  The same rule Range::open's reservation alignment uses
inline size_t granule_rounding(int dev) {
    const size_t g = granule(dev);
    if (g == 0) return 0;
    const hipMemAllocationProp p = prop_of(dev);
    size_t rec = 0;
    if (hipMemGetAllocationGranularity(&rec, &p, hipMemAllocationGranularityRecommended) == hipSuccess &&
        rec >= g && (rec & (rec - 1)) == 0) return rec;
    return g;
}

// (the card row 11-29 batch 6's A/B: the driver codes ride every err - a dropped hipError told the mortar row
//  nothing but "hipMemSetAccess failed" while the code that said why went into the void)
inline const char* err_str(int rc) { return hipGetErrorString((hipError_t) rc); }

// (the card row 11-29 batch 6's B/C: this ROCm lands only the offset-0 step of the old shape - one multi-chunk
//  allocation + one map + one SetAccess per commit into one reservation - and hipMemUnmap refuses a span that
//  straddles mappings (code 1 on 16 of 16 give-back buffers): on ROCm one mapping IS one allocation, so memory
//  returns only in whole allocations.  The shape here is the sibling engine's proven one (engines/qfn/
//  src/core/vmm.cpp:228-320): ONE allocation per unit mapped at its own offset, one SetAccess per commit run,
//  unmap one unit at a time; and where the recommended reservation alignment still costs the SetAccess, the
//  first commit retries the reservation at alignment 0, as that code always uses)
struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0, unit = 0;   // unit: the allocation step, a multiple of granule_rounding
    uintptr_t base = 0;
    // (the per-unit handle marker of batch 6 is gone with the round-4 NIT 2: nothing ever read it - the mapped
    //  state is `mapped` alone, the mapping itself holds the physical after the create's handle is released at
    //  the map, and unmap addresses a unit by VA)
    size_t align = 0;                                 // the reservation's alignment (0 after the SetAccess retry)

    uint8_t* ptr() const { return (uint8_t*) base; }
    size_t round_unit(size_t b) const { return (b + unit - 1) / unit * unit; }

    bool open(int d, size_t bytes, size_t u, std::string& err) {
        dev = d;
        gran = granule(d);
        if (gran == 0) {
            err = "HIP" + std::to_string(d) + ": no virtual memory management";
            return false;
        }
        // (the unit a caller passes - the K / V chunk, 64 MiB for the pools - rounded up to the granularity the
        //  backing pages agree with; the cap a whole number of units, so commit / shrink work at unit boundaries
        //  only and the reservation takes that same alignment until a refused SetAccess drops it to 0 below)
        const size_t rr = granule_rounding(d);
        unit = (std::max<size_t>(u == 0 ? rr : u, 1) + rr - 1) / rr * rr;
        // (the round-4 NIT's same pin as the CUDA open: the unit is a multiple of the MINIMUM granule as well,
        //  so one allocation really is a whole number of granules and the chunk == allocation identity the
        //  callers print stands.  Here rr >= gran and both are powers of two on every driver today: a pin)
        if (unit % gran != 0) unit = std::lcm(unit, gran);
        cap = (std::max<size_t>(bytes, 1) + unit - 1) / unit * unit;
        return reserve_span(rr, err);
    }
    // put VRAM behind [mapped, round_up(bytes, unit)): one hipMemCreate / hipMemMap PER UNIT at its own offset
    // (the handle released at the map: the mapping holds the memory), then ONE access grant for the freshly
    // mapped span.  A failure unmaps this call's units one by one and says why with the driver's code; the
    // earlier commits stand.  The elastic K / V is one GPU's (--parallel, --tp and two GPUs keep their own
    // layouts), so the grant is that device's alone.
    bool commit(size_t bytes, std::string& err) {
        if (bytes >= cap) bytes = cap;
        else bytes = round_unit(bytes);
        if (mapped >= bytes) return true;
        const size_t from = mapped;
        for (int attempt = 0;; ++attempt) {
            bool access_no = false;
            if (map_units(from, bytes, err, access_no)) return true;
            // (the batch 6 row: a recommended-aligned reservation lands its offset-0 step and nothing past it -
            //  this is the shape that says so.  Only while the range is fresh (nothing mapped yet, so the base
            //  pointer no kernel or table has seen can still move): reserve as QFN does, at alignment 0, once)
            if (attempt == 0 && from == 0 && align != 0 && access_no) {
                hipMemAddressFree((hipDeviceptr_t) base, cap);
                base = 0, align = 0;
                if (!reserve_span(0, err)) return false;
                continue;
            }
            hipGetLastError();
            return false;
        }
    }
    // (the merge review 11-28 MEDIUM: the unmap's answer is the give-back's proof - a refused unmap keeps
    //  `mapped` where it stands and reports the driver's code, so a silent no-op cannot read as a give-back;
    //  the card row must see the free VRAM come back, not only the chunk counts move.  The batch 6's C: one
    //  whole allocation per hipMemUnmap - a span across mappings is refused whole and returns nothing - so the
    //  walk unmaps the top units down, stops at the first refusal, and `mapped` stays honest at a unit line)
    bool shrink(size_t bytes, int* code = nullptr) {
        if (bytes >= cap) return true;
        bytes = round_unit(bytes);   // (rounded UP: the walk stops at a unit boundary at or above the line)
        bool ok = true;
        while (mapped > bytes) {
            const size_t i = mapped / unit - 1;
            const int r = hipMemUnmap((hipDeviceptr_t) (base + i * unit), unit);
            if (r != hipSuccess) {
                if (code) *code = r;
                std::fprintf(stderr, "saguaro ik2 vmm: HIP%d unmap refused at unit %zu (hip %d %s)\n",
                             dev, i, r, err_str(r));
                hipGetLastError();
                ok = false;
                break;
            }
            mapped -= unit;
            ++units_returned();
        }
        hipGetLastError();
        return ok;
    }
    void close() {
        if (base == 0) return;
        shrink(0);   // (batch 6's step 5 parenthetical: with the per-unit shape this really unmaps - the old
                     //  one-span hipMemUnmap of a fresh multi-allocation range could be refused and leak the VA
                     //  footprint the pool fell back beside)
        hipMemAddressFree((hipDeviceptr_t) base, cap);
        base = 0, cap = 0, mapped = 0, unit = 0;
    }

  private:
    bool reserve_span(size_t align_to, std::string& err) {
        hipDeviceptr_t p = 0;
        const int rr = hipMemAddressReserve(&p, cap, align_to, 0, 0);
        if (rr != hipSuccess) {
            err = "HIP" + std::to_string(dev) + ": an address range of " + std::to_string(cap >> 20) +
                  " MiB not reserved (hip " + std::to_string(rr) + " " + err_str(rr) + ")";
            base = 0;
            return false;
        }
        base = (uintptr_t) p;
        align = align_to;
        return true;
    }
    // map units [from, to) (both unit lines), one allocation a unit, then the one SetAccess over the span;
    // anything the driver refused comes back unit by unit (this call's only - mapped stays honest)
    bool map_units(size_t from, size_t to, std::string& err, bool& access_no) {
        const hipMemAllocationProp p = prop_of(dev);
        hipMemAccessDesc a{};
        a.location.type = hipMemLocationTypeDevice;
        a.location.id = dev;
        a.flags = hipMemAccessFlagsProtReadWrite;
        for (size_t i = from / unit; i < to / unit; ++i) {
            hipMemGenericAllocationHandle_t hh = 0;
            const int rc = hipMemCreate(&hh, unit, &p, 0);
            if (rc != hipSuccess) {
                err = "hipMemCreate failed for the " + std::to_string(unit >> 20) + " MiB unit " +
                      std::to_string(i) + " (hip " + std::to_string(rc) + " " + err_str(rc) + ")" +
                      (rc == hipErrorOutOfMemory ? ": HIP" + std::to_string(dev) + " out of device memory" : "");
                break;
            }
            const int rm = hipMemMap((hipDeviceptr_t) (base + i * unit), unit, 0, hh, 0);
            hipMemRelease(hh);   // (the mapping holds the memory: unmapping gives it back)
            if (rm != hipSuccess) {
                err = "hipMemMap failed for unit " + std::to_string(i) + " (hip " + std::to_string(rm) +
                      " " + err_str(rm) + ")";
                break;
            }
            mapped += unit;
        }
        bool ok = mapped >= to;
        if (ok) {
            const int ra = hipMemSetAccess((hipDeviceptr_t) (base + from), mapped - from, &a, 1);
            if (ra != hipSuccess) {
                err = "hipMemSetAccess failed for " + std::to_string((mapped - from) >> 20) + " MiB at offset " +
                      std::to_string(from >> 20) + " MiB (hip " + std::to_string(ra) + " " + err_str(ra) + ")";
                std::fprintf(stderr, "saguaro ik2 vmm: HIP%d commit refused at unit %zu: hipMemSetAccess (hip %d %s)\n",
                             dev, from / unit, ra, err_str(ra));
                access_no = true;
                ok = false;
            }
        }
        if (!ok)
            while (mapped > from) {   // (this call's units only, one by one; a refusal leaves mapped honest)
                const size_t i = mapped / unit - 1;
                if (hipMemUnmap((hipDeviceptr_t) (base + i * unit), unit) != hipSuccess) break;
                mapped -= unit;
            }
        return ok;
    }
};

#else   // (a HIP build whose ROCm has no hipMemCreate / hipMemMap: the engine's fallback commits its K / V as one
        //  plain allocation and says so once at the load)

inline const char* api_name() { return "virtual memory"; }
inline size_t granule(int) { return 0; }
inline size_t granule_rounding(int) { return 0; }

struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0, unit = 0;
    uintptr_t base = 0;   // (0 always here: kv_take skips a pool whose reservation is 0, which is this build's answer)
    uint8_t* ptr() const { return nullptr; }
    bool open(int, size_t, size_t, std::string& err) {
        err = "a HIP build without the virtual memory API";
        return false;
    }
    bool commit(size_t, std::string& err) {
        err = "a HIP build without the virtual memory API";
        return false;
    }
    bool shrink(size_t, int* = nullptr) { return true; }
    void close() {}
};

#endif

}  // namespace ik2::vmm
