// src/core/glm_multi.cu - several conversations at once (SAGUARO_GLM_SEQS=<n>); see glm_model.hpp (SeqCtx).
//
// Every per-sequence thing a part keeps lives in its state arena (the residual, the KDA states and conv histories, the
// DSA latent / indexer caches) plus a handful of members (the position, the snapshot, the image rows).  A part holds n
// arenas and binds one: the token path, the prompt path, snapshots and slots all read `state_`, so they work on the
// bound sequence unchanged.  Activations and the tiers' machinery stay shared: a part runs one token at a time on its
// stream, whichever sequence it belongs to.
//
// THE PIPELINED DECODE.  multi_issue enqueues one token of one sequence through every part (each part's layers on its
// stream, the residual crossing over through that sequence's pinned hop slot, ordered by an event) and its head and
// sampler on the tail, and returns at once.  With several sequences in flight, the cards of a layer split work on
// different sequences at the same time: the first card on sequence C while the last one is on A.  The host only waits
// for the oldest sequence's token (multi_take), and issues that sequence's next one right away.
#include "glm_fast_state.hpp"

#include "saguaro/core/mtp_rows.hpp"

#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#endif

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::core {

// ---- ELASTIC CONTEXTS: the driver's virtual memory calls, taken from the runtime (no link to libcuda).
// (G20, PLAN-g20-glm-amd-elastic) the state is elastic on CUDA AND on a HIP build whose ROCm ships the virtual
// memory API (SAGUARO_GLM_HIP_VMM, checked at configure the way saguaro-hy4's and saguaro-ik2's growing K / V
// ask for it - CMakeLists.txt's HIP branches).  The HIP grows keep the shape the RX 9070 XT accepted for Hy4 in
// 1.2.6 (src/hy4/hy4_model.cu's G15 / G16 card fixes, the same rules ik2's card rows proved): whole 2 MiB granule
// steps (glmfast::glm_hip_alloc_step), a reservation taken at alignment 0, one allocation per grow mapped at its
// own offset, the access grant over that grow's OWN newly mapped span in chunks of at most 32 granules (k4b: the
// 12-05 card batch's whole-prefix grant - G16's shape here - was not applied past ~58 mappings on the RX 9070 XT,
// so every grow now grants its own span, ik2's card-batch-6 / QFN's commit_run shape, handles kept until the
// give-back), the fresh granule zeroed before any kernel names it (hy4's HIP rule: what a fresh page
// holds is nobody's promise), one hipMemUnmap per allocation at the give-back (on ROCm one mapping IS one
// allocation - a span across mappings comes back whole, refused), and every refusal named by its HIP call and
// code in the err (ik2's card-row rule: a VMM-API refusal leaves the runtime's last error clean).  Where a HIP
// build has no SAGUARO_GLM_HIP_VMM everything below stays the 1.2.5 shape: an empty Elastic, the static carve,
// and el_create naming why.
#if !defined(MAYA_USE_HIP) || defined(SAGUARO_GLM_HIP_VMM)
#define GLM_VMM_HERE 1
#endif

#if !defined(MAYA_USE_HIP)
namespace {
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
const Vmm& vmm() {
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
CUmemAllocationProp vmm_prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}
size_t vmm_granule(int dev) {
    const Vmm& v = vmm();
    int sup = 0;
    if (!v.ok || v.attribute(&sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || !sup)
        return 0;
    const CUmemAllocationProp p = vmm_prop(dev);
    size_t gr = 0;
    if (v.granularity(&gr, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return gr;
}
// the primitives the shared Elastic / ElPool bodies below call - CUDA's, on this platform
uintptr_t vmm_reserve(int dev, size_t va, size_t gran, std::string& why) {
    (void) dev;    // (CUDA takes the device through the allocation property, at create time)
    (void) why;
    const Vmm& v = vmm();
    if (!v.ok) return 0;
    CUdeviceptr p = 0;
    if (v.reserve(&p, va, gran, 0, 0) != CUDA_SUCCESS) return 0;
    return (uintptr_t) p;
}
void vmm_addr_free(uintptr_t p, size_t va) {
    if (p != 0) vmm().addr_free((CUdeviceptr) p, va);
}
// back [off, off + bytes) with one allocation and grant access to the grow's own span - the shape every CUDA
// elastic run in this tree has used since PLAN-vram-live.  `from_base` and `why` answer to the HIP branch below.
bool vmm_back(int dev, uintptr_t base, size_t off, size_t bytes, size_t gran,
              std::vector<unsigned long long>& hs, bool from_base, std::string& why) {
    (void) from_base;
    (void) why;
    const Vmm& v = vmm();
    const CUmemAllocationProp p = vmm_prop(dev);
    CUmemGenericAllocationHandle h = 0;
    if (v.create(&h, bytes, &p, 0) != CUDA_SUCCESS) return false;
    if (v.map((CUdeviceptr) base + off, bytes, 0, h, 0) != CUDA_SUCCESS) {
        v.release(h);
        return false;
    }
    CUmemAccessDesc ad{};
    ad.location = p.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.access((CUdeviceptr) base + off, bytes, &ad, 1) != CUDA_SUCCESS) {
        v.unmap((CUdeviceptr) base + off, bytes);
        v.release(h);
        return false;
    }
    hs.push_back((unsigned long long) h);
    (void) gran;
    return true;
}
// give [off, off + bytes) back: CUDA's cuMemUnmap takes a span across mappings, so one call and the handles go
void vmm_unback(int dev, uintptr_t base, size_t off, size_t bytes, size_t gran,
                std::vector<unsigned long long>& hs) {
    (void) dev;
    (void) gran;
    const Vmm& v = vmm();
    if (bytes != 0) v.unmap((CUdeviceptr) base + off, bytes);
    for (auto h : hs) v.release((CUmemGenericAllocationHandle) h);
    hs.clear();
}
}  // namespace
#endif  // !MAYA_USE_HIP

#if defined(MAYA_USE_HIP) && defined(SAGUARO_GLM_HIP_VMM)
namespace {
// (the hy4 G15 / G16 shape, named in the block comment above) what the driver's last answer was, in its own
// words: hy4's hip_why (src/hy4/hy4_model.cu) - the call, hipGetErrorString's answer, the bytes and where.
void hip_why(std::string& why, const char* what, int rc, uint64_t bytes, uint64_t off) {
    char wb[200];
    std::snprintf(wb, sizeof wb, "%s refused: hip %d (%s), %llu KiB at %llu.%03llu MiB", what, rc,
                  hipGetErrorString((hipError_t) rc), (unsigned long long) (bytes >> 10),
                  (unsigned long long) (off >> 20), (unsigned long long) ((off % (1ull << 20)) / 1024));
    why = wb;
}
// the granule the reservation and every grow round to: hy4's HIP vmm_granule rule (G12 + G15) - the MINIMUM is
// the support test, a power-of-two RECOMMENDED above it wins, and every answer is floored at the 2 MiB step
size_t vmm_granule(int dev) {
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
    const size_t step = glmfast::glm_hip_alloc_step(min);
    size_t rec = 0;
    if (hipMemGetAllocationGranularity(&rec, &p, hipMemAllocationGranularityRecommended) == hipSuccess && rec >= min &&
        (rec & (rec - 1)) == 0)
        return rec > step ? rec : step;
    hipGetLastError();
    return step;
}
// (k4) SAGUARO_GLM_VMM_DEBUG: say every reservation's base and size as it is taken.  A dmesg amdgpu page
// fault names the address it faulted on; with the reservation lines an address maps onto the reservation
// that owns it (and onto the granule the engine log's refusal lines name by offset) - which is what the
// 12-05 start's "hipMemMap refused: hip 700" needed to be pinned to a caller.  The WIP 68e076fc6 probe
// printed this line to answer exactly that; it ships as the permanent diagnostic.
bool vmm_debug() {
    static const bool on = getenv("SAGUARO_GLM_VMM_DEBUG") != nullptr;
    return on;
}
// (glm-hip-elastic-700) SAGUARO_GLM_ELASTIC_ZERO: the zeroing fill's bisect switch, ON by default on the house
// words (glmfast::glm_env_default_on - an unset environment, or anything but an explicit off "", "0", "false",
// "off", "no", asks for it).  =0 skips the fill in vmm_back, so the fresh pages hold whatever the driver gave:
// a start that loads with the fill off and not with it on pins the hip 700 on the fill itself rather than on the
// grant, the map or a neighbouring writer.  It is a diagnostic, not a shipping configuration - the elastic
// state's growing regions are read at positions a conversation has not written yet and must read them as zero -
// so the default keeps the fill.  Read once.
bool vmm_zero_fill() {
    static const bool on = glmfast::glm_env_default_on(getenv("SAGUARO_GLM_ELASTIC_ZERO"));
    return on;
}
// the primitives the shared bodies call - ROCm's.  A reservation at alignment 0 (ik2's card row: a
// recommended-aligned reservation lands its offset-0 step and nothing past it; QFN has always asked 0); one
// allocation per grow mapped whole at its own offset; the grant over this grow's OWN newly mapped span in chunks
// of at most 32 granules (k4b: prefix-first from the reservation's base - G16's shape here - was the 12-05
// wall, a whole-prefix grant not applied past ~58 mappings; from_base is taken and not used, as on CUDA);
// fresh granules zeroed before a kernel can name them (blocking memset, hy4's rule: the grow runs ahead of
// every launch that names these positions); the handle KEPT until the give-back (QFN's proven pairing for
// run/span grants on this card - hy4's refused 12-02 grant abutted a mapping whose handle it had already
// released).
uintptr_t vmm_reserve(int dev, size_t va, size_t gran, std::string& why) {
    (void) gran;   // (alignment 0: the proven shape, whatever the granule)
    hipDeviceptr_t p = 0;
    const int rc = hipMemAddressReserve(&p, va, 0, 0, 0);
    if (rc != hipSuccess || p == 0) {
        hip_why(why, "hipMemAddressReserve", rc, va, 0);
        hipGetLastError();
        return 0;
    }
    if (vmm_debug())
        std::fprintf(stderr, "glm elastic: HIP%d: reservation of %llu MiB at %p (SAGUARO_GLM_VMM_DEBUG)\n", dev,
                     (unsigned long long) (va >> 20), (void*) p);
    return (uintptr_t) p;
}
void vmm_addr_free(uintptr_t p, size_t va) {
    if (p != 0 && hipMemAddressFree((hipDeviceptr_t) p, va) != hipSuccess) hipGetLastError();
}
bool vmm_back(int dev, uintptr_t base, size_t off, size_t bytes, size_t gran,
              std::vector<unsigned long long>& hs, bool from_base, std::string& why) {
    // one hipMemCreate / hipMemMap PER GRANULE mapped at its own offset (ik2's batch 6 rule: on ROCm one
    // mapping IS one allocation and memory comes back only in whole allocations - so this call's granules and
    // the give-back's unmaps are the same units; hy4's grows and QFN's chunks are the same shape), then the
    // access grant over this call's freshly mapped span (glmfast::glm_vmm_grant_plan, chunked at 32 granules -
    // k4b), then the memset, then the handles ride in hs until vmm_unback takes the granules down again.
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    const size_t unit = gran != 0 ? gran : bytes;   // (bytes is always a whole number of granules here)
    const size_t from = hs.size();
    const auto roll_back = [&] {   // (this call's granules only, one unmap an allocation, hs stays honest)
        while (hs.size() > from) {
            const size_t k = hs.size() - 1;           // (this call's granule k - of (k - from))
            const size_t o = off + (k - from) * unit;
            if (hipMemUnmap((hipDeviceptr_t) ((char*) base + o), unit) != hipSuccess) hipGetLastError();
            if (hipMemRelease((hipMemGenericAllocationHandle_t) hs[k]) != hipSuccess) hipGetLastError();
            hs.pop_back();
        }
    };
    for (size_t mapped = 0; mapped < bytes; mapped += unit) {
        hipMemGenericAllocationHandle_t h = 0;
        int rc = hipMemCreate(&h, unit, &p, 0);
        if (rc != hipSuccess) {
            hip_why(why, "hipMemCreate", rc, unit, off + mapped);
            hipGetLastError();
            roll_back();
            return false;
        }
        rc = hipMemMap((hipDeviceptr_t) ((char*) base + off + mapped), unit, 0, h, 0);
        if (rc != hipSuccess) {
            hip_why(why, "hipMemMap", rc, unit, off + mapped);
            hipGetLastError();
            if (hipMemRelease(h) != hipSuccess) hipGetLastError();
            roll_back();
            return false;
        }
        hs.push_back((unsigned long long) h);
    }
    hipMemAccessDesc a{};
    a.location.type = hipMemLocationTypeDevice;
    a.location.id = dev;
    a.flags = hipMemAccessFlagsProtReadWrite;
    // (k4b) the grant is this grow's OWN newly mapped span, cut into chunks of at most
    // glmfast::kGlmVmmGrantChunkGranules granules - never the whole backed prefix.  The 12-05 card batch hung
    // every GLM start at the expert pool's ~58th granule: the one whole-prefix hipMemSetAccess over 58 mappings
    // answered hipSuccess but was not applied past some count on this ROCm, so the high granules never got their
    // access and the zeroing fill that named one spun (GPU 100%, no fault, no hip 700, dmesg quiet).  Granting
    // the grow's own span is the shape ik2's card-batch-6 and QFN's commit_run proved on this card and the CUDA
    // branch has always used; the chunk cap keeps a single large grow (the elastic state's fixed part) off the
    // same wall.  from_base is taken and not used - every grow now grants its own span, abutting the base or
    // behind a gap alike - as the CUDA branch's vmm_back already does.
    (void) from_base;
    int rc1 = hipSuccess;
    glmfast::GlmVmmGrantRange failed{};
    for (const glmfast::GlmVmmGrantRange& g : glmfast::glm_vmm_grant_plan(off, bytes, gran)) {
        const int rc = hipMemSetAccess((hipDeviceptr_t) ((char*) base + g.off), g.bytes, &a, 1);
        if (rc != hipSuccess) {
            rc1 = rc;
            failed = g;
            break;
        }
    }
    if (rc1 != hipSuccess) {
        hip_why(why, "hipMemSetAccess on the grow's span", rc1, failed.bytes, failed.off);
        hipGetLastError();
        roll_back();
        return false;
    }
    // what the fresh pages hold is nobody's promise: zero this grow's span before a kernel names it (hy4's HIP
    // rule).  The memset is a device call: take the reservation's own GPU, whatever the caller had current, and
    // wait: every engine stream here is non-blocking, so the wait is what guarantees the span is zero when a
    // kernel first names it.
    // (glm-hip-elastic-700) The fill is zeroed in the grant's OWN chunks - glm_vmm_grant_plan's spans, at most
    // kGlmVmmGrantChunkGranules granules a hipMemset - each waited out, not one memset over the whole grow.  The
    // elastic state's fixed part is backed in ONE vmm_back call (el_create / seq_activate, ~1500 granules,
    // gigabytes at a long context), and its single fill was the largest one fill kernel any engine runs on this
    // card (k4 follow-up 2, hy4's fills are MB-scale): a fill whose page fault the driver processes late poisons
    // the context and surfaces as a hip 700 at a LATER call - the rc136 start's "glm elastic: HIP0 layer 4 grow
    // refused: hipDeviceSynchronize after the zeroing fill refused: hip 700", the fault preceding the sync that
    // reports it (700 is sticky).  Bounded spans keep every fill kernel small and catch a fault at the span that
    // raised it, named at its own offset and rolled back, instead of letting one gigabyte-walking fill poison the
    // context for the grow behind it.  Where the grow is one granule - the expert pool's, and seq_grow's - this
    // is exactly the one fill and one wait it always was (k4's guard, unchanged in shape).  The fill is also the
    // HIP-only addition the CUDA branch never made (its vmm_back zeroes nothing), so it is the unproven part this
    // card has not run at GLM's scale.  SAGUARO_GLM_ELASTIC_ZERO=0 skips it (vmm_zero_fill, the bisect switch).
    if (hipSetDevice(dev) != hipSuccess) hipGetLastError();
    if (vmm_zero_fill()) {
        for (const glmfast::GlmVmmGrantRange& g : glmfast::glm_vmm_grant_plan(off, bytes, gran)) {
            const int ms = hipMemset((char*) base + g.off, 0, g.bytes);
            if (ms != hipSuccess) {
                hip_why(why, "hipMemset after the map", ms, g.bytes, g.off);
                hipGetLastError();
                roll_back();
                return false;
            }
            // (k4) the fill is this span's last device op and the next vmm_back call's first VMM call sits right
            // behind it: wait the span out HERE, so a failure - if it has one - is this span's own refusal, named
            // at its own offset and rolled back, and the grow stops where the fault is; where hipMemset already
            // blocks this is a no-op wait on an idle device.  The WIP 68e076fc6 probe synced here to catch exactly
            // this; it ships as the guard.
            const int sy = hipDeviceSynchronize();
            if (sy != hipSuccess) {
                hip_why(why, "hipDeviceSynchronize after the zeroing fill", sy, g.bytes, g.off);
                hipGetLastError();
                roll_back();
                return false;
            }
        }
    }
    return true;
}
// one hipMemUnmap per allocation (on ROCm one mapping IS one allocation - ik2's batch 6 row: a span across
// mappings is refused whole and returns nothing), each handle released with the mapping it stood for
void vmm_unback(int dev, uintptr_t base, size_t off, size_t bytes, size_t gran,
                std::vector<unsigned long long>& hs) {
    size_t i = 0;
    for (size_t o = off; o < off + bytes; o += gran, ++i) {
        const int r = hipMemUnmap((hipDeviceptr_t) ((char*) base + o), gran);
        if (r != hipSuccess) {
            std::fprintf(stderr, "glm elastic: HIP%d: hipMemUnmap refused at %llu MiB of a reservation (%s)\n", dev,
                         (unsigned long long) (o >> 20), hipGetErrorString((hipError_t) r));
            hipGetLastError();
        }
        if (i < hs.size() && hs[i] != 0 && hipMemRelease((hipMemGenericAllocationHandle_t) hs[i]) != hipSuccess)
            hipGetLastError();
    }
    for (; i < hs.size(); ++i)   // (handles whose unmap the walk did not reach: they hold nothing mapped now)
        if (hs[i] != 0 && hipMemRelease((hipMemGenericAllocationHandle_t) hs[i]) != hipSuccess) hipGetLastError();
    hs.clear();
}
}  // namespace
#endif  // MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM

#if defined(GLM_VMM_HERE)
struct Glm5Model::Elastic {
    uintptr_t base = 0;
    size_t va = 0, fixed = 0, gran = 0;
    int dev = 0;
    std::vector<unsigned long long> hfixed;
    struct Grow {
        size_t off = 0, cap = 0, backed = 0;   // bytes: where in the reservation, how many it may take, backed now
        double bpt = 0;                        // bytes a position
        bool prefix = false;                   // the region abuts the backed fixed part (a layout marker; the k4b
                                               //  grant no longer branches on it - every grow grants its own span)
        // (G21) the streamed layout's VRAM ring: one latent region a DSA layer, `page` positions a slot.  Its
        // backed prefix is the resolve's sweep cap (ctl[kKvCtlBacked]); the ring steps like the other regions.
        bool ring = false;
        size_t slot_bytes = 0, page = 0;       // one slot's bytes, positions a slot (the indexer's pool)
        std::vector<unsigned long long> h;     // one allocation a granule, held until the give-back
    };
    std::vector<Grow> grow;
    int64_t tokens = 0, max_ctx = 0;           // positions every growing region backs; the context
    bool fixed_on = false;                     // the fixed part (state, rings, snapshots) backed
    // back [off, off + bytes) of the reservation (a granule multiple) with one new handle
    bool back(size_t off, size_t bytes, std::vector<unsigned long long>& hs, bool from_base, std::string& why) {
        return vmm_back(dev, base, off, bytes, gran, hs, from_base, why);
    }
};
#else
struct Glm5Model::Elastic {};
#endif

#if defined(GLM_VMM_HERE)
// SAGUARO_GLM_ELASTIC_STEP: how far ahead of the positions written a grow steps (seq_grow), and with it the
// streamed ring's pages (G21: glmfast::kGlmKvRingStepPositions is the same default, kept in one place).
static int64_t el_step_positions() {
    static const int64_t step = [] {
        const char* v = getenv("SAGUARO_GLM_ELASTIC_STEP");
        return std::max<int64_t>(256, v ? std::atoll(v) : glmfast::kGlmKvRingStepPositions);
    }();
    return step;
}

// The bytes a growing region must hold for a sequence at `tokens` positions, in whole granules: bpt x tokens -
// and for a STREAMED RING region (G21) the resolve's start floor and whole step pages: the ring's slots follow
// glmfast::glm_kv_ring_backed, one grow steps it like every other region of the reservation.
static size_t el_need_bytes(const Glm5Model::Elastic::Grow& r, int64_t tokens, size_t gran) {
    size_t want = std::min(r.cap, (size_t) std::ceil((double) std::max<int64_t>(0, tokens) * r.bpt));
    if (r.ring && r.slot_bytes > 0) {
        const int64_t slots = glmfast::glm_kv_ring_backed(tokens, (int) r.page, (int64_t) (r.cap / r.slot_bytes),
                                                          el_step_positions());
        const size_t ring = std::min(r.cap, (size_t) slots * r.slot_bytes);
        if (ring > want) want = ring;
    }
    return (want + gran - 1) / gran * gran;
}
#endif  // GLM_VMM_HERE

// the elastic expert pool: one reservation, every layer's main slots on a granule boundary, backed one granule a
// handle so a layer's top can be given up a granule at a time (its last, partly used granule stays)
#if defined(GLM_VMM_HERE)
struct Glm5Model::ElPool {
    uintptr_t base = 0;
    size_t va = 0, gran = 0;
    int dev = 0;
    struct Layer {
        size_t off = 0, stride = 0, mapped = 0;
        int max_slots = 0, live = 0;
        std::vector<unsigned long long> h;   // granule i of the layer -> its handle (0: unbacked)
    };
    std::vector<Layer> L;   // by absolute layer
    // back the layer up to `slots` slots / unback it down to them; the bytes that changed
    size_t grow(int il, int slots) {
        Layer& y = L[(size_t) il];
        const size_t end = std::min(y.h.size() * gran, ((size_t) slots * y.stride + gran - 1) / gran * gran);
        size_t added = 0;
        const bool from_base = y.off == 0;   // (k4b: passed to vmm_back for the signature, as the CUDA branch's
                                             //  caller does - the HIP grant no longer branches on it, every grow
                                             //  granting its own span; the first layer still starts at the base)
        while (y.mapped < end) {
            std::string why;
            std::vector<unsigned long long> one;
            if (!vmm_back(dev, base, y.off + y.mapped, gran, gran, one, from_base, why)) {
                if (!why.empty())
                    std::fprintf(stderr, "glm elastic: HIP%d layer %d grow refused: %s\n", dev, il, why.c_str());
                break;
            }
            y.h[y.mapped / gran] = one[0];
            y.mapped += gran;
            added += gran;
        }
        y.live = std::min(slots, (int) (y.mapped / y.stride));
        return added;
    }
    size_t shrink(int il, int slots) {
        Layer& y = L[(size_t) il];
        const size_t end = ((size_t) slots * y.stride + gran - 1) / gran * gran;
        size_t freed = 0;
        while (y.mapped > end) {
            y.mapped -= gran;
            const size_t i = y.mapped / gran;
            std::vector<unsigned long long> one{y.h[i]};
            vmm_unback(dev, base, y.off + y.mapped, gran, gran, one);
            y.h[i] = 0;
            freed += gran;
        }
        y.live = slots;
        return freed;
    }
};

bool Glm5Model::el_pool_possible() const {
    const char* e = getenv("SAGUARO_GLM_ELASTIC_POOL");
    return (e == nullptr || std::atoi(e) != 0) && vmm_granule(dev_) > 0;
}

uint8_t* Glm5Model::el_pool_alloc(const std::vector<std::array<size_t, 3>>& layers, std::vector<size_t>& offs,
                                  std::string& err) {
    const size_t gran = vmm_granule(dev_);
    if (gran == 0) return nullptr;
    auto* P = new ElPool();
    P->dev = dev_;
    P->gran = gran;
    P->L.assign((size_t) g_.n_layers + 1, ElPool::Layer{});
    offs.assign((size_t) g_.n_layers + 1, 0);
    size_t off = 0;
    for (const auto& ly : layers) {   // {layer, slots, stride}
        auto& y = P->L[ly[0]];
        y.off = off;
        y.stride = ly[2];
        y.max_slots = (int) ly[1];
        const size_t bytes = (ly[1] * ly[2] + gran - 1) / gran * gran;
        y.h.assign(bytes / gran, 0);
        offs[ly[0]] = off;
        off += bytes;
    }
    P->va = off;
    std::string rwhy;
    P->base = vmm_reserve(dev_, P->va, gran, rwhy);
    if (P->base == 0) {
        delete P;
        err = "glm elastic pool: no address space" + (rwhy.empty() ? "" : " (" + rwhy + ")");
        return nullptr;
    }
    elp_ = P;
    for (const auto& ly : layers)
        if (P->grow((int) ly[0], (int) ly[1]) < P->L[ly[0]].h.size() * gran) {
            el_pool_free();
            err = "glm elastic pool: CUDA" + std::to_string(dev_) + " could not back the expert pool";
            return nullptr;
        }
    return (uint8_t*) P->base;
}

void Glm5Model::el_pool_free() {
    if (elp_ == nullptr) return;
    cudaSetDevice(dev_);
    cudaDeviceSynchronize();
    for (size_t il = 0; il < elp_->L.size(); ++il) elp_->shrink((int) il, 0);
    vmm_addr_free(elp_->base, elp_->va);
    delete elp_;
    elp_ = nullptr;
}

// this part: at least `bytes` of expert slots given up for the contexts' budget - the layer whose top slots hold the
// coldest experts first, a few slots at a time.  The first round keeps a route's experts and the spares; where the
// budget is still short, the pool gives down to its working minimum (paul-kv-giveway-164k-2, RCA item E: a route's
// experts given this far compute from the RAM tier or the file, slower, never refused - the RULE, the same minimum
// QFN's admission and DS4's deep take give to).  The caller has nothing in flight on this part; a prompt is not
// being read beside it.
bool Glm5Model::pool_give(size_t bytes, std::string& err) {
    FastState* F = fast_;
    if (elp_ == nullptr || F == nullptr) {
        err = "glm elastic: the contexts' budget is used up (no elastic expert pool)";
        return false;
    }
    int floor_slots = g_.n_exp_used + gf::kSpares + 2;
    const int floor0 = floor_slots;
    const int NE = g_.n_expert;
    size_t got = 0;
    cudaSetDevice(dev_);
    while (got < bytes) {
        int best = -1, bj = 0;
        double bc = 0;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            const auto& y = elp_->L[(size_t) il];
            const auto& P = F->lp[(size_t) il];
            const int room = y.live - floor_slots;
            if (room <= 0) continue;
            const int j = std::min(room, std::max(1, (int) std::min<size_t>(16, (bytes - got + y.stride - 1) / y.stride)));
            // the share of this layer's own traffic those slots serve, per byte: a layer used only part of the time (the
            // NextN block drafts only alone) is not the cheapest just because its counts grow slower
            double c = 0, tot = 0;
            for (int s = y.live - j; s < y.live; ++s)
                if (P.st[(size_t) s] == FastState::kResident && P.key[(size_t) s] >= 0)
                    c += (double) F->cnt[(size_t) il * NE + P.key[(size_t) s]];
            for (int e = 0; e < NE; ++e) tot += (double) F->cnt[(size_t) il * NE + e];
            c /= std::max(1.0, tot) * (double) j * (double) y.stride;
            if (best < 0 || c < bc) {
                best = il;
                bj = j;
                bc = c;
            }
        }
        if (best < 0) {
            // paul-kv-giveway-164k-2 (RCA item E): the floor kept a route's experts and the spares - step it to
            // the working minimum and give those too before any refusal stands (a conversation's memory wins
            // over the expert cache; the lent experts compute from the RAM tier or the file).
            if (floor_slots > 0) {
                floor_slots = 0;
                std::fprintf(stderr, "glm elastic: CUDA%d: the contexts' budget is short - the expert cache gives "
                                 "down to its working minimum: the %d slots a layer it kept (a route's experts and "
                                 "the spares) compute from the RAM tier or the file now\n", dev_, floor0);
                continue;
            }
            // kv-priority (Ken 12-07, RULE memory: context-wins-over-caches): the refusal says what it held -
            // the bytes asked, the bytes the pool gave, and that every expert slot has gone
            err = "glm elastic: CUDA" + std::to_string(dev_) + " no expert slots left to give a context (" +
                  std::to_string(bytes >> 20) + " MiB asked, " + std::to_string(got >> 20) +
                  " MiB given, every expert slot given - the pool is at its working minimum)";
            return false;
        }
        const int lo = elp_->L[(size_t) best].live - bj, hi = elp_->L[(size_t) best].live;
        uint64_t moved = 0, dropped = 0;
        if (!lend_slots([best, lo, hi](int il, int s) { return il == best && s >= lo && s < hi; }, moved, dropped, err))
            return false;
        cudaStreamSynchronize(F->cs);
        const size_t freed = elp_->shrink(best, lo);
        el_budget_ += freed;
        got += freed;
        std::fprintf(stderr, "glm elastic: CUDA%d layer %d gives %d expert slots (%.0f MB) to the contexts: %d left\n",
                     dev_, best, bj, (double) freed / 1048576.0, lo);
    }
    return true;
}

// #8 (ksanislo/saguaro): the budget covers `more` more bytes - when it does not, the expert pool gives the
// shortfall (glmfast::el_pool_short; pool_give's line above names the hand-over, the one seq_reserve_all's
// callers already got).  Both grow paths ask through here - seq_reserve_all before it grows a sequence, and
// seq_grow at the granule that does not fit - so a read or a decode that grows into a short budget borrows
// from the pool the way an up-front reservation does, instead of ending the request.  False: the pool could
// not give (err says why) and the budget stays as it was.
bool Glm5Model::el_grow_room(size_t more, std::string& err) {
    const size_t short_bytes = glmfast::el_pool_short(el_backed_, more, el_budget_);
    if (short_bytes == 0) return true;
    return pool_give(short_bytes, err);
}

// this part: the budget beyond the base one goes back to the experts (the layers that gave most, first)
void Glm5Model::pool_take_back() {
    FastState* F = fast_;
    if (elp_ == nullptr || F == nullptr) return;
    cudaSetDevice(dev_);
    for (;;) {
        const size_t slack = el_budget_ > el_backed_ + el_budget0_ ? el_budget_ - el_backed_ - el_budget0_ : 0;
        if (slack < elp_->gran) return;
        int best = -1;
        double bf = 2.0;
        for (int il = l0_; il < lt_; ++il) {
            const auto& y = elp_->L[(size_t) il];
            if (!F->L[(size_t) il].moe || y.live >= y.max_slots) continue;
            const double f = (double) y.live / y.max_slots;
            if (f < bf) {
                bf = f;
                best = il;
            }
        }
        if (best < 0) return;
        auto& y = elp_->L[(size_t) best];
        const int from = y.live;
        int to = from;
        while (to < y.max_slots && ((size_t) (to + 1) * y.stride + elp_->gran - 1) / elp_->gran * elp_->gran <= y.mapped + slack)
            ++to;
        if (to == from) return;
        const size_t used = elp_->grow(best, to);
        el_budget_ -= std::min(el_budget_, used);
        if (used > 0)
            std::fprintf(stderr, "glm elastic: CUDA%d layer %d takes back %d expert slots (%.0f MB): %d\n", dev_, best,
                         y.live - from, (double) used / 1048576.0, y.live);
        std::lock_guard<std::mutex> lk(F->mu);
        auto& P = F->lp[(size_t) best];
        for (int s = from; s < y.live; ++s)
            if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
        if (used == 0) return;
    }
}

int Glm5Model::el_live(int il) const {
    if (elp_ == nullptr || il < 0 || il >= (int) elp_->L.size()) return INT_MAX;
    return elp_->L[(size_t) il].live;
}

// PLAN-vram-live (the VRAM line re-report): the pool's bytes still mapped, and the bytes the contexts hold
size_t Glm5Model::el_pool_mapped() const {
    if (elp_ == nullptr) return 0;
    size_t b = 0;
    for (const auto& y : elp_->L) b += y.mapped;
    return b;
}

size_t Glm5Model::el_held() const {
    if (el_.empty()) return 0;
    // el_backed_ counts what seq_activate / seq_grow backed; the first context's fixed part was backed at the load
    // (el_create), never added to it, and never given back - hold it too.
    return el_backed_ + el_.front()->fixed;
}

void Glm5Model::pool_take_back_all() {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->pool_take_back();
    cudaSetDevice(dev_);
}

// every part: s backs `tokens` positions; where the budget is short, expert slots give way first (the caller has
// nothing in flight and no prompt being read beside it)
bool Glm5Model::seq_reserve_all(int s, int64_t tokens, std::string& err) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->el_.empty() || s < 0 || s >= (int) m->el_.size()) continue;
        const Elastic& e = *m->el_[(size_t) s];
        size_t more = e.fixed_on ? 0 : e.fixed;
        for (const auto& r : e.grow) {
            const size_t need_g = el_need_bytes(r, tokens, e.gran);   // (G21: the ring floors at its resolve start)
            if (need_g > r.backed) more += need_g - r.backed;
        }
        if (!m->el_grow_room(more, err)) {   // (#8: the pool gives the shortfall the same way seq_grow now does)
            cudaSetDevice(dev_);
            return false;
        }
        if (!m->seq_grow(s, tokens, err)) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    cudaSetDevice(dev_);
    return true;
}
#else
struct Glm5Model::ElPool {};
bool Glm5Model::el_pool_possible() const { return false; }
uint8_t* Glm5Model::el_pool_alloc(const std::vector<std::array<size_t, 3>>&, std::vector<size_t>&, std::string&) {
    return nullptr;
}
void Glm5Model::el_pool_free() {}
bool Glm5Model::pool_give(size_t, std::string& err) {
    err = "glm elastic: not on HIP";
    return false;
}
void Glm5Model::pool_take_back() {}
void Glm5Model::pool_take_back_all() {}
int Glm5Model::el_live(int) const { return INT_MAX; }
size_t Glm5Model::el_pool_mapped() const { return 0; }
size_t Glm5Model::el_held() const { return 0; }
bool Glm5Model::seq_reserve_all(int s, int64_t tokens, std::string& err) { return seq_grow_all(s, tokens, err); }
#endif

// the state layout of an ELASTIC arena (ctx tokens): the fixed part first - the residual pair, then per layer (the
// NextN block's first) the KDA state + conv history or the DSA index rings - then every DSA layer's latent cache and
// pooled keys, each on a granule boundary so it can be backed from its start as positions arrive.  c's offsets and
// fixed bytes; `grow` gets each growing region's {offset, capacity, bytes a position, streamed ring?} in bytes.
// G21: with --kv-streaming (ring_rows = kv_resident_cells) the latent regions are the VRAM RING - ring_rows rows
// a layer, flagged so their grow follows glm_kv_ring_backed - and the context's rows live in the pinned host
// copy instead of the reservation (kv_stream_make's arena, granule-pinned as written since P125g).
static uint64_t el_layout_impl(const Glm5Geometry& g, bool lat_q8, int mtp_il, int l0, int l1, int64_t ctx,
                               int64_t ring_rows, size_t gran, Glm5Model::SeqCtx& c,
                               std::vector<std::array<double, 4>>& grow,
                               size_t& fixed, int64_t& snap_off, int64_t& pool_off) {
    const int64_t hc_dim = (int64_t) g.hc * g.n_embd;
    const int64_t max_pools = ctx / g.idx_kpool;
    const int64_t gfl = (int64_t) gran / 4;
    const auto up = [&](int64_t f) { return (f + gfl - 1) / gfl * gfl; };
    const double lat_bpt = lat_q8 ? (double) gf::lat8_rec_bytes(g.kv_lora) : (double) g.kv_lora * 2.0;
    const int64_t lat_rows = ring_rows > 0 ? ring_rows : ctx;   // (G21: streamed -> the ring, not the whole context)
    const int64_t lat_floats =
        lat_q8 ? (int64_t) gf::lat8_rec_bytes(g.kv_lora) / 4 * lat_rows : (int64_t) g.kv_lora * lat_rows / 2;
    for (auto* v : {&c.kda_S, &c.kda_conv, &c.dsa_lat, &c.dsa_ik, &c.dsa_ig, &c.dsa_pool})
        v->assign((size_t) g.n_layers + 1, 0);
    c.ik_ring = (int) std::min<int64_t>(ctx, 8192 + 64);
    int64_t floats = 2 * hc_dim;
    std::vector<int> dsa;
    if (mtp_il >= 0) dsa.push_back(mtp_il);
    for (int il = l0; il < l1; ++il) if (!g.is_recr(il)) dsa.push_back(il);
    for (const int il : dsa) {
        c.dsa_ik[(size_t) il] = floats;
        floats += (int64_t) g.idx_key * c.ik_ring;
        c.dsa_ig[(size_t) il] = floats;
        floats += (int64_t) g.idx_key * c.ik_ring;
    }
    int64_t n_rec = 0;
    for (int il = l0; il < l1; ++il)
        if (g.is_recr(il)) {
            c.kda_S[(size_t) il] = floats;
            floats += (int64_t) g.d_inner() * g.kda_head_dim;
            c.kda_conv[(size_t) il] = floats;
            floats += (int64_t) 3 * g.d_inner() * (g.d_conv - 1);
            ++n_rec;
        }
    // the sequence's snapshot (its recurrent states, its DSA layers' open index pools: snapshot_save's buffers)
    snap_off = floats;
    floats += n_rec * ((int64_t) g.d_inner() * g.kda_head_dim + (int64_t) 3 * g.d_inner() * (g.d_conv - 1));
    pool_off = floats;
    floats += (int64_t) dsa.size() * 2 * (g.idx_kpool - 1) * g.idx_key;
    floats = up(floats);
    fixed = (size_t) floats * sizeof(float);
    grow.clear();
    for (const int il : dsa) {
        c.dsa_lat[(size_t) il] = floats;
        grow.push_back({(double) floats * 4.0, (double) lat_floats * 4.0, lat_bpt, ring_rows > 0 ? 1.0 : 0.0});
        floats = up(floats + lat_floats);
        c.dsa_pool[(size_t) il] = floats;
        grow.push_back({(double) floats * 4.0, (double) g.idx_key * max_pools * 4.0, (double) g.idx_key * 4.0 / g.idx_kpool, 0.0});
        floats = up(floats + (int64_t) g.idx_key * max_pools);
    }
    c.max_ctx = ctx;
    c.bytes = fixed;
    return (uint64_t) floats * sizeof(float);
}

// SAGUARO_GLM_ELASTIC (the fast path; on by default since 1.2.5, =0 off; CUDA's virtual memory and since G20
// ROCm's too, where this build has hipMemCreate / hipMemMap): a reservation for ctx tokens with its fixed
// part backed and zeroed.  G21: with --kv-streaming the caller passes the resident window as ring_rows - the
// latent regions of the reservation are then the VRAM ring (backed as the resolve's slots fill, ctl[kKvCtlBacked])
// and the context's latent rows are the host copy's granules, not the reservation's.
bool Glm5Model::el_create(int64_t ctx, SeqCtx& c, std::string& err, bool back_fixed, int64_t ring_rows) {
#if !defined(GLM_VMM_HERE)
    (void) ctx;
    (void) c;
    (void) back_fixed;
    (void) ring_rows;
    err = "glm elastic: not on HIP (this ROCm's hipMemCreate / hipMemMap are not in the build)";
    return false;
#else
    const size_t gran = vmm_granule(dev_);
    if (gran == 0) {
        err = "glm elastic: no virtual memory management on CUDA" + std::to_string(dev_);
        return false;
    }
    std::vector<std::array<double, 4>> grow;
    size_t fixed = 0;
    int64_t snap_off = 0, pool_off = 0;
    const uint64_t va =
        el_layout_impl(g_, lat_q8_, mtp_il_, l0_, l1_, ctx, ring_rows, gran, c, grow, fixed, snap_off, pool_off);
    auto* e = new Elastic();
    e->dev = dev_;
    e->gran = gran;
    e->fixed = fixed;
    e->max_ctx = ctx;
    std::string why;
    e->base = vmm_reserve(dev_, (size_t) va, gran, why);
    e->va = (size_t) va;
    if (e->base == 0 || (back_fixed && !e->back(0, fixed, e->hfixed, true, why))) {
        if (e->base) vmm_addr_free(e->base, e->va);
        delete e;
        err = "glm elastic: CUDA" + std::to_string(dev_) + " could not reserve the context's address space or back " +
              std::to_string(fixed >> 20) + " MB of fixed state" + (why.empty() ? "" : " (" + why + ")");
        return false;
    }
    size_t gi = 0;
    for (const auto& gr : grow) {
        Elastic::Grow r;
        r.off = (size_t) gr[0];
        r.cap = (size_t) gr[1];
        r.bpt = gr[2];
        // (k4b: `prefix` records that the region abuts the backed fixed part - a layout marker now.  The grant no
        //  longer branches on it: every grow grants its own newly mapped span in chunks (vmm_back), abutting the
        //  base or behind a gap alike, so the old G16 prefix-vs-span split is gone with the 12-05 wall)
        r.prefix = gi == 0 && r.off == fixed;
        if (gr[3] != 0.0) {   // (G21) a streamed ring region: slots of the indexer's pool, ctl[kKvCtlBacked]'s count
            r.ring = true;
            r.page = (size_t) g_.idx_kpool;
            r.slot_bytes = r.page * (size_t) gr[2];
        }
        e->grow.push_back(r);
        ++gi;
    }
    if (back_fixed) {
        cudaMemset((void*) e->base, 0, fixed);
        e->fixed_on = true;
    }
    c.state = (float*) e->base;
    c.snap = (float*) e->base + snap_off;
    c.snap_pool = (float*) e->base + pool_off;
    el_.push_back(e);
    return true;
#endif
}

// this part: sequence s's fixed part backed (zeroed) out of the budget - a slot costs nothing until a conversation is in it
bool Glm5Model::seq_activate(int s, std::string& err) {
#if !defined(GLM_VMM_HERE)
    (void) s;
    (void) err;
    return true;
#else
    if (el_.empty() || s < 0 || s >= (int) el_.size()) return true;
    Elastic& e = *el_[(size_t) s];
    std::lock_guard<std::mutex> lk(el_mu_);
    if (e.fixed_on) return true;
    // paul-kv-giveway-164k-2 (RCA item E): the fixed part's budget check asks the pool too - a conversation
    // whose fixed part cannot be activated refusing while the pool holds slots is the refusal-while-cache-holds
    // path (the same hand-over seq_grow's granule loop and seq_reserve_all already use, el_grow_room ->
    // pool_give); the refusal stands only where the pool gave all it can (err names why).
    if (el_backed_ + e.fixed > el_budget_ && !el_grow_room(e.fixed, err)) {
        cudaSetDevice(dev_);
        return false;
    }
    if (el_backed_ + e.fixed > el_budget_) {
        err = "glm elastic: CUDA" + std::to_string(dev_) + " context budget (" + std::to_string(el_budget_ >> 20) +
              " MB) has no room for another conversation's state (the expert pool gave all it can)";
        return false;
    }
    cudaSetDevice(dev_);
    std::string why;
    if (!e.back(0, e.fixed, e.hfixed, true, why)) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        cudaGetLastError();
        err = "glm elastic: CUDA" + std::to_string(dev_) + " could not back a conversation's state (" +
              std::to_string(e.fixed >> 20) + " MB; " + std::to_string(fr >> 20) + " MB free on the card, budget " +
              std::to_string((el_budget_ - el_backed_) >> 20) + " MB left)" + (why.empty() ? "" : ": " + why);
        return false;
    }
    cudaMemset((void*) e.base, 0, e.fixed);
    e.fixed_on = true;
    el_backed_ += e.fixed;
    return true;
#endif
}

bool Glm5Model::seq_active(int s) const {
#if defined(GLM_VMM_HERE)
    if (s >= 0 && s < (int) el_.size()) return el_[(size_t) s]->fixed_on;
#else
    (void) s;
#endif
    return true;
}

bool Glm5Model::seq_holds(int s) const {
#if defined(GLM_VMM_HERE)
    if (s >= 0 && s < (int) el_.size()) return el_[(size_t) s]->tokens > 0 || (s > 0 && el_[(size_t) s]->fixed_on);
#else
    (void) s;
#endif
    return false;
}

bool Glm5Model::seq_grow(int s, int64_t tokens, std::string& err) {
#if !defined(GLM_VMM_HERE)
    (void) s;
    (void) tokens;
    (void) err;
    return true;
#else
    if (el_.empty() || s < 0 || s >= (int) el_.size()) return true;
    Elastic& e = *el_[(size_t) s];
    if (tokens <= e.tokens) return true;
    if (!e.fixed_on && !seq_activate(s, err)) return false;
    const int64_t step = el_step_positions();
    std::lock_guard<std::mutex> lk(el_mu_);
    if (tokens <= e.tokens) return true;
    if (tokens > e.max_ctx) {
        err = "glm elastic: " + std::to_string(tokens) + " positions exceed the context (" + std::to_string(e.max_ctx) + ")";
        return false;
    }
    // a step ahead, or just what is asked when the budget has no room for the step
    int64_t want = std::min<int64_t>(e.max_ctx, (tokens + step - 1) / step * step);
    size_t more = 0;
    for (const auto& r : e.grow) {
        const size_t need = el_need_bytes(r, want, e.gran);
        if (need > r.backed) more += need - r.backed;
    }
    if (el_backed_ + more > el_budget_) want = tokens;
    cudaSetDevice(dev_);
    std::string why_grow;
    for (auto& r : e.grow) {
        const size_t need_g = el_need_bytes(r, want, e.gran);
        while (r.backed < need_g) {
            // #8 (ksanislo/saguaro): where the budget has no room for the granule, the expert pool gives it
            // (el_grow_room - the one hand-over seq_reserve_all's callers already had); the refusal stands only
            // where the pool could not give (err names why)
            if (!el_grow_room(e.gran, err)) return false;
            if (!e.back(r.off + r.backed, e.gran, r.h, r.prefix && e.fixed_on, why_grow)) {
                err = "glm elastic: CUDA" + std::to_string(dev_) + " could not back context memory" +
                      (why_grow.empty() ? "" : " (" + why_grow + ")");
                return false;
            }
            r.backed += e.gran;
            el_backed_ += e.gran;
        }
    }
    e.tokens = want;
    kv_ctl_ring(s);   // (G21) the streamed ring grew: tell its resolve's clock how many slots are backed now
    return true;
#endif
}

// (G21) sequence s's streamed ring just changed its backed byte count: write ctl[kKvCtlBacked] of every one of
// its residency maps to the number of slots the reservation has backed (the min across the ring regions, so a grow
// that the budget stopped halfway still keeps the clock under what is mapped).  Zero means "the whole ring" and is
// only what a static (cudaMalloc'd) stream leaves behind; an elastic stream always carries a positive backed count
// before any resolve runs (the load grows it to the ring's floor, then every seq_grow / seq_release keeps it true).
void Glm5Model::kv_ctl_ring(int s) {
#if !defined(GLM_VMM_HERE)
    (void) s;
#else
    if (el_.empty() || s < 0 || s >= (int) el_.size()) return;
    Elastic& e = *el_[(size_t) s];
    int64_t slots = -1;   // (min backed slot count across the ring regions; -1: no ring regions on this part)
    for (const auto& r : e.grow)
        if (r.ring && r.slot_bytes > 0) {
            const int64_t b = (int64_t) (r.backed / r.slot_bytes);
            if (slots < 0 || b < slots) slots = b;
        }
    if (slots < 0) return;   // (this part's layout is the whole-context one: no ring, nothing to say)
    KvStream* K = s >= 0 && s < (int) seq_.size() ? seq_[(size_t) s].kv : nullptr;
    if (s == cur_seq_) K = kv_;
    if (K == nullptr) return;
    const int32_t v = (int32_t) slots;
    // (X7B) the maps' clock is said only when it moved: kv_ctl_ring is what writes ctl[kKvCtlBacked] (the reset
    // kernel leaves it alone), so ctl_ring - what these maps were last given - says whether the copy has anything
    // to bring.  Without it every grow of the ring regions copied 4 bytes to every DSA layer's map over the null
    // stream (a device-wide sync): once per grow, and a budget-tight card with the rows' grow window off grew on
    // every batched step - exactly the stall the 12-03 streamed rows A/B paid per step
    if (K->ctl_ring == v) return;
    cudaSetDevice(dev_);
    bool said = true;
    for (auto& m : K->map)
        if (m.ctl != nullptr && m.n_slots > 0)
            said = cudaMemcpy((char*) m.ctl + maya::kernels::kKvCtlBacked * 4, &v, 4, cudaMemcpyHostToDevice)
                       == cudaSuccess && said;
    K->ctl_ring = said ? v : -1;   // (a failed copy is said again on the next grow, as before the skip)
#endif
}

bool Glm5Model::seq_grow_all(int s, int64_t tokens, std::string& err) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->seq_grow(s, tokens, err)) return false;
    cudaSetDevice(dev_);
    return true;
}

// SAGUARO_GLM_ROWS_ELASTIC (X7, the batched decode on the split): the rows' paths bind no sequence and run no
// fast_layers, so nothing grows the elastic reservation under the positions their rows write (glm_rows.cu's
// rows_bind / rows_bind_win, glm_mtp_rows.cu's mtpw_draft_queue; the back-until rules are saguaro/core/mtp_rows.hpp).
// seq_grow with the counters and the line that prove the rows backed the contexts as they went - the line is per
// part (the counters are), once on a part's first grow and every 64th after it: in a run with room to spare a grow
// only happens at the 256-position step boundaries (el_step_positions), so the line is rare where the feature is
// merely standing by.  Where the budget has no room for that step seq_grow backs exactly what is asked, so the ask
// carries the grow window: SAGUARO_GLM_ROWS_ELASTIC_GROW positions past what the step writes (12-03 T4 log: one
// position per batched step, one VMM map a step through the whole conversation)
bool Glm5Model::seq_grow_rows(int s, int64_t tokens, std::string& err) {
    if (el_.empty()) return true;   // (the static carve: nothing to back)
    const int64_t had = seq_backed(s);
    // the grow window (mtp_rows_grow_back, SAGUARO_GLM_ROWS_ELASTIC_GROW), taken only where the budget pays for it
    // NOW (seq_can_grow, the same byte math as seq_grow's fallback): the wide ask must never turn a step the exact
    // ask could back into a refused one
    int64_t ask = tokens;
    if (const int grow = rows_elastic_grow(); grow > 0 && tokens < seq_max_ctx(s)) {
        const int64_t wide = mtp_rows_grow_back(tokens, grow, seq_max_ctx(s));
        if (wide > tokens && seq_can_grow(s, wide)) ask = wide;
    }
    if (!seq_grow(s, ask, err)) {
        if (ask == tokens) return false;   // (the step's own positions do not fit either: the refusal it always was)
        err.clear();   // (the window lost the budget race after the check - ask exactly, as before the window)
        if (!seq_grow(s, tokens, err)) return false;
    }
    const int64_t now = seq_backed(s);
    if (now <= had) return true;
    ++rows_el_grows_;
    rows_el_positions_ += (uint64_t) (now - had);
    if (rows_el_grows_ == 1 || rows_el_grows_ % 64 == 0)
        std::fprintf(stderr, "glm rows elastic: CUDA%d the batched rows backed %lld more positions of sequence %d "
                             "(%llu grows, %llu positions in all)\n", dev_, (long long) (now - had), s,
                     (unsigned long long) rows_el_grows_, (unsigned long long) rows_el_positions_);
    return true;
}

bool Glm5Model::seq_can_grow(int s, int64_t tokens) const {
#if !defined(GLM_VMM_HERE)
    (void) s;
    (void) tokens;
    return true;
#else
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->el_.empty()) continue;
        if (s < 0 || s >= (int) m->el_.size() || tokens > m->el_[(size_t) s]->max_ctx) return false;
        const Elastic& e = *m->el_[(size_t) s];
        size_t more = e.fixed_on ? 0 : e.fixed;
        for (const auto& r : e.grow) {
            const size_t need_g = el_need_bytes(r, tokens, e.gran);   // (G21: the ring floors at its resolve start)
            if (need_g > r.backed) more += need_g - r.backed;
        }
        if (m->el_backed_ + more > m->el_budget_) return false;
    }
    return true;
#endif
}

// the caller has nothing of s in flight; its state from the context-sized caches on is gone (reset or reload it)
void Glm5Model::seq_release(int s, bool all) {
    // (bl1) a prompt read in flight on s holds it: the Reader writes s's state, its elastic backing and its KV
    // stream from its View while the decode binds other sequences, and the give-back below (kv_unpin, the
    // unbacking) would unmap memory under the read.  The scheduler's choosers already skip a reading request's
    // context (it is busy from its admission to its end); this is the same rule at the engine's door - the
    // release waits for the read (prefill_finish).  A refusal: the caller's room stays unfound and it falls
    // through to its next answer (another context's memory, the expert pool's slots, or the request ends)
    if (s >= 0)
        for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
            if (m->pf_hold_seq() == s) {
                static std::atomic<bool> said{false};   // (once: a refusal is the rule's defence, not expected)
                if (!said.exchange(true))
                    std::fprintf(stderr, "glm: sequence %d is not released - a prompt read holds it (bl1)\n", s);
                return;
            }
    // P125g (give-back): sequence s's pinned host latent copy goes back with its context - on every platform (the
    // host copy grows granule-wise everywhere, and since G20 the elastic VRAM mechanism does too, CUDA's and
    // ROCm's alike, where the build has the virtual memory API).
    // A bound sequence keeps its stream in kv_, its SeqCtx in none; the card sync is what makes unregistering safe.
    // The loops below switch the thread's device per split part - so the device is saved here and given back at
    // the end on every platform (as kv_pinned_release does): on HIP every later
    // per-thread call after a seq_release would otherwise run on the last part's card.
    int cur = 0;
    cudaGetDevice(&cur);
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        KvStream* K = s >= 0 && s < (int) m->seq_.size() ? m->seq_[(size_t) s].kv : nullptr;
        if (m->cur_seq_ == s) K = m->kv_;
        if (K == nullptr || K->arena.empty() || K->arena.pinned_bytes() == 0) continue;
        cudaSetDevice(m->dev_);
        cudaDeviceSynchronize();
        kv_unpin(K);
    }
#if defined(GLM_VMM_HERE)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->el_.empty() || s < 0 || s >= (int) m->el_.size()) continue;
        std::lock_guard<std::mutex> lk(m->el_mu_);
        Elastic& e = *m->el_[(size_t) s];
        cudaSetDevice(m->dev_);
        cudaDeviceSynchronize();
        for (auto& r : e.grow) {
            vmm_unback(m->dev_, e.base, r.off, r.backed, e.gran, r.h);   // (CUDA: one span call; HIP: one unmap
            m->el_backed_ -= r.backed;                                   //  an allocation, per granule)
            r.backed = 0;
        }
        m->kv_ctl_ring(s);   // (G21) the ring is given back: its maps' clock cap goes with it (the next grow,
                             //  which every conversation's first step is, says the new backed count first)
        e.tokens = 0;
        if (all && s > 0 && e.fixed_on) {   // the whole slot: free until a conversation is in it again
            vmm_unback(m->dev_, e.base, 0, e.fixed, e.gran, e.hfixed);
            m->el_backed_ -= e.fixed;
            e.fixed_on = false;
        }
    }
#else
    (void) s;
    (void) all;
#endif
    cudaSetDevice(cur);   // (the thread's device, as it was when the caller came in - on every platform)
}

int64_t Glm5Model::seq_backed(int s) const {
#if defined(GLM_VMM_HERE)
    if (s >= 0 && s < (int) el_.size()) return el_[(size_t) s]->tokens;
#else
    (void) s;
#endif
    return max_ctx_;
}

void Glm5Model::el_destroy() {
#if defined(GLM_VMM_HERE)
    if (el_.empty()) return;
    cudaSetDevice(dev_);
    cudaDeviceSynchronize();
    for (Elastic* e : el_) {
        for (auto& r : e->grow) vmm_unback(dev_, e->base, r.off, r.backed, e->gran, r.h);
        if (e->fixed_on) vmm_unback(dev_, e->base, 0, e->fixed, e->gran, e->hfixed);
        vmm_addr_free(e->base, e->va);
        delete e;
    }
    el_.clear();
    el_backed_ = 0;
#endif
}

void Glm5Model::seq_bind(int s) {
    ckpt_join();   // (ckpt_save_snapshot reads snap_ / snap_pool_)
    if (seq_.empty() || s == cur_seq_ || s < 0 || s >= (int) seq_.size()) return;
    SeqCtx& o = seq_[(size_t) cur_seq_];
    o.state = state_;
    o.pos = pos_;
    o.snap = snap_;
    o.snap_pool = snap_pool_;
    o.snap_pos = snap_pos_;
    o.kda_bak = kda_bak_;
    o.last_tok = last_tok_;
    o.img_pos = std::move(img_pos_);
    o.img_rows = std::move(img_rows_);
    o.max_ctx = max_ctx_;
    o.bytes = state_bytes_;
    o.ik_ring = ik_ring_;
    std::swap(o.kda_S, kda_S_);
    std::swap(o.kda_conv, kda_conv_);
    std::swap(o.dsa_lat, dsa_lat_);
    std::swap(o.dsa_ik, dsa_ik_);
    std::swap(o.dsa_ig, dsa_ig_);
    std::swap(o.dsa_pool, dsa_pool_);
    std::swap(o.pool, pool_x_);       // (the pooled indexer keys' side arena: it belongs to the sequence, cap and all;
    std::swap(o.pool_cap, pool_xcap_);   //  null on the elastic state, whose cache rides in its reservation)
    o.kv = kv_;   // (KV streaming: the bound sequence's stream lives in kv_, its SeqCtx holds none)
    SeqCtx& n = seq_[(size_t) s];
    state_ = n.state;
    pos_ = n.pos;
    snap_ = n.snap;
    snap_pool_ = n.snap_pool;
    snap_pos_ = n.snap_pos;
    kda_bak_ = n.kda_bak;
    last_tok_ = n.last_tok;
    img_pos_ = std::move(n.img_pos);
    img_rows_ = std::move(n.img_rows);
    n.img_pos.clear();
    n.img_rows.clear();
    max_ctx_ = n.max_ctx;
    state_bytes_ = n.bytes;
    ik_ring_ = n.ik_ring;
    std::swap(n.kda_S, kda_S_);
    std::swap(n.kda_conv, kda_conv_);
    std::swap(n.dsa_lat, dsa_lat_);
    std::swap(n.dsa_ik, dsa_ik_);
    std::swap(n.dsa_ig, dsa_ig_);
    std::swap(n.dsa_pool, dsa_pool_);
    std::swap(n.pool, pool_x_);
    std::swap(n.pool_cap, pool_xcap_);
    pool_xbytes_ = pool_x_ != nullptr ? (uint64_t) dsa_layers().size() * (uint64_t) pool_xcap_ *
                                            (uint64_t) g_.idx_key * sizeof(float)
                                      : 0;
    kv_ = n.kv;
    n.kv = nullptr;
    cur_seq_ = s;
}

void Glm5Model::seq_bind_all(int s) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->seq_bind(s);
}

// load_pack's state layout (fast path) for a context of ctx tokens: the residual pair, then the NextN block's DSA
// caches, then this part's layers - the offsets into c's vectors, the bytes returned.  The pooled indexer keys are
// not in the state arena: their offsets count into this sequence's side arena (c.pool, c.pool_cap), which starts
// at kPoolCachePositions' pools and grows with the conversation (glm_memory.hpp, pool_reserve_seq).
uint64_t Glm5Model::seq_layout(int64_t ctx, SeqCtx& c) const {
    const Glm5Geometry& g = g_;
    const int64_t hc_dim = (int64_t) g.hc * g.n_embd;
    int64_t floats = 2 * hc_dim;
    // (KV streaming: the arena holds the VRAM slots of kv_resident_cells positions, as load_pack lays it out)
    const int64_t kv_cells = kv_resident_cells(g.idx_kpool, ctx);
    const int64_t lat_rows = kv_cells > 0 ? kv_cells : ctx;
    const int64_t lat_floats = lat_q8_ ? (int64_t) gf::lat8_rec_bytes(g.kv_lora) / 4 * lat_rows
                                       : (int64_t) g.kv_lora * lat_rows / 2;
    for (auto* v : {&c.kda_S, &c.kda_conv, &c.dsa_lat, &c.dsa_ik, &c.dsa_ig, &c.dsa_pool})
        v->assign((size_t) g.n_layers + 1, 0);
    c.ik_ring = (int) std::min<int64_t>(ctx, 8192 + 64);
    c.pool_cap = glmfast::glm_pool_rows_start(ctx / std::max(1, g.idx_kpool), g.idx_kpool);
    int pool_slot = 0;
    const auto dsa = [&](int il) {
        c.dsa_lat[(size_t) il] = floats;
        floats += lat_floats;
        c.dsa_ik[(size_t) il] = floats;
        floats += (int64_t) g.idx_key * c.ik_ring;
        c.dsa_ig[(size_t) il] = floats;
        floats += (int64_t) g.idx_key * c.ik_ring;
        c.dsa_pool[(size_t) il] = (int64_t) pool_slot++ * c.pool_cap * g.idx_key;
    };
    if (mtp_il_ >= 0) dsa(mtp_il_);
    for (int il = l0_; il < l1_; ++il) {
        if (g.is_recr(il)) {
            c.kda_S[(size_t) il] = floats;
            floats += (int64_t) g.d_inner() * g.kda_head_dim;
            c.kda_conv[(size_t) il] = floats;
            floats += (int64_t) 3 * g.d_inner() * (g.d_conv - 1);
        } else {
            dsa(il);
        }
    }
    c.max_ctx = ctx;
    c.bytes = (uint64_t) floats * sizeof(float);
    return c.bytes;
}

// SAGUARO_GLM_SEQS=<n> (1 or more; the engine's 8-cap is gone, PLAN-p7-glm-port-1): n - 1 more state arenas
// on this part, zeroed - each for SAGUARO_GLM_SEQ_CTX tokens (default: the engine's context; at least 8320,
// at most the context).  The bound is the runtime's admission's, not the engine's; a card that cannot back
// the arenas says so below.  Called by load_pack right after the first arena, so the expert pool is sized
// from what is left.
bool Glm5Model::seq_alloc_arenas(std::string& err) {
    const char* v = getenv("SAGUARO_GLM_SEQS");
    const int n = v ? std::max(1, std::atoi(v)) : 1;
    if (n <= 1) return true;
    int64_t ctx = max_ctx_;
    if (const char* c = getenv("SAGUARO_GLM_SEQ_CTX")) ctx = std::max<int64_t>(8320, std::min<int64_t>(max_ctx_, std::atoll(c)));
    cudaSetDevice(dev_);
    seq_.assign((size_t) n, SeqCtx{});
    // the first sequence's layout recomputed must be the one load_pack made, or the others' would be wrong
    SeqCtx check;
    if (el_.empty() && (seq_layout(max_ctx_, check) != state_bytes_ || check.dsa_pool != dsa_pool_ ||
                        check.kda_conv != kda_conv_ || check.dsa_lat != dsa_lat_ || check.ik_ring != ik_ring_)) {
        err = "glm multi: the state layout does not match load_pack's (this build cannot run SAGUARO_GLM_SEQS)";
        return false;
    }
    seq_[0].state = state_;
    uint64_t more = 0;
    // (G21) --kv-streaming beside the elastic state: the reservation's latent regions are the ring (the same
    // window the first sequence got at the load), and every sequence streams from its own host rows + maps.
    const int64_t el_ring = el_.empty() ? 0 : kv_resident_cells(g_.idx_kpool, max_ctx_);
    if (!el_.empty()) {   // elastic: every sequence reserves the whole context, backs what it writes
        for (int s = 1; s < n; ++s) {
            SeqCtx& c = seq_[(size_t) s];
            if (!el_create(max_ctx_, c, err, false, el_ring)) return false;   // backed when a conversation is admitted to it
            more += c.bytes;
            if (el_ring > 0) {
                c.kv = kv_stream_make(el_ring, max_ctx_, err);   // (its own host granules and residency maps)
                if (c.kv == nullptr && !err.empty()) return false;   // (null with err empty: no DSA layer on this part)
            }
        }
        std::fprintf(stderr, "glm elastic: CUDA%d %d sequences of %lld tokens each; the first's state (%.2f GB) backed, the "
                     "others' (%.2f GB each) when a conversation is in them, context caches as written, %.2f GB "
                     "budget\n", dev_, n, (long long) max_ctx_, (double) state_bytes_ / 1e9,
                     (double) (n > 1 ? more / (n - 1) : 0) / 1e9, (double) el_budget_ / 1e9);
    }
    for (int s = 1; s < n && el_.empty(); ++s) {
        SeqCtx& c = seq_[(size_t) s];
        seq_layout(ctx, c);
        float* a = nullptr;
        if (cudaMalloc(&a, c.bytes) != cudaSuccess) {
            cudaGetLastError();
            err = "pack: sequence state " + std::to_string(s) + " of " + std::to_string(n) + " (" +
                  std::to_string(c.bytes >> 20) + " MB) does not fit on CUDA" + std::to_string(dev_) +
                  " - fewer SAGUARO_GLM_SEQS or a smaller SAGUARO_GLM_SEQ_CTX";
            return false;
        }
        cudaMemset(a, 0, c.bytes);
        c.state = a;
        more += c.bytes;
        // its own pooled indexer keys (the same side arena the bound sequence swaps it with; grows on use)
        const std::vector<int> dls = dsa_layers();
        if (c.pool_cap > 0 && !dls.empty()) {
            const uint64_t pb = (uint64_t) dls.size() * (uint64_t) c.pool_cap * (uint64_t) g_.idx_key * sizeof(float);
            if (cudaMalloc(&c.pool, (size_t) pb) != cudaSuccess) {
                cudaGetLastError();
                err = "pack: the pooled indexer keys of sequence " + std::to_string(s) + " (" +
                      std::to_string(pb >> 20) + " MB) do not fit on CUDA" + std::to_string(dev_);
                return false;
            }
            cudaMemset(c.pool, 0, (size_t) pb);
            for (size_t i = 0; i < dls.size(); ++i)
                c.dsa_pool[(size_t) dls[i]] = (int64_t) i * c.pool_cap * g_.idx_key;
            more += pb;
        }
        // KV streaming: its own host copy and residency maps (a context of the window or less is not streamed)
        const int64_t kv_cells = kv_resident_cells(g_.idx_kpool, ctx);
        if (kv_cells > 0) {
            c.kv = kv_stream_make(kv_cells, ctx, err);
            if (c.kv == nullptr && !err.empty()) return false;
        }
    }
    // every sequence's snapshot (its recurrent states and the open key pool: the prompt cache, PAUSE) now as well:
    // made on demand, after the expert pool had taken the card, only the first found room
    const Glm5Geometry& g = g_;
    const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
    int n_rec = 0;
    for (int il = l0_; il < l1_; ++il) n_rec += g.is_recr(il) ? 1 : 0;
    const size_t pool_floats = dsa_layers().size() * 2 * (size_t) ((g.idx_kpool - 1) * g.idx_key);
    for (int s = 0; s < n; ++s) {
        float*& snap = s == 0 ? snap_ : seq_[(size_t) s].snap;
        float*& snap_pool = s == 0 ? snap_pool_ : seq_[(size_t) s].snap_pool;
        if ((snap == nullptr && n_rec > 0 && cudaMalloc(&snap, (size_t) n_rec * run * sizeof(float)) != cudaSuccess) ||
            (snap_pool == nullptr && pool_floats > 0 &&
             cudaMalloc(&snap_pool, pool_floats * sizeof(float)) != cudaSuccess)) {
            cudaGetLastError();
            err = "pack: the snapshot of sequence " + std::to_string(s) + " of " + std::to_string(n) +
                  " does not fit on CUDA" + std::to_string(dev_) + " - fewer conversations at once (--parallel)";
            return false;
        }
        more += (uint64_t) ((n_rec > 0 ? (size_t) n_rec * run : 0) + pool_floats) * sizeof(float);
    }
    if (el_.empty())
        std::fprintf(stderr, "glm multi: CUDA%d %d sequence states: the first for %lld tokens (%.2f GB), %d more for %lld "
                     "(%.2f GB in all, with every sequence's snapshot)\n", dev_, n, (long long) max_ctx_,
                     (double) state_bytes_ / 1e9, n - 1, (long long) ctx, (double) more / 1e9);
    // several conversations drafting at once (SAGUARO_GLM_MULTI_MTP): their windows' buffers, before the pool too
    if (multi_mtp_setting() > 0 && !mtpw_alloc(err)) return false;
    // one GPU decodes the sequences together; opt-in split rows need the same activations on every part, before its pool
    if (n_parts_ == 1 || split_rows_setting() > 0) return rows_alloc(err);
    return true;
}

bool Glm5Model::seq_pipe_ready(std::string& err) {
    const Glm5Geometry& g = g_;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->seq_.empty()) {
            err = "glm multi: one sequence state only (SAGUARO_GLM_SEQS)";
            return false;
        }
        cudaSetDevice(m->dev_);
        for (auto& c : m->seq_) {
            if (c.hop_h != nullptr) continue;
            if (cudaHostAlloc((void**) &c.hop_h, (size_t) g.hc * g.n_embd * sizeof(float), cudaHostAllocPortable) !=
                    cudaSuccess ||
                cudaHostAlloc((void**) &c.emb_h, (size_t) g.n_embd * sizeof(float), cudaHostAllocPortable) !=
                    cudaSuccess ||
                cudaHostAlloc((void**) &c.tok_h, sizeof(int), cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.ev_hop, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.ev_done, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "glm multi: the pipeline buffers did not allocate";
                return false;
            }
        }
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::token_head(std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    gf::head_prep(state_, w_.at("output_norm.weight"), g.norm_eps, g.n_embd, F->head_x, F->head_xq, F->cs);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, F->head_xq, F->head_x, sc_ + sc_logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (gf::mv(&o, 1, F->cs)) return true;
    err = "glm multi: output head";
    return false;
}

bool Glm5Model::multi_issue(int s, int32_t token, const maya::kernels::SamplerParams& sp, std::string& err) {
    if (s < 0 || s >= seq_count() || seq_.empty()) {
        err = "glm multi: no sequence " + std::to_string(s);
        return false;
    }
    if (seq_[0].hop_h == nullptr && !seq_pipe_ready(err)) return false;
    const Glm5Geometry& g = g_;
    seq_bind_all(s);
    FastState* F = fast_;
    SeqCtx& c = seq_[(size_t) s];
    const int64_t p = pos_++;
    if (p + 1 >= max_ctx_) {
        err = "glm multi: the context is full";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm multi: no embedding dequantizer";
        return false;
    }
    // this sequence's own pinned row: its previous token has completed (multi_take), so no copy still reads it
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), c.emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(c.emb_h, img, (size_t) g.n_embd * sizeof(float));
    cudaSetDevice(dev_);
    cudaMemcpyAsync(F->emb, c.emb_h, (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice, F->cs);
    gf::embed_streams(F->emb, state_, g.n_embd, F->cs);
    if (!fast_layers(p, false, err)) return false;
    Glm5Model* tail = this;
    const size_t hop = (size_t) g.hc * g.n_embd * sizeof(float);
    for (Glm5Model* B = split_next_.get(); B != nullptr; B = B->split_next_.get()) {
        SeqCtx& ca = tail->seq_[(size_t) s];
        cudaSetDevice(tail->dev_);
        cudaMemcpyAsync(ca.hop_h, tail->state_, hop, cudaMemcpyDeviceToHost, tail->fast_->cs);
        cudaEventRecord(ca.ev_hop, tail->fast_->cs);
        cudaSetDevice(B->dev_);
        B->pos_ = pos_;
        cudaStreamWaitEvent(B->fast_->cs, ca.ev_hop, 0);
        cudaMemcpyAsync(B->state_, ca.hop_h, hop, cudaMemcpyHostToDevice, B->fast_->cs);
        if (!B->fast_layers(p, true, err)) return false;
        tail = B;
    }
    FastState* FT = tail->fast_;
    SeqCtx& ct = tail->seq_[(size_t) s];
    cudaSetDevice(tail->dev_);
    if (!tail->token_head(err)) return false;
    // the logits are the tail's shared scratch: the draw goes on the same stream right behind them, before the next
    // sequence's head can write them again
    if ((sp.greedy || sp.temperature <= 0.0f) && sp.penalty_last_n <= 0)   // (penalties: the sampler's greedy pick)
        gf::argmax(tail->sc_ + tail->sc_logits, g.n_vocab, FT->tok, FT->cs);
    else
        tail->pick_tokens(tail->sc_ + tail->sc_logits, 1, sp, nullptr, 0, FT->tok, FT->cs);
    cudaMemcpyAsync(ct.tok_h, FT->tok, sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
    cudaEventRecord(ct.ev_done, FT->cs);
    cudaSetDevice(dev_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm multi: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int Glm5Model::multi_take(int s, std::string& err) {
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    SeqCtx& ct = tail->seq_[(size_t) s];
    cudaSetDevice(tail->dev_);
    if (!glmfast::wait_event(ct.ev_done, "glm multi token", err)) return -1;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->fast_->route_ok(err)) return -1;
    if (gf::launch_errors() > 0) {
        err = "glm multi: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return -1;
    }
    cudaSetDevice(dev_);
    const int tok = ct.tok_h[0];
    if (s == cur_seq_) last_tok_ = tok;
    else seq_[(size_t) s].last_tok = tok;
    return tok;
}

bool Glm5Model::multi_boundary(std::string& err) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    return true;
}

}  // namespace maya::core
