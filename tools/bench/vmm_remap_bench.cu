// tools/bench/vmm_remap_bench.cu - the P2.5 remap-binding micro-benchmark (ref/ARCH-saguaro.md section 20, risk
// R3; ref/CARD-TESTS.md CB0).  One source for CUDA and HIP: a CUDA build includes <cuda.h> + <cuda_runtime.h>,
// a HIP build (-DMAYA_USE_HIP=1, include/saguaro on the path) goes through include/saguaro/hip_compat/cuda_runtime.h,
// which maps every cuda* name below; the virtual-memory layer itself is the engines' proven shape (src/ling/
// ling_vmm.hpp, src/ik2/ik2_vmm.hpp): driver entry points resolved by name on CUDA (no libcuda link), ROCm's
// own hipMem* API on HIP, one allocation per granule with the handle held until the release, the reservation
// at alignment 0, the grant over the freshly mapped span, unmap granule by granule.
//
// It answers section 20's question - is remapping a conversation's physical chunks into a row's fixed VA window
// (5.5) cheap and safe enough on this backend and OS - and prints the pass/fail verdict per backend:
//
//   item 1   map + set access of N granules into a reserved window, then unmap of the same N; N in
//            {16, 64, 280, 1024, 4096}; median and p99 of `reps` (200) after `warmup` (20) repetitions.
//   item 2   the same bind/unbind while a ~50 ms busy kernel runs back-to-back on another stream over a
//            different allocation: does map/unmap block until it ends, and how much does it slow?
//   item 3   graph correctness: a captured attention-like kernel (block partials + ordered reduce) reads the
//            row window and writes a checksum.  Remap the window to a second chunk set with identical content
//            and replay the SAME graph exec: the checksum must match bitwise, `flips` (1000) alternations,
//            no graph update.
//   item 4   first touch: replay 1 vs replay 10 after a remap of `graph-n` (280) granules, per cycle.
//   item 5   the pointer-table cost: the same kernel reading its base from a device table updated by a
//            captured memcpy node; rows {1, 4, 8, 32}; the overhead over the direct-window graph.
//   item 5a  items 1 and 3 again while a decode-like loop runs continuously on two other streams (D-025):
//            if those kernels' median exceeds 1.02x their solo median, or their timeline shows a gap > 1 ms,
//            the backend FAILS.
//   item 6   (--step-kernels K) the per-kernel estimate from 5: K x the pointer-table kernel's median at
//            --step-rows rows.  The real T4 decode-step A/B is the engine's (P3 item 6); this is section 20's
//            "per-kernel numbers from 5 times the attention kernels per step" fallback.
//   --selftest  the engine's load-time 10-iteration self-test (ARCH 5.5), adopted onto the shared core (P2.5):
//            step 1 IS binding_selftest_map_checksum_unmap() (runtime/mem/include/saguaro/mem/
//            binding_selftest_core.hpp) - the same map/checksum/unmap code the engine's load probe runs,
//            device pin and pin fail-fast inherited; step 2 is the bench's richer on-card step kept AROUND
//            the core - a captured graph replayed across a remap with the kernel-side checksum over the
//            --selftest-n window.  exit 0 passes, 1 fails.
//
// Pass bar (section 20), per backend:
//   (a) bind 280 granules <= 5 ms p99, unbind <= 5 ms p99;
//   (b) no blocking in item 2 (the binds stay inside the 5 ms bar while the busy kernel runs), and 5a passes;
//   (c) 1000/1000 bitwise;
//   (d) first replay <= 1.05x steady.
// Fallback bar: the pointer table adds <= 0.5 % of a T4 decode step at 1 and 4 rows (~63 us); over that goes
// back to Ken (D-025).  Verdict: REMAP when VMM is supported and (a)-(d) + 5a pass, else POINTER-TABLE.
//
// Build and run per host (exact commands): tools/bench/README.md.  Output: the table below, the verdict, and
// the raw CSV (--csv PATH, default vmm_remap_bench.csv) for REPORT-vmm-remap.md.
// The --selftest adoption compiles the engine's shared core (binding_selftest_core.hpp) into the tool, so the
// builds add the two include roots and the core's implementation (engines/qfn/src/core/vmm.cpp - the same
// VMM layer the engine's load probe drives):
//
//   nvcc  -O3 -std=c++20 -arch=sm_75 -pthread -Iengines/qfn/include -Iruntime/mem/include \
//         -o vmm_remap_bench tools/bench/vmm_remap_bench.cu engines/qfn/src/core/vmm.cpp   (mangonel)
//   hipcc -O3 -std=c++20 --offload-arch=gfx1201 -DMAYA_USE_HIP=1 -DSAGUARO_USE_HIP=1 -Iinclude/saguaro \
//         -Iinclude/saguaro/hip_compat -Iengines/qfn/include -Iruntime/mem/include -pthread \
//         -o vmm_remap_bench tools/bench/vmm_remap_bench.cu engines/qfn/src/core/vmm.cpp    (mortar)

#if defined(MAYA_USE_HIP)
#include "hip_compat/cuda_runtime.h"   // -Iinclude/saguaro: the AMD build's shim (maps every cuda* name used here)
#else
#include <cuda.h>
#include <cuda_runtime.h>
#endif

// P2.5 adoption (PLAN-p25-merge): the shared remap-probe core - the engine's load-time self-test loop, the
// device pin and the pin fail-fast (binding_selftest_core.hpp's header names this file as the adopter).
// Needs -Iruntime/mem/include -Iengines/qfn/include on the build (the README's commands carry them).
#include "saguaro/mem/binding_selftest_core.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------- the bars (ARCH 20; do not tune)

static const double BIND_BAR_MS = 5.0;        // (a) bind/unbind 280 granules, p99
static const double CONTENTION_RATIO = 1.02;  // 5a (D-025): decode-like kernels over 1.02x their solo median
static const double CONTENTION_GAP_MS = 1.0;  // 5a (D-025): a timeline gap over 1 ms
static const double FIRST_TOUCH_RATIO = 1.05; // (d) first replay over steady
static const int FLIPS = 1000;                // (c) item 3's alternations, bitwise
static const double FALLBACK_BAR_US = 63.0;   // 0.5 % of a T4 decode step at 1 and 4 rows
static const int SELFTEST_ITERS = 10;         // ARCH 5.5's load-time self-test iterations

static const int NS[] = {16, 64, 280, 1024, 4096};   // item 1's granule counts
static const int N_COUNT = 5;
static const size_t GRAN_FLOOR = 2ull << 20;         // the engines' proven 2 MiB step (ling's hip_alloc_step)

// ---------------------------------------------------------------- small helpers

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() * 1e-6;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    return v[n];
}

static double pct99(std::vector<double> v) {
    if (v.empty()) return 0.0;
    if (v.size() == 1) return v[0];
    size_t i = (size_t) (0.99 * (double) (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + i, v.end());
    return v[i];
}

static double max_of(const std::vector<double>& v) { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()); }

static bool pow2(size_t x) { return x != 0 && (x & (x - 1)) == 0; }

static const char* ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        return nullptr;
    }
    return what;
}

#define CK(x) do { if (!ck((x), #x)) std::exit(1); } while (0)

// the deterministic window content: every set gets the same, so a remap must not change the checksum
__host__ __device__ static inline uint32_t cell_hash(uint32_t i, uint32_t seed) {
    uint32_t v = i * 2654435761u + seed * 40503u + 12345u;
    v ^= v >> 13;
    v *= 1274126177u;
    v ^= v >> 16;
    return v;
}

// the checksum the kernels compute: a position-weighted sum of the cells - integer sums are exact whatever
// the order, so the host's own sum matches bitwise (a plain sum of the fill values would be constant-folded
// to a degenerate figure; the weight keeps every cell's content in the result)
static uint64_t expected_checksum(size_t n32, uint32_t seed) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n32; ++i) sum += (uint64_t) cell_hash((uint32_t) i, seed) * (uint64_t) (i + 1);
    return sum;
}

// ---------------------------------------------------------------- the VMM layer (the engines' proven shape)

struct VmmQuery {
    bool ok = false;
    size_t gran_min = 0;
    size_t gran_rec = 0;
    size_t gran = 0;          // the granule the bench binds in (what the verdict is about)
    std::string why;
};

#if !defined(MAYA_USE_HIP)

// CUDA: the driver's virtual-memory calls, taken from the runtime by name (no libcuda link - src/ling/
// ling_vmm.hpp and src/core/glm_multi.cu's pattern), so the tool links against the runtime alone.
struct VmmApi {
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
    bool ok = false;
};

static const VmmApi& vmm_api() {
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
               get("cuMemGetAllocationGranularity", (void**) &r.granularity);
        return r;
    }();
    return v;
}

static bool vmm_api_present() { return vmm_api().ok; }

static CUmemAllocationProp vmm_prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

static int vmm_supported(int dev, bool* sup) {
    int s = 0;
    if (cudaDeviceGetAttribute(&s, cudaDevAttrVirtualMemoryManagementSupported, dev) != cudaSuccess) return 1;
    if (sup) *sup = s != 0;
    return 0;
}

static int vmm_gran_query(int dev, bool minimum, size_t* out) {
    const CUmemAllocationProp p = vmm_prop(dev);
    const CUmemAllocationGranularity_flags o =
        minimum ? CU_MEM_ALLOC_GRANULARITY_MINIMUM : CU_MEM_ALLOC_GRANULARITY_RECOMMENDED;
    return (int) vmm_api().granularity(out, &p, o);
}

static int vmm_reserve(uint64_t* base, size_t va) {
    return (int) vmm_api().reserve((CUdeviceptr*) base, va, 0, 0, 0);
}
static int vmm_addr_free(uint64_t base, size_t va) { return (int) vmm_api().addr_free((CUdeviceptr) base, va); }
static int vmm_create(int dev, size_t bytes, uint64_t* h) {
    const CUmemAllocationProp p = vmm_prop(dev);
    CUmemGenericAllocationHandle hd = 0;
    int rc = (int) vmm_api().create(&hd, bytes, &p, 0);
    *h = (uint64_t) hd;
    return rc;
}
static int vmm_release(uint64_t h) { return h ? (int) vmm_api().release((CUmemGenericAllocationHandle) h) : 0; }
static int vmm_map(uint64_t base, size_t off, size_t bytes, uint64_t h) {
    return (int) vmm_api().map((CUdeviceptr) (base + off), bytes, 0, (CUmemGenericAllocationHandle) h, 0);
}
static int vmm_unmap(uint64_t base, size_t off, size_t bytes) {
    return (int) vmm_api().unmap((CUdeviceptr) (base + off), bytes);
}
static int vmm_access(int dev, uint64_t base, size_t bytes) {
    CUmemAccessDesc ad{};
    ad.location = vmm_prop(dev).location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return (int) vmm_api().access((CUdeviceptr) base, bytes, &ad, 1);
}
static const char* vmm_err(int rc) {
    static thread_local char buf[64];
    std::snprintf(buf, sizeof buf, "cuda driver %d", rc);
    return buf;
}

#else  // MAYA_USE_HIP: ROCm's own virtual memory API (the shape src/ik2/ik2_vmm.hpp and src/ling/ling_vmm.hpp
       // proved on the 9070 XT: reservation at alignment 0, one allocation per granule with the handle held,
       // the grant over the freshly mapped span).  Needs a ROCm that ships hipMemCreate / hipMemMap; an older
       // one fails here at compile, and the card's verdict is POINTER-TABLE by rule until it has one.

static bool vmm_api_present() { return true; }

static int vmm_supported(int dev, bool* sup) {
    int s = 0;
    if (hipDeviceGetAttribute(&s, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess) {
        hipGetLastError();
        return 1;
    }
    if (sup) *sup = s != 0;
    return 0;
}

static hipMemAllocationProp vmm_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}

static int vmm_gran_query(int dev, bool minimum, size_t* out) {
    const hipMemAllocationProp p = vmm_prop(dev);
    const hipMemAllocationGranularity_flags o =
        minimum ? hipMemAllocationGranularityMinimum : hipMemAllocationGranularityRecommended;
    return (int) hipMemGetAllocationGranularity(out, &p, o);
}

static int vmm_reserve(uint64_t* base, size_t va) {
    hipDeviceptr_t p = 0;
    const int rc = (int) hipMemAddressReserve(&p, va, 0, 0, 0);
    *base = (uint64_t) p;
    return rc == (int) hipSuccess ? 0 : rc;
}
static int vmm_addr_free(uint64_t base, size_t va) {
    return base ? (int) hipMemAddressFree((hipDeviceptr_t) base, va) : 0;
}
static int vmm_create(int dev, size_t bytes, uint64_t* h) {
    const hipMemAllocationProp p = vmm_prop(dev);
    hipMemGenericAllocationHandle_t hd = 0;
    const int rc = (int) hipMemCreate(&hd, bytes, &p, 0);
    *h = (uint64_t) hd;
    return rc == (int) hipSuccess ? 0 : rc;
}
static int vmm_release(uint64_t h) { return h ? (int) hipMemRelease((hipMemGenericAllocationHandle_t) h) : 0; }
static int vmm_map(uint64_t base, size_t off, size_t bytes, uint64_t h) {
    return (int) hipMemMap((hipDeviceptr_t) (base + off), bytes, 0, (hipMemGenericAllocationHandle_t) h, 0);
}
static int vmm_unmap(uint64_t base, size_t off, size_t bytes) {
    return (int) hipMemUnmap((hipDeviceptr_t) (base + off), bytes);
}
static int vmm_access(int dev, uint64_t base, size_t bytes) {
    hipMemAccessDesc a{};
    a.location.type = hipMemLocationTypeDevice;
    a.location.id = dev;
    a.flags = hipMemAccessFlagsProtReadWrite;
    return (int) hipMemSetAccess((hipDeviceptr_t) base, bytes, &a, 1);
}
static const char* vmm_err(int rc) { return hipGetErrorString((hipError_t) rc); }

#endif  // MAYA_USE_HIP

// The granule the bench binds in: the driver's RECOMMENDED one where it is a power of two at or above the
// minimum (the engines' rule - ik2's granule_rounding), floored at the 2 MiB step on HIP (the 9070 XT grows in
// whole 2 MiB granules whatever its 4 KiB minimum says - ling's hip_alloc_step); the raw answers are recorded.
static VmmQuery vmm_query(int dev) {
    VmmQuery q;
    bool sup = false;
    if (vmm_supported(dev, &sup) != 0 || !sup) {
        q.why = "no virtual memory management on this device";
        return q;
    }
    if (!vmm_api_present()) {
        q.why = "the driver has no cuMem* / hipMem* entry points";
        return q;
    }
    int rc = vmm_gran_query(dev, true, &q.gran_min);
    if (rc != 0 || q.gran_min == 0) {
        q.why = std::string("granularity query refused: ") + vmm_err(rc);
        return q;
    }
    rc = vmm_gran_query(dev, false, &q.gran_rec);
    if (rc != 0) q.gran_rec = 0;
    size_t g = q.gran_rec;
    if (!(g >= q.gran_min && pow2(g))) g = q.gran_min;
#if defined(MAYA_USE_HIP)
    if (g < GRAN_FLOOR) g = GRAN_FLOOR;   // (the card's proven step, whatever its minimum reports)
#endif
    if (!pow2(g)) {
        q.why = "the driver's granularity is not a power of two";
        return q;
    }
    q.gran = g;
    q.ok = true;
    return q;
}

// ---------------------------------------------------------------- the kernels

// writes the deterministic content into a mapped window (n32 uint32 cells)
__global__ void fill_k(uint32_t* win, size_t n32, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n32;
         i += (size_t) gridDim.x * blockDim.x)
        win[i] = cell_hash((uint32_t) i, seed);
}

// the busy kernel's spin tick.  CUDA: the core clock (clock64), the rate cudaDevAttrClockRate reports.  HIP:
// ROCm has no clock64(); wall_clock64() is the constant 100 MHz wall clock (10 ns a tick, the engines' shape:
// ik2's globaltimer, core's glm_link_wake), so the host converts the busy window's nanoseconds to ticks instead
// of to core-clock cycles - a gfx1201 core-clock figure there would stretch the ~50 ms window 20-30x.
__device__ __forceinline__ unsigned long long busy_tick() {
#if defined(MAYA_USE_HIP)
    return (unsigned long long) wall_clock64() * 10ull;   // (ns; 10 ns a tick)
#else
    return clock64();   // (core-clock ticks)
#endif
}

// the ~50 ms busy kernel: spins its blocks' counters, then marks a DONE word in its own (different) allocation
__global__ void busy_k(uint32_t* done, unsigned long long ticks) {
    unsigned long long t0 = busy_tick();
    while (busy_tick() - t0 < ticks) {
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *done = 0xC0FFEEu;
}

// the attention-like checksum, part 1: block partials (grid-stride weighted sum, shared-memory tree - integer
// sums are exact whatever the order, so the host's own sum matches bitwise)
__global__ void partial_k(const uint32_t* __restrict__ win, size_t n32, uint64_t* __restrict__ partials) {
    __shared__ uint64_t sh[256];
    uint64_t acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n32;
         i += (size_t) gridDim.x * blockDim.x)
        acc += (uint64_t) win[i] * (uint64_t) (i + 1);
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = sh[0];
}

// checksum, part 2: one block, thread 0 sums the partials in order (the same order every replay)
__global__ void reduce_k(const uint64_t* __restrict__ partials, int nb, uint64_t* __restrict__ out) {
    if (threadIdx.x != 0) return;
    uint64_t sum = 0;
    for (int b = 0; b < nb; ++b) sum += partials[b];
    *out = sum;
}

// the pointer-table variant of partial_k: every row's base comes from the device table (8 bytes per row per
// part - 5.5's pointer tables), row = element / gran32 with gran32 a power of two
__global__ void ptable_k(const uint64_t* __restrict__ table, int gran32_log2, size_t total32,
                         uint64_t* __restrict__ partials) {
    __shared__ uint64_t sh[256];
    uint64_t acc = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < total32;
         e += (size_t) gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t) (e >> gran32_log2);
        const uint32_t off = (uint32_t) (e & ((1u << gran32_log2) - 1u));
        const uint32_t* win = (const uint32_t*) table[row];
        acc += (uint64_t) win[off] * (uint64_t) (off + 1);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = sh[0];
}

// the decode-like loop's kernel (5a): a small fixed integer chain over a 128 MiB buffer - synthetic, but
// continuous, memory-touching and launch-heavy like a decode step's attention kernels
static const size_t DECODE_N = 1u << 25;
static const int DECODE_ROUNDS = 4;
static const int DECODE_GRID = 132;

__global__ void decode_k(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, size_t n) {
    uint32_t acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t) gridDim.x * blockDim.x) {
        uint32_t v = in[i];
        for (int r = 0; r < DECODE_ROUNDS; ++r) {
            v = v * 1664525u + 1013904223u;
            v ^= v >> 16;
            v = v * 2246822519u;
        }
        acc += v;
    }
    if ((threadIdx.x & 31) == 0) out[(size_t) blockIdx.x * 8 + (threadIdx.x >> 5)] = acc;
}

// ---------------------------------------------------------------- the bench

struct Options {
    int device = 0;
    std::string csv = "vmm_remap_bench.csv";
    int reps = 200;
    int warmup = 20;
    int graph_n = 280;     // item 3/4's window, granules (the admission bar's size)
    int item2_n = 280;     // item 2's bind size
    double item2_busy_ms = 50.0;
    std::vector<int> rows = {1, 4, 8, 32};
    int flips = FLIPS;
    int touch_cycles = 20;
    double solo_s = 2.0;
    int step_kernels = 0;  // item 6: attention kernels per decode step (0: skip)
    int step_rows = 4;
    bool selftest = false;
    int selftest_n = 64;
};

struct Row {   // one CSV line
    std::string item, label, stat;
    double value = 0.0;
    std::string note;
};

struct Bench {
    int dev = 0;
    VmmQuery q;
    size_t gran = 0;
    uint64_t win = 0;          // the reserved VA window
    size_t win_bytes = 0;
    size_t phys_cap = 0;       // item 1's physical guard (a fraction of the free VRAM at start)
    std::vector<Row> rows;
    Options opt;
    cudaStream_t graph_stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    uint64_t* checksum_dev = nullptr;
    uint64_t* checksum_host = nullptr;   // pinned, for the read-backs
    uint64_t* partials_dev = nullptr;
    size_t graph_n32 = 0;
    uint64_t graph_expected = 0;

    void add(const std::string& item, const std::string& label, const std::string& stat, double v,
             const std::string& note = "") {
        rows.push_back({item, label, stat, v, note});
    }

    // ---- the bind / unbind primitives (the engine's admission shape: map every granule at its own offset,
    // ---- one access grant over the freshly mapped span, unmap granule by granule - ROCm refuses a span
    // ---- across mappings, and the CUDA path keeps the same shape)

    bool bind(size_t n, std::vector<uint64_t>& handles, std::string* why) {
        for (size_t i = 0; i < n; ++i) {
            const int rc = vmm_map(win, i * gran, gran, handles[i]);
            if (rc != 0) {
                *why = std::string("map refused: ") + vmm_err(rc);
                return false;
            }
        }
        const int rc = vmm_access(dev, win, n * gran);
        if (rc != 0) {
            for (size_t i = 0; i < n; ++i) vmm_unmap(win, i * gran, gran);
            *why = std::string("access refused: ") + vmm_err(rc);
            return false;
        }
        return true;
    }

    void unbind(size_t n) {
        for (size_t i = 0; i < n; ++i) vmm_unmap(win, i * gran, gran);
    }

    std::vector<uint64_t> make_handles(size_t n, std::string* why) {
        std::vector<uint64_t> h(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const int rc = vmm_create(dev, gran, &h[i]);
            if (rc != 0) {
                *why = std::string("create refused: ") + vmm_err(rc);
                for (size_t j = 0; j < i; ++j) vmm_release(h[j]);
                h.clear();
                return h;
            }
        }
        return h;
    }

    static void release_handles(std::vector<uint64_t>& h) {
        for (uint64_t x : h) vmm_release(x);
        h.clear();
    }

    // ---- item 1: map + set access of N granules, then unmap of the same N

    void item1() {
        for (int k = 0; k < N_COUNT; ++k) {
            const size_t n = (size_t) NS[k];
            const std::string label = "N=" + std::to_string(n);
            const size_t need = n * gran;
            if (need > phys_cap) {
                add("1", label, "skipped", 0,
                    "need " + std::to_string(need >> 20) + " MiB > the " + std::to_string(phys_cap >> 20) +
                        " MiB physical guard");
                std::printf("item 1 %-8s SKIPPED: %zu MiB over the physical guard\n", label.c_str(), need >> 20);
                continue;
            }
            std::string why;
            auto handles = make_handles(n, &why);
            if (handles.empty()) {
                add("1", label, "skipped", 0, why);
                std::printf("item 1 %-8s SKIPPED: %s\n", label.c_str(), why.c_str());
                continue;
            }
            std::vector<double> bind_ms, unbind_ms;
            for (int r = 0; r < opt.warmup + opt.reps; ++r) {
                const double t0 = now_ms();
                const bool ok = bind(n, handles, &why);
                const double t1 = now_ms();
                unbind(n);
                const double t2 = now_ms();
                if (!ok) {
                    add("1", label, "error", 0, why);
                    release_handles(handles);
                    bind_ms.clear();
                    break;
                }
                if (r >= opt.warmup) {
                    bind_ms.push_back(t1 - t0);
                    unbind_ms.push_back(t2 - t1);
                }
            }
            if (!bind_ms.empty()) {
                const double bm = median(bind_ms), bp = pct99(bind_ms);
                const double um = median(unbind_ms), up = pct99(unbind_ms);
                add("1", label, "bind_median_ms", bm);
                add("1", label, "bind_p99_ms", bp);
                add("1", label, "unbind_median_ms", um);
                add("1", label, "unbind_p99_ms", up);
                std::printf("item 1 %-8s bind %7.3f ms (p99 %7.3f)   unbind %7.3f ms (p99 %7.3f)\n", label.c_str(),
                            bm, bp, um, up);
            }
            release_handles(handles);
        }
    }

    // ---- item 2: bind/unbind while a ~50 ms busy kernel runs on another stream over a different allocation

    void item2(double& busy_bind_p99, double& busy_unbind_p99, double& slowdown) {
        cudaStream_t busy = nullptr;
        CK(cudaStreamCreateWithFlags(&busy, cudaStreamNonBlocking));
        uint32_t* done = nullptr;
        CK(cudaMalloc((void**) &done, 4));
        CK(cudaMemset(done, 0, 4));   // (so a busy kernel that never ran reads as "not done", not as luck)
        // the spin target in busy_tick()'s units: CUDA core-clock ticks from the device's clock rate, HIP
        // wall-clock ticks (10 ns each - the busy window is nanoseconds on AMD, not core clocks)
        unsigned long long ticks = 0;
#if defined(MAYA_USE_HIP)
        ticks = (unsigned long long) (opt.item2_busy_ms * 1.0e5);   // (ms * 1e6 ns/s / 10 ns per tick)
#else
        int clk_khz = 0;
        cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
        if (clk_khz <= 0) clk_khz = 1590000;   // (the measured T4 pair's locked clock, as a fallback)
        ticks = (unsigned long long) (opt.item2_busy_ms * 1e-3 * (double) clk_khz * 1000.0);
#endif

        // solo: five busy kernels, nothing else running
        std::vector<double> solo;
        for (int r = 0; r < 5; ++r) {
            cudaEvent_t e0, e1;
            CK(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
            CK(cudaEventRecord(e0, busy));
            busy_k<<<8, 256, 0, busy>>>(done, ticks);
            CK(cudaEventRecord(e1, busy));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            solo.push_back((double) ms);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        const double solo_ms = median(solo);

        // busy: 30 back-to-back busy kernels; the binds run on the host while they do
        const int NB = 30;
        std::vector<cudaEvent_t> ev0(NB), ev1(NB);
        for (int i = 0; i < NB; ++i) {
            CK(cudaEventCreateWithFlags(&ev0[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev1[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < NB; ++i) {
            CK(cudaEventRecord(ev0[i], busy));
            busy_k<<<8, 256, 0, busy>>>(done, ticks);
            CK(cudaEventRecord(ev1[i], busy));
        }
        std::string why;
        auto handles = make_handles((size_t) opt.item2_n, &why);
        std::vector<double> b_ms, u_ms;
        if (handles.empty()) {
            add("2", "bind-while-busy", "skipped", 0, why);
        } else {
            for (int r = 0; r < opt.warmup + 20; ++r) {   // 20 timed binds inside the ~1.5 s busy window
                const double t0 = now_ms();
                const bool ok = bind((size_t) opt.item2_n, handles, &why);
                const double t1 = now_ms();
                unbind((size_t) opt.item2_n);
                const double t2 = now_ms();
                if (!ok) {
                    add("2", "bind-while-busy", "error", 0, why);
                    break;
                }
                if (r >= opt.warmup) {
                    b_ms.push_back(t1 - t0);
                    u_ms.push_back(t2 - t1);
                }
            }
            release_handles(handles);
        }
        CK(cudaStreamSynchronize(busy));
        uint32_t done_host = 0;   // (N3: the DONE word is now read - a kernel that never ran shows here)
        CK(cudaMemcpy(&done_host, done, 4, cudaMemcpyDeviceToHost));
        if (done_host != 0xC0FFEEu) {
            std::fprintf(stderr, "item 2: the busy kernel's DONE word is %u, not 0xC0FFEE - the busy window "
                                 "may be empty; item 2's figures are not contention figures\n",
                         done_host);
            add("2", "busy_kernel", "done", 0, "DONE word missing - the busy kernel may not have run");
        }
        std::vector<double> busy_ms;
        for (int i = 0; i < NB; ++i) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, ev0[i], ev1[i]) == cudaSuccess) busy_ms.push_back((double) ms);
            cudaEventDestroy(ev0[i]);
            cudaEventDestroy(ev1[i]);
        }
        cudaStreamDestroy(busy);
        cudaFree(done);

        slowdown = busy_ms.empty() || solo_ms <= 0 ? 0.0 : median(busy_ms) / solo_ms;
        if (b_ms.empty()) {
            busy_bind_p99 = busy_unbind_p99 = 0.0;
            return;
        }
        busy_bind_p99 = pct99(b_ms);
        busy_unbind_p99 = pct99(u_ms);
        add("2", "busy_solo_ms", "median", solo_ms);
        add("2", "busy_while_ms", "median", median(busy_ms));
        add("2", "bind_while_busy_median_ms", "median", median(b_ms));
        add("2", "bind_while_busy_p99_ms", "p99", busy_bind_p99);
        add("2", "unbind_while_busy_median_ms", "median", median(u_ms));
        add("2", "unbind_while_busy_p99_ms", "p99", busy_unbind_p99);
        add("2", "busy_slowdown_x", "ratio", slowdown);
        std::printf("item 2 busy kernel %6.2f ms solo, %6.2f ms while binding (%.3fx); bind-while-busy p99 "
                    "%6.3f ms, unbind %6.3f ms\n",
                    solo_ms, median(busy_ms), slowdown, busy_bind_p99, busy_unbind_p99);
    }

    // ---- items 3 + 4's shared machinery: two chunk sets over the window, the captured checksum graph

    struct GraphSet {
        std::vector<uint64_t> handles;
        bool mapped = false;
    };

    // the checksum buffers every graph item shares (also without VMM: item 5's read-backs need them)
    bool buffers_setup() {
        if (!ck(cudaMalloc((void**) &partials_dev, 1024 * sizeof(uint64_t)), "cudaMalloc partials")) return false;
        if (!ck(cudaMalloc((void**) &checksum_dev, 8), "cudaMalloc checksum")) return false;
        if (!ck(cudaHostAlloc((void**) &checksum_host, 8, cudaHostAllocDefault), "cudaHostAlloc checksum"))
            return false;
        return true;
    }

    bool graph_setup() {
        graph_n32 = (size_t) opt.graph_n * gran / 4;
        graph_expected = expected_checksum(graph_n32, 0x5EEDu);
        // the capture: partial_k over the window's VA + the ordered reduce.  The window's backing may change
        // under the fixed VA - that is the whole point (5.5), and the graph is never updated.
        cudaGraph_t g = nullptr;
        if (!ck(cudaStreamBeginCapture(graph_stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture"))
            return false;
        partial_k<<<256, 256, 0, graph_stream>>>((const uint32_t*) win, graph_n32, partials_dev);
        reduce_k<<<1, 1, 0, graph_stream>>>(partials_dev, 256, checksum_dev);
        if (!ck(cudaStreamEndCapture(graph_stream, &g), "cudaStreamEndCapture")) return false;
        if (!ck(cudaGraphInstantiate(&graph, g, 0), "cudaGraphInstantiate")) {
            cudaGraphDestroy(g);
            return false;
        }
        cudaGraphDestroy(g);
        return true;
    }

    bool map_set(GraphSet& s, std::string* why) {
        if (s.handles.empty()) {
            s.handles = make_handles((size_t) opt.graph_n, why);
            if (s.handles.empty()) return false;
        }
        if (!bind((size_t) opt.graph_n, s.handles, why)) return false;
        s.mapped = true;
        return true;
    }

    void unmap_set(GraphSet& s) {
        if (s.mapped) {
            unbind((size_t) opt.graph_n);
            s.mapped = false;
        }
    }

    // both sets mapped over the same VA one at a time: map A, fill, unmap A, map B, fill, unmap B - the
    // physical content stays in the held handles, so a later remap reads it back untouched
    bool fill_both_sets(GraphSet& A, GraphSet& B, std::string* why) {
        if (!map_set(A, why)) return false;
        fill_k<<<256, 256, 0, graph_stream>>>((uint32_t*) win, graph_n32, 0x5EEDu);
        if (!ck(cudaStreamSynchronize(graph_stream), "fill A")) return false;
        unmap_set(A);
        if (!map_set(B, why)) return false;
        fill_k<<<256, 256, 0, graph_stream>>>((uint32_t*) win, graph_n32, 0x5EEDu);
        if (!ck(cudaStreamSynchronize(graph_stream), "fill B")) return false;
        unmap_set(B);
        return true;
    }

    // ---- item 3: 1000 alternations, the checksum must match bitwise, no graph update

    int item3(const std::string& tag = "3") {
        std::string why;
        GraphSet A, B;
        if (!fill_both_sets(A, B, &why)) {
            add(tag, "flips", "error", 0, why);
            release_handles(A.handles);
            release_handles(B.handles);
            return -1;
        }
        // nothing is mapped now; the loop maps one set, replays, and flips
        int mismatches = 0;
        const double t0 = now_ms();
        for (int f = 0; f < opt.flips; ++f) {
            GraphSet& to = (f % 2 == 0) ? B : A;
            if (!map_set(to, &why)) {
                add(tag, "flips", "error", 0, why);
                release_handles(A.handles);
                release_handles(B.handles);
                return -1;
            }
            CK(cudaGraphLaunch(graph, graph_stream));
            CK(cudaStreamSynchronize(graph_stream));
            CK(cudaMemcpy(checksum_host, checksum_dev, 8, cudaMemcpyDeviceToHost));
            if (*checksum_host != graph_expected) ++mismatches;
            unmap_set(to);
        }
        const double secs = (now_ms() - t0) * 1e-3;
        release_handles(A.handles);
        release_handles(B.handles);
        add(tag, "flips", "count", (double) opt.flips);
        add(tag, "bitwise_mismatches", "count", (double) mismatches);
        add(tag, "seconds", "total", secs);
        std::printf("item %s %d alternations: %d bitwise mismatches (%.1f s)\n", tag.c_str(), opt.flips, mismatches,
                    secs);
        return mismatches;
    }

    // ---- item 4: replay 1 vs replay 10 after a remap of graph_n granules

    double item4() {
        std::string why;
        GraphSet A, B;
        if (!fill_both_sets(A, B, &why)) {
            add("4", "ratio", "error", 0, why);
            release_handles(A.handles);
            release_handles(B.handles);
            return 0;
        }

        const int REPLAYS = 11;   // replay 1 (the first touch) through replay 10 (the steady figure)
        std::vector<cudaEvent_t> ev(2 * (size_t) REPLAYS);
        for (int i = 0; i < REPLAYS; ++i) {
            CK(cudaEventCreateWithFlags(&ev[2 * i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev[2 * i + 1], cudaEventDisableTiming));
        }
        std::vector<double> ratios_1_10, ratios_1_steady;
        int cur = 0;   // the next cycle maps B first (nothing is mapped after fill_both_sets)
        for (int c = 0; c < opt.touch_cycles; ++c) {
            GraphSet& to = cur == 0 ? B : A;
            if (!map_set(to, &why)) {
                add("4", "ratio", "error", 0, why);
                break;
            }
            cur = cur == 0 ? 1 : 0;
            for (int r = 0; r < REPLAYS; ++r) {
                CK(cudaEventRecord(ev[2 * r], graph_stream));
                CK(cudaGraphLaunch(graph, graph_stream));
                CK(cudaEventRecord(ev[2 * r + 1], graph_stream));
            }
            CK(cudaStreamSynchronize(graph_stream));
            std::vector<double> per((size_t) REPLAYS);
            for (int r = 0; r < REPLAYS; ++r) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, ev[2 * r], ev[2 * r + 1]));
                per[r] = (double) ms;
            }
            unmap_set(to);
            std::vector<double> steady_v(per.begin() + 1, per.begin() + 10);   // replays 2..10
            const double t1 = per[0], t10 = per[9], steady = median(steady_v);
            if (t10 > 0) ratios_1_10.push_back(t1 / t10);
            if (steady > 0) ratios_1_steady.push_back(t1 / steady);
        }
        for (int i = 0; i < REPLAYS; ++i) {
            cudaEventDestroy(ev[2 * i]);
            cudaEventDestroy(ev[2 * i + 1]);
        }
        release_handles(A.handles);
        release_handles(B.handles);
        const double m10 = median(ratios_1_10), mst = median(ratios_1_steady);
        add("4", "replay1_vs_replay10", "median_ratio", m10);
        add("4", "replay1_vs_replay10", "max_ratio", max_of(ratios_1_10));
        add("4", "replay1_vs_steady", "median_ratio", mst);
        add("4", "replay1_vs_steady", "max_ratio", max_of(ratios_1_steady));
        std::printf("item 4 first replay vs replay 10: %.4fx median (max %.4f); vs the 2..10 median: %.4fx "
                    "(max %.4f)\n",
                    m10, max_of(ratios_1_10), mst, max_of(ratios_1_steady));
        return m10;
    }

    // ---- item 5: the pointer table (rows {1, 4, 8, 32}), over the direct-window graph

    struct PtrResult {
        std::vector<int> rows;
        std::vector<double> direct_ms, ptr_ms, overhead_us;
        bool ok = false;
    };

    PtrResult item5() {
        PtrResult R;
        R.rows = opt.rows;
        cudaStream_t s5 = nullptr;
        CK(cudaStreamCreateWithFlags(&s5, cudaStreamNonBlocking));
        const int max_rows = *std::max_element(opt.rows.begin(), opt.rows.end());
        uint64_t* table_dev = nullptr;
        uint64_t* table_host = nullptr;   // pinned staging the captured memcpy node reads
        CK(cudaMalloc((void**) &table_dev, (size_t) max_rows * sizeof(uint64_t)));
        CK(cudaHostAlloc((void**) &table_host, (size_t) max_rows * sizeof(uint64_t), cudaHostAllocDefault));

        const size_t row_bytes = gran;
        const size_t total = (size_t) max_rows * row_bytes;
        uint32_t* setA = nullptr;
        uint32_t* setB = nullptr;
        CK(cudaMalloc((void**) &setA, total));
        CK(cudaMalloc((void**) &setB, total));
        const int gran32_log2 = (int) std::log2((double) gran) - 2;
        const size_t row32 = gran / 4;

        // the content of both sets (identical, so a table swap must not change the checksum)
        std::vector<uint32_t> h(row32);
        for (size_t i = 0; i < row32; ++i) h[i] = cell_hash((uint32_t) i, 0x5EEDu);
        for (int r = 0; r < max_rows; ++r) {
            CK(cudaMemcpy(setA + (size_t) r * row32, h.data(), row_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(setB + (size_t) r * row32, h.data(), row_bytes, cudaMemcpyHostToDevice));
        }

        cudaEvent_t e0, e1;
        CK(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));

        for (int rows : opt.rows) {
            const size_t total32 = (size_t) rows * row32;
            // the direct graph: partial_k + reduce_k over setA's rows, bases as kernel parameters
            // the pointer-table graph: a captured memcpy node refreshes the device table from the pinned
            // staging, then the same kernel reads its bases from it (5.5's fallback shape)
            cudaGraphExec_t gx = nullptr, gx2 = nullptr;
            cudaGraph_t g = nullptr, g2 = nullptr;
            if (!ck(cudaStreamBeginCapture(s5, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture(direct)"))
                continue;
            partial_k<<<256, 256, 0, s5>>>(setA, total32, partials_dev);
            reduce_k<<<1, 1, 0, s5>>>(partials_dev, 256, checksum_dev);
            if (!ck(cudaStreamEndCapture(s5, &g), "cudaStreamEndCapture(direct)")) continue;
            if (!ck(cudaGraphInstantiate(&gx, g, 0), "cudaGraphInstantiate(direct)")) {
                cudaGraphDestroy(g);
                continue;
            }
            cudaGraphDestroy(g);

            if (!ck(cudaStreamBeginCapture(s5, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture(ptr)"))
                continue;
            CK(cudaMemcpyAsync(table_dev, table_host, (size_t) rows * sizeof(uint64_t), cudaMemcpyHostToDevice, s5));
            ptable_k<<<256, 256, 0, s5>>>(table_dev, gran32_log2, total32, partials_dev);
            reduce_k<<<1, 1, 0, s5>>>(partials_dev, 256, checksum_dev);
            if (!ck(cudaStreamEndCapture(s5, &g2), "cudaStreamEndCapture(ptr)")) continue;
            if (!ck(cudaGraphInstantiate(&gx2, g2, 0), "cudaGraphInstantiate(ptr)")) {
                cudaGraphDestroy(g2);
                continue;
            }
            cudaGraphDestroy(g2);

            // the table alternates between the two identical sets every replay
            auto fill_table = [&](uint32_t* set) {
                for (int r = 0; r < rows; ++r)
                    table_host[r] = (uint64_t) (uintptr_t) (set + (size_t) r * row32);
            };
            fill_table(setA);

            const int reps = opt.warmup + opt.reps;
            std::vector<double> dm, pm;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0, s5));
                CK(cudaGraphLaunch(gx, s5));
                CK(cudaEventRecord(e1, s5));
                CK(cudaStreamSynchronize(s5));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= opt.warmup) dm.push_back((double) ms);
            }
            int parity = 0;
            for (int r = 0; r < reps; ++r) {
                fill_table(parity == 0 ? setA : setB);
                parity ^= 1;
                CK(cudaEventRecord(e0, s5));
                CK(cudaGraphLaunch(gx2, s5));
                CK(cudaEventRecord(e1, s5));
                CK(cudaStreamSynchronize(s5));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= opt.warmup) pm.push_back((double) ms);
            }

            // correctness: 100 alternating replays, the checksum read back and compared each time
            int bad = 0;
            uint64_t first = 0;
            parity = 0;
            for (int r = 0; r < 100; ++r) {
                fill_table(parity == 0 ? setA : setB);
                parity ^= 1;
                CK(cudaGraphLaunch(gx2, s5));
                CK(cudaStreamSynchronize(s5));
                CK(cudaMemcpy(checksum_host, checksum_dev, 8, cudaMemcpyDeviceToHost));
                if (r == 0) first = *checksum_host;
                else if (*checksum_host != first) ++bad;
            }
            cudaGraphExecDestroy(gx);
            cudaGraphExecDestroy(gx2);

            const double dmed = median(dm), pmed = pm.empty() ? 0 : median(pm);
            const double over_us = (pmed - dmed) * 1000.0;
            const std::string label = "rows=" + std::to_string(rows);
            add("5", label, "direct_median_ms", dmed);
            add("5", label, "ptr_median_ms", pmed);
            add("5", label, "overhead_us", over_us);
            add("5", label, "checksum_mismatches", (double) bad);
            R.direct_ms.push_back(dmed);
            R.ptr_ms.push_back(pmed);
            R.overhead_us.push_back(over_us);
            std::printf("item 5 %-8s direct %8.4f ms   pointer-table %8.4f ms   overhead %+8.2f us   (%d bad)\n",
                        label.c_str(), dmed, pmed, over_us, bad);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(table_dev);
        cudaFreeHost(table_host);
        cudaFree(setA);
        cudaFree(setB);
        cudaStreamDestroy(s5);
        R.ok = !R.overhead_us.empty();
        return R;
    }

    // ---- item 5a: items 1 and 3 again while a decode-like loop runs on two other streams (D-025)

    struct LoopThread {
        std::thread th;
        std::vector<double> kern_ms, gap_ms;
        int launches = 0;
        bool exhausted = false;
    };

    static constexpr int MAX_LAUNCHES = 30000;

    void decode_loop(std::atomic<bool>& stop, LoopThread& out, cudaStream_t stream, uint32_t* buf, uint32_t* outb) {
        std::vector<cudaEvent_t> ev;
        ev.reserve((size_t) MAX_LAUNCHES * 2);
        for (int i = 0; i < MAX_LAUNCHES; ++i) {
            cudaEvent_t a, b;
            if (cudaEventCreateWithFlags(&a, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&b, cudaEventDisableTiming) != cudaSuccess)
                break;
            ev.push_back(a);
            ev.push_back(b);
        }
        int i = 0;
        while (!stop.load(std::memory_order_relaxed) && (size_t) (2 * i + 1) < ev.size()) {
            CK(cudaEventRecord(ev[2 * i], stream));
            decode_k<<<DECODE_GRID, 256, 0, stream>>>(buf, outb, DECODE_N);
            CK(cudaEventRecord(ev[2 * i + 1], stream));
            ++i;
        }
        out.exhausted = !stop.load(std::memory_order_relaxed);   // (the pool ran out before the stop flag)
        CK(cudaStreamSynchronize(stream));
        out.launches = i;
        for (int j = 0; j < i; ++j) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, ev[2 * j], ev[2 * j + 1]) == cudaSuccess)
                out.kern_ms.push_back((double) ms);
            if (j + 1 < i && cudaEventElapsedTime(&ms, ev[2 * j + 1], ev[2 * j + 2]) == cudaSuccess)
                out.gap_ms.push_back((double) ms);
        }
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }

    // the two decode-like loop threads over their own streams and buffers, in two phases so the contention
    // window is exactly "items 1 and 3 running": loops_start spawns them, loops_finish stops (when set_stop)
    // and joins.  The solo phase finishes on a duration; the contention phase on the control thread's flag.
    struct LoopRun {
        std::vector<LoopThread> outs;
        std::vector<cudaStream_t> streams;
        std::vector<uint32_t*> bufs, outbs;
        std::atomic<bool> stop{false};
    };

    void loops_start(LoopRun& r) {
        r.outs.resize(2);
        r.streams.resize(2);
        r.bufs.assign(2, nullptr);
        r.outbs.assign(2, nullptr);
        for (int i = 0; i < 2; ++i) {
            CK(cudaStreamCreateWithFlags(&r.streams[i], cudaStreamNonBlocking));
            CK(cudaMalloc((void**) &r.bufs[i], DECODE_N * 4));
            CK(cudaMemset(r.bufs[i], 0x5A, DECODE_N * 4));
            CK(cudaMalloc((void**) &r.outbs[i], (size_t) DECODE_GRID * 8 * 4));
        }
        for (int i = 0; i < 2; ++i)
            r.outs[i].th = std::thread(
                [this, i, &r]() { decode_loop(r.stop, r.outs[i], r.streams[i], r.bufs[i], r.outbs[i]); });
    }

    void loops_finish(LoopRun& r, bool set_stop) {
        if (set_stop) r.stop.store(true);
        for (int i = 0; i < 2; ++i) r.outs[i].th.join();
        for (int i = 0; i < 2; ++i) {
            cudaStreamDestroy(r.streams[i]);
            cudaFree(r.bufs[i]);
            cudaFree(r.outbs[i]);
        }
    }

    // item 1 at the bar's size, for 5a's contention window (no CSV rows: 5a carries its own)
    void item1_contention() {
        std::string why;
        const size_t n = (size_t) opt.item2_n;
        auto handles = make_handles(n, &why);
        if (handles.empty()) return;
        for (int r = 0; r < opt.warmup + opt.reps; ++r) {
            if (!bind(n, handles, &why)) break;
            unbind(n);
        }
        release_handles(handles);
    }

    void item5a() {
        // solo: the same loop, nothing else on the card
        LoopRun solo;
        loops_start(solo);
        std::this_thread::sleep_for(std::chrono::duration<double>(opt.solo_s));
        loops_finish(solo, true);
        std::vector<double> solo_k, solo_gaps;
        for (auto& t : solo.outs) {
            for (double x : t.kern_ms) solo_k.push_back(x);
            for (double x : t.gap_ms) solo_gaps.push_back(x);
        }
        const double solo_med = median(solo_k);
        const double solo_gap = max_of(solo_gaps);

        // contention: items 1 (N=280) and 3 run while the loops do; the control thread stops them when done
        LoopRun cont;
        loops_start(cont);
        std::thread ctrl([&]() {
            item1_contention();
            item3("3-at-5a");
            cont.stop.store(true);
        });
        loops_finish(cont, false);
        ctrl.join();

        std::vector<double> cont_k, cont_gaps;
        int launches = 0;
        bool exhausted = false;
        for (auto& t : cont.outs) {
            for (double x : t.kern_ms) cont_k.push_back(x);
            for (double x : t.gap_ms) cont_gaps.push_back(x);
            launches += t.launches;
            exhausted = exhausted || t.exhausted;
        }
        const double cont_med = median(cont_k), cont_gap = max_of(cont_gaps);
        const bool pass = solo_med > 0 && !cont_k.empty() && cont_med <= CONTENTION_RATIO * solo_med &&
                          cont_gap <= CONTENTION_GAP_MS;
        add("5a", "solo", "median_ms", solo_med);
        add("5a", "solo", "max_gap_ms", solo_gap);
        add("5a", "contention", "median_ms", cont_med);
        add("5a", "contention", "max_gap_ms", cont_gap);
        add("5a", "contention", "launches", (double) launches);
        add("5a", "ratio_x", "median", solo_med > 0 ? cont_med / solo_med : 0.0);
        add("5a", "pass", "verdict", pass ? 1.0 : 0.0,
            exhausted ? "launch pool exhausted - the window was longer than the pool" : "");
        std::printf("item 5a decode-like kernels: solo %7.3f ms, contention %7.3f ms (%.4fx); max gap %.3f ms "
                    "(solo %.3f); %s (%d launches%s)\n",
                    solo_med, cont_med, solo_med > 0 ? cont_med / solo_med : 0.0, cont_gap, solo_gap,
                    pass ? "PASS" : "FAIL", launches, exhausted ? ", pool exhausted" : "");
    }
};

// ---------------------------------------------------------------- the load-time self-test (ARCH 5.5)

// step 2's map+access over one handle set (the selftest's own helper - the bench items keep their inline
// bind/unbind): false with the reason in `why` on the first refusal
static bool st_bind(std::vector<uint64_t>& hs, int dev, uint64_t win, size_t gran, size_t bytes, std::string& why) {
    for (size_t i = 0; i < hs.size(); ++i) {
        const int rc = vmm_map(win, i * gran, gran, hs[i]);
        if (rc != 0) {
            why = std::string("map refused: ") + vmm_err(rc);
            return false;
        }
    }
    const int rc = vmm_access(dev, win, bytes);
    if (rc != 0) {
        why = std::string("access refused: ") + vmm_err(rc);
        return false;
    }
    return true;
}

static void st_unbind(uint64_t win, size_t gran, size_t n) {
    for (size_t i = 0; i < n; ++i) vmm_unmap(win, i * gran, gran);
}

// P2.5 adoption (PLAN-p25-merge; binding_selftest_core.hpp's header names this file as the adopter): the
// map/checksum/unmap core is the engine's - step 1 calls binding_selftest_map_checksum_unmap() and inherits
// its device pin + pin fail-fast; the bench's richer on-card steps (captured-graph replay, kernel-side
// checksum, the configurable --selftest-n window) are kept as extra step 2 AROUND the core, not a second
// copy of it: the loop lives once, in the shared header.
static int selftest(const Options& opt) {
    const int dev = opt.device;
    CK(cudaSetDevice(dev));   // the bench's own pin for step 2's kernels; the core pins independently (and fails fast)
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    const VmmQuery q = vmm_query(dev);
    std::printf("self-test on %s (device %d): VMM %s", prop.name, dev, q.ok ? "yes" : "no");
    if (!q.ok) std::printf(" - %s\n", q.why.c_str());
    else std::printf(", granule %zu MiB\n", q.gran >> 20);
    if (!q.ok) {
        std::printf("self-test FAIL: %s\n", q.why.c_str());
        return 1;
    }

    // step 1 - the shared core (ARCH 5.5 condition 3; ARCH 20's "same code"): the engine's load-time
    // 10-iteration map/write/read-back/checksum/unmap loop over the engine's VmmRange, with its device pin
    // and its fail-fast (a pin that cannot be taken fails the probe before any cycle runs).
    int done = 0;
    std::string why;
    const bool core_ok = saguaro::mem::binding_selftest_map_checksum_unmap(dev, SELFTEST_ITERS, &done, why);
    if (core_ok)
        std::printf("self-test step 1 (shared core): OK (%d/%d iterations)\n", done, SELFTEST_ITERS);
    else
        std::printf("self-test step 1 (shared core): FAIL after %d/%d - %s\n", done, SELFTEST_ITERS, why.c_str());

    // step 2 - the bench's richer on-card step, kept AROUND the core (ARCH 20 item 3's shape at the
    // self-test's size): the captured graph (partial + ordered reduce - the kernel-side checksum; fill_k
    // runs outside the graph, as in the bench items) is replayed across a remap of the configurable
    // --selftest-n granule window: both chunk sets are filled once while mapped (the content stays in the
    // held handles - a later remap reads it back untouched), then replay 1 maps set A and replays, and
    // replay 2 maps the fresh set B under the same VA and replays the SAME graph exec - the checksum must
    // match bitwise.  The core cannot do this off-card (graph capture records nothing there - the core
    // header says so); this is extra coverage, not a second copy of the core's loop.
    const size_t n = (size_t) opt.selftest_n;
    const size_t bytes = n * q.gran;
    const size_t n32 = bytes / 4;
    const uint64_t expected = expected_checksum(n32, 0x5EEDu);
    uint64_t win = 0;
    if (vmm_reserve(&win, bytes) != 0) {
        std::printf("self-test step 2 FAIL: reserve refused\n");
        return 1;
    }
    std::vector<uint64_t> ha(n, 0), hb(n, 0);
    bool ok = true;
    std::string why2;
    for (size_t i = 0; i < n && ok; ++i) {
        const int rc = vmm_create(dev, q.gran, &ha[i]);
        if (rc != 0) {   // (N2: the handles made so far and the reservation go back before the exit)
            std::printf("self-test step 2 FAIL: create refused: %s\n", vmm_err(rc));
            for (size_t j = 0; j < i; ++j) vmm_release(ha[j]);
            vmm_addr_free(win, bytes);
            return 1;
        }
    }
    // the graph: the same capture the bench's items make (partial + ordered reduce; fill_k runs outside the
    // graph, as in the items - the graph itself never changes, it is only ever replayed)
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint64_t* partials = nullptr;
    uint64_t* sum = nullptr;
    uint64_t* sum_host = nullptr;
    CK(cudaMalloc((void**) &partials, 1024 * sizeof(uint64_t)));
    CK(cudaMalloc((void**) &sum, 8));
    CK(cudaHostAlloc((void**) &sum_host, 8, cudaHostAllocDefault));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    partial_k<<<256, 256, 0, s>>>((const uint32_t*) win, n32, partials);
    reduce_k<<<1, 1, 0, s>>>(partials, 256, sum);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
    cudaGraphDestroy(g);

    // both sets hold the content (each mapped once, filled, unmapped - the handles keep it), then nothing
    // is mapped: the replays below map one set, replay the SAME exec, and flip
    if (ok && !st_bind(ha, dev, win, q.gran, bytes, why2)) {
        std::printf("self-test step 2 FAIL: set A %s\n", why2.c_str());
        ok = false;
    }
    if (ok) {
        fill_k<<<256, 256, 0, s>>>((uint32_t*) win, n32, 0x5EEDu);
        CK(cudaStreamSynchronize(s));
    }
    st_unbind(win, q.gran, n);
    for (size_t i = 0; i < n && ok; ++i) {
        const int rc = vmm_create(dev, q.gran, &hb[i]);
        if (rc != 0) {
            std::printf("self-test step 2 FAIL: create refused (set B): %s\n", vmm_err(rc));
            ok = false;
        }
    }
    if (ok && !st_bind(hb, dev, win, q.gran, bytes, why2)) {
        std::printf("self-test step 2 FAIL: set B %s\n", why2.c_str());
        ok = false;
    }
    if (ok) {
        fill_k<<<256, 256, 0, s>>>((uint32_t*) win, n32, 0x5EEDu);
        CK(cudaStreamSynchronize(s));
    }
    st_unbind(win, q.gran, n);
    // replay 1 over set A: the graph checksums the content the handles hold (kernel-side)
    if (ok && !st_bind(ha, dev, win, q.gran, bytes, why2)) {
        std::printf("self-test step 2 FAIL: replay 1 %s\n", why2.c_str());
        ok = false;
    }
    if (ok) {
        CK(cudaGraphLaunch(exec, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(sum_host, sum, 8, cudaMemcpyDeviceToHost));
        if (*sum_host != expected) {
            std::printf("self-test step 2 FAIL: replay 1 checksum %llu != %llu\n", (unsigned long long) *sum_host,
                        (unsigned long long) expected);
            ok = false;
        }
    }
    st_unbind(win, q.gran, n);
    // the remap: replay 2 over set B - the SAME graph exec, no graph update, no rewrite: the window's VA
    // never moved and the fresh backing's content survived its own unmap, so the checksum must match bitwise
    if (ok && !st_bind(hb, dev, win, q.gran, bytes, why2)) {
        std::printf("self-test step 2 FAIL: replay 2 (the remap) %s\n", why2.c_str());
        ok = false;
    }
    if (ok) {
        CK(cudaGraphLaunch(exec, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(sum_host, sum, 8, cudaMemcpyDeviceToHost));
        if (*sum_host != expected) {
            std::printf("self-test step 2 FAIL: replay 2 (after the remap) checksum %llu != %llu\n",
                        (unsigned long long) *sum_host, (unsigned long long) expected);
            ok = false;
        } else {
            std::printf("self-test step 2 (graph replay across the remap, %zu granules): OK (kernel-side "
                        "checksum bitwise)\n",
                        n);
        }
    }
    st_unbind(win, q.gran, n);
    for (uint64_t h : ha) vmm_release(h);
    for (uint64_t h : hb) vmm_release(h);
    vmm_addr_free(win, bytes);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(s);
    cudaFree(partials);
    cudaFree(sum);
    cudaFreeHost(sum_host);

    const bool pass = core_ok && ok;
    std::printf("self-test %s: step 1 (shared core) %s (%d/%d), step 2 (graph replay across the remap) %s\n",
                pass ? "PASS" : "FAIL", core_ok ? "OK" : "FAIL", done, SELFTEST_ITERS, ok ? "OK" : "FAIL");
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------- the bench driver

static void write_csv(const std::string& path, const std::vector<Row>& rows, const std::string& header) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "# %s\n", header.c_str());
    std::fprintf(f, "item,label,stat,value,note\n");
    for (const Row& r : rows)
        std::fprintf(f, "%s,%s,%s,%.6f,%s\n", r.item.c_str(), r.label.c_str(), r.stat.c_str(), r.value,
                     r.note.c_str());
    std::fclose(f);
    std::printf("CSV: %s\n", path.c_str());
}

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--device") opt.device = std::atoi(next("--device").c_str());
        else if (a == "--csv") opt.csv = next("--csv");
        else if (a == "--reps") opt.reps = std::atoi(next("--reps").c_str());
        else if (a == "--warmup") opt.warmup = std::atoi(next("--warmup").c_str());
        else if (a == "--graph-n") opt.graph_n = std::atoi(next("--graph-n").c_str());
        else if (a == "--item2-n") opt.item2_n = std::atoi(next("--item2-n").c_str());
        else if (a == "--item2-busy-ms") opt.item2_busy_ms = std::atof(next("--item2-busy-ms").c_str());
        else if (a == "--rows") {
            opt.rows.clear();
            const std::string s = next("--rows");
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                if (comma == std::string::npos) comma = s.size();
                opt.rows.push_back(std::atoi(s.substr(pos, comma - pos).c_str()));
                pos = comma + 1;
            }
        } else if (a == "--flips") opt.flips = std::atoi(next("--flips").c_str());
        else if (a == "--touch-cycles") opt.touch_cycles = std::atoi(next("--touch-cycles").c_str());
        else if (a == "--solo-s") opt.solo_s = std::atof(next("--solo-s").c_str());
        else if (a == "--step-kernels") opt.step_kernels = std::atoi(next("--step-kernels").c_str());
        else if (a == "--step-rows") opt.step_rows = std::atoi(next("--step-rows").c_str());
        else if (a == "--selftest") opt.selftest = true;
        else if (a == "--selftest-n") opt.selftest_n = std::atoi(next("--selftest-n").c_str());
        else if (a == "--help" || a == "-h") {
            std::printf("usage: vmm_remap_bench [--device N] [--csv PATH] [--reps N] [--warmup N]\n"
                        "           [--graph-n N] [--item2-n N] [--item2-busy-ms X] [--rows 1,4,8,32]\n"
                        "           [--flips N] [--touch-cycles N] [--solo-s X] [--step-kernels K] [--step-rows R]\n"
                        "           [--selftest] [--selftest-n N]\n"
                        "the P2.5 remap-binding micro-benchmark (ARCH 20 / CB0); tools/bench/README.md has the\n"
                        "per-host build and run commands.\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (opt.reps < 1 || opt.warmup < 0 || opt.graph_n < 1 || opt.item2_n < 1 || opt.flips < 1 ||
        opt.touch_cycles < 1 || opt.solo_s <= 0 || opt.selftest_n < 1 || opt.rows.empty() ||
        opt.item2_busy_ms <= 0) {
        std::fprintf(stderr, "out-of-range option (reps/warmup/graph-n/item2-n/flips/touch-cycles/solo-s/"
                             "selftest-n/item2-busy-ms must be positive, rows non-empty)\n");
        return 1;
    }
    for (int r : opt.rows)
        if (r < 1) {
            std::fprintf(stderr, "rows must be >= 1\n");
            return 1;
        }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= opt.device) {
        std::fprintf(stderr, "no device %d (count %d)\n", opt.device, ndev);
        return 1;
    }
    CK(cudaSetDevice(opt.device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, opt.device));

    if (opt.selftest) return selftest(opt);

    Bench bench;
    bench.opt = opt;
    bench.dev = opt.device;
    bench.q = vmm_query(opt.device);
    bench.gran = bench.q.gran;
    if (!bench.buffers_setup()) return 1;   // (the checksum buffers both branches' items need)

    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    bench.phys_cap = free_b * 3 / 4;

    int drv = 0;
    cudaDriverGetVersion(&drv);

    std::printf("vmm_remap_bench - device %d: %s (sm_%d%d), %zu MiB total, %zu MiB free, driver %d\n", opt.device,
                prop.name, prop.major, prop.minor, total_b >> 20, free_b >> 20, drv);
    if (bench.q.ok)
        std::printf("VMM: yes - granule min %zu KiB, recommended %zu KiB, binding in %zu MiB granules\n",
                    bench.q.gran_min >> 10, bench.q.gran_rec >> 10, bench.q.gran >> 20);
    else
        std::printf("VMM: no (%s) - the verdict will be POINTER-TABLE\n", bench.q.why.c_str());
    std::printf("reps %d after %d warm-ups; window granules {16,64,280,1024,4096}; rows {", opt.reps, opt.warmup);
    for (size_t i = 0; i < opt.rows.size(); ++i) std::printf("%s%d", i ? "," : "", opt.rows[i]);
    std::printf("}\n");

    // the verdict's inputs
    bool pass_a = false, pass_b1 = false, pass_b2 = false, pass_c = false, pass_d = false;
    double bind280_p99 = 0, unbind280_p99 = 0;
    double busy_bind_p99 = 0, busy_unbind_p99 = 0, slowdown = 0;
    int mismatches = -1;
    double first_ratio = 0;
    Bench::PtrResult ptr;

    if (bench.q.ok) {
        // one reservation for every item's window: the largest N any item asks for
        const size_t max_n = *std::max_element(NS, NS + N_COUNT);
        bench.win_bytes = (size_t) std::max<size_t>(max_n, (size_t) std::max(opt.graph_n, opt.item2_n)) * bench.gran;
        if (vmm_reserve(&bench.win, bench.win_bytes) != 0) {
            std::fprintf(stderr, "reserve of %zu MiB VA refused\n", bench.win_bytes >> 20);
            return 1;
        }
        CK(cudaStreamCreateWithFlags(&bench.graph_stream, cudaStreamNonBlocking));
        if (!bench.graph_setup()) return 1;

        std::printf("\n-- item 1: bind / unbind N granules --\n");
        bench.item1();
        for (const Row& r : bench.rows) {   // the bar's row (N=280) out of the CSV rows
            if (r.item != "1" || r.label != "N=280") continue;
            if (r.stat == "bind_p99_ms") bind280_p99 = r.value;
            if (r.stat == "unbind_p99_ms") unbind280_p99 = r.value;
        }
        pass_a = bind280_p99 > 0 && bind280_p99 <= BIND_BAR_MS && unbind280_p99 <= BIND_BAR_MS;

        std::printf("\n-- item 2: bind / unbind while a %.0f ms busy kernel runs --\n", opt.item2_busy_ms);
        bench.item2(busy_bind_p99, busy_unbind_p99, slowdown);
        pass_b1 = busy_bind_p99 > 0 && busy_bind_p99 <= BIND_BAR_MS && busy_unbind_p99 <= BIND_BAR_MS;

        std::printf("\n-- item 3: %d graph alternations, bitwise --\n", opt.flips);
        mismatches = bench.item3();
        pass_c = mismatches == 0;

        std::printf("\n-- item 4: first touch (replay 1 vs replay 10) --\n");
        first_ratio = bench.item4();
        pass_d = first_ratio > 0 && first_ratio <= FIRST_TOUCH_RATIO;

        std::printf("\n-- item 5: the pointer table --\n");
        ptr = bench.item5();

        std::printf("\n-- item 5a: items 1 and 3 under a continuous decode-like loop --\n");
        bench.item5a();
        for (const Row& r : bench.rows)
            if (r.item == "5a" && r.stat == "verdict") pass_b2 = r.value > 0.5;

        if (bench.graph) cudaGraphExecDestroy(bench.graph);
        vmm_addr_free(bench.win, bench.win_bytes);
        bench.win = 0;
    } else {
        bench.add("verdict", "-", "vmm", 0, bench.q.why);
        std::printf("\nVMM unsupported: items 1-4 skipped; the pointer-table item still runs.\n");
        std::printf("\n-- item 5: the pointer table --\n");
        ptr = bench.item5();
    }

    // item 6's estimate (section 20's fallback: per-kernel numbers from 5 x the attention kernels per step)
    if (opt.step_kernels > 0 && ptr.ok) {
        int at = -1;
        for (size_t i = 0; i < ptr.rows.size(); ++i)
            if (ptr.rows[i] == opt.step_rows) at = (int) i;
        if (at < 0) {   // (N1: --step-rows outside --rows is a caller error, not a silent rows[0] fallback)
            std::fprintf(stderr, "--step-rows %d is not among the measured rows; item 6 skipped "
                                 "(pass --step-rows with one of them)\n",
                         opt.step_rows);
            bench.add("6", "rows=" + std::to_string(opt.step_rows), "skipped", 0,
                      "row not among --rows");
        } else {
            const double est_us = ptr.ptr_ms[at] * 1000.0 * opt.step_kernels;
            bench.add("6", "rows=" + std::to_string(ptr.rows[at]), "step_estimate_us", est_us,
                      std::to_string(opt.step_kernels) + " kernels x the pointer-table median");
            std::printf("\nitem 6: %d attention-like kernels per step at %d rows -> ~%.1f us per decode step "
                        "(the real T4 decode-step A/B is the engine's, P3 item 6)\n",
                        opt.step_kernels, ptr.rows[at], est_us);
        }
    }

    // the fallback bar: <= 0.5 % of a T4 decode step at 1 and 4 rows (~63 us) - over it goes to Ken (D-025)
    bool fallback_ok = true;
    bool fallback_checked = false;
    double fallback_worst = 0;
    for (size_t i = 0; i < ptr.rows.size(); ++i) {
        if (ptr.rows[i] != 1 && ptr.rows[i] != 4) continue;
        fallback_checked = true;
        if (ptr.overhead_us[i] > fallback_worst) fallback_worst = ptr.overhead_us[i];
        if (ptr.overhead_us[i] > FALLBACK_BAR_US) fallback_ok = false;
    }

    const bool verdict_remap = bench.q.ok && pass_a && pass_b1 && pass_b2 && pass_c && pass_d;

    std::printf("\n== pass bar (ARCH 20) ==\n");
    std::printf("  (a) bind 280 p99 <= %.0f ms : %7.3f ms   unbind p99 <= %.0f ms: %7.3f ms   %s\n", BIND_BAR_MS,
                bind280_p99, BIND_BAR_MS, unbind280_p99, pass_a ? "PASS" : "FAIL");
    std::printf("  (b) item 2 no blocking      : bind p99 %7.3f ms, unbind %7.3f ms, busy slowdown %.3fx   %s\n",
                busy_bind_p99, busy_unbind_p99, slowdown, pass_b1 ? "PASS" : "FAIL");
    std::printf("      5a contention           : %s\n", pass_b2 ? "PASS" : "FAIL");
    std::printf("  (c) %d/%d bitwise           : %d mismatches   %s\n", opt.flips, opt.flips, mismatches,
                pass_c ? "PASS" : "FAIL");
    std::printf("  (d) first replay <= %.2fx    : %.4fx (replay 1 vs replay 10, median)   %s\n", FIRST_TOUCH_RATIO,
                first_ratio, pass_d ? "PASS" : "FAIL");
    if (fallback_checked)
        std::printf("  fallback bar: pointer table +%.2f us at the 1 and 4 rows vs %.0f us (0.5 %% of a T4 "
                    "decode step)   %s\n",
                    fallback_worst, FALLBACK_BAR_US, fallback_ok ? "OK" : "EXCEEDS - goes to Ken (D-025)");
    std::printf("\nVERDICT: %s\n", verdict_remap ? "REMAP" : "POINTER-TABLE");
    if (!verdict_remap) {
        std::printf("reasons:");
        if (!bench.q.ok) std::printf(" VMM unsupported (%s)", bench.q.why.c_str());
        if (bench.q.ok && !pass_a) std::printf(" (a) bind/unbind bar");
        if (bench.q.ok && !pass_b1) std::printf(" (b) item 2 blocking");
        if (bench.q.ok && !pass_b2) std::printf(" (b) 5a contention");
        if (bench.q.ok && !pass_c) std::printf(" (c) bitwise");
        if (bench.q.ok && !pass_d) std::printf(" (d) first touch");
        std::printf("\n");
    }

    const std::string header =
        "vmm_remap_bench device=" + std::to_string(opt.device) + " name=" + prop.name + " cc=" +
        std::to_string(prop.major) + "." + std::to_string(prop.minor) + " driver=" + std::to_string(drv) +
        " vmm=" + (bench.q.ok ? "yes" : "no") + " gran_min=" + std::to_string(bench.q.gran_min) + " gran_rec=" +
        std::to_string(bench.q.gran_rec) + " gran=" + std::to_string(bench.gran) + " reps=" +
        std::to_string(opt.reps) + " warmup=" + std::to_string(opt.warmup);
    bench.add("verdict", "-", "verdict", verdict_remap ? 1.0 : 0.0,
              verdict_remap ? "REMAP" : "POINTER-TABLE");
    write_csv(opt.csv, bench.rows, header);
    return 0;
}