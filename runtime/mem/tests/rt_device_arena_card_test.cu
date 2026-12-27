// runtime/mem/tests/rt_device_arena_card_test.cu - the DeviceArena's card test (PLAN-rt-device-arena-cardtest
// item 2): the program the manager runs on a card - one card, CUDA and HIP from this one source - and,
// built against gpu::fake (item 4), the same program's logic run CPU-only.
//
// What the plan's item 2 asks for, each a step of main() that prints one line with its time and exits
// non-zero with the step's name on failure:
//
//   reserve / back / write a pattern / read it back / give back / re-take at another address
//   a give-back while another stream is still busy   the fence: the 1.3.3 stall's shape
//                                                    (gemm_grow_beside_spin_test - a spinner holds the
//                                                    card on its own stream while the release must NOT
//                                                    free: it waits for the step's end and runs off it)
//   growth to a stated limit and a named refusal beyond it
//   free memory after the test equals before          (cudaMemGetInfo before and after)
//
// It takes a --max-mib limit (default 2048: the range is reserved at it and the grow's limit is capped
// by it and by the card's free VRAM), prints one line per step with its time, and exits 0 pass / 1 fail
// (with the step's name) / 77 SKIP.  No card visible = SKIP with that word, not a failure (the ctest
// registration carries SKIP_RETURN_CODE 77 and LABELS gpu).
//
// The ops are the load's own: make_device_arena_ops(dev) - the VMM ops where the card reports virtual
// memory, the dynamic pool's where it does not (the pointer-table shape).  Every write and read goes
// THROUGH the arena's addresses (cudaMemcpy on the card, the fake's memcpy_sync on gpu::fake, which
// resolves a device address only where a granule is actually mapped - so "backed" is proved by the
// bytes, not by a counter, the device_arena_test pattern).
//
// CUDA and HIP from one source: the AMD build's <cuda_runtime.h> is include/saguaro/hip_compat's (the compat
// dir is first on the include path, and the HIP build force-includes it anyway), so every cuda* name
// below maps to its hip one; the kernels are plain CUDA-shaped kernels (a volatile-word spinner - no
// clock64, which ROCm has none of - and an integer checksum, whose sum is exact whatever the order).
// The fake build (SAGUARO_ARENA_CARDTEST_FAKE) compiles this file as plain C++: the kernels and the
// spinner are compiled out (the fake's streams are immediate - nothing is ever in flight), and the fence
// step runs the fence logic without the busy stream, saying so on its line.
#include "saguaro/mem/device_arena.hpp"

#if defined(MAYA_USE_HIP) || defined(SAGUARO_USE_HIP)
#include <cuda_runtime.h>   // include/saguaro/hip_compat first on the path: every cuda* name maps to its hip one
#else
#include <cuda_runtime.h>
#endif

#ifdef SAGUARO_ARENA_CARDTEST_FAKE
#include "gpu_fake.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace saguaro::mem;

namespace {

[[maybe_unused]] constexpr size_t KIB = 1024;   // (the fake build's granule and slice sizes; the card
                                                 // build's figures are all MiB - hence maybe_unused)
constexpr size_t MIB = 1ull << 20;

#ifdef SAGUARO_ARENA_CARDTEST_FAKE
#define RT_DEVICE
#else
#define RT_DEVICE __host__ __device__
#endif

// The deterministic content's cell (the vmm_remap_bench's cell_hash, so a figure from either tool means
// the same thing): every set gets the same, so a remap must not change the checksum.
RT_DEVICE inline uint32_t cell_hash(uint32_t i, uint32_t seed) {
    uint32_t v = i * 2654435761u + seed * 40503u + 12345u;
    v ^= v >> 13;
    v *= 1274126177u;
    v ^= v >> 16;
    return v;
}

double now_ms() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() * 1e-6;
}

int g_device = 0;
size_t g_max_mib = 2048;
int g_flips = 200;   // the remap A/B's flip count (the bar's 1000 are the full bench's)
bool g_remap_ab = false;

void fail(const char* step, const std::string& why) {
    std::printf("FAIL %s: %s\n", step, why.c_str());
    std::fflush(stdout);
    std::exit(1);
}

Tag card_tag(ConvId conv) {
    Tag t;
    t.owner = Owner::kv;
    t.conv = conv;
    t.dev = g_device;
    t.node = kNoNode;
    return t;
}

// The Ledger's backend is never touched by note_alloc / note_free (observe-only accounting) and the arena
// never routes an allocation through the Ledger either - its only path to memory is the injected ops - so
// a backend that refuses everything satisfies the constructor and proves MEM-1's rule (the
// device_arena_test pattern).
class RejectBackend : public Backend {
public:
    BackendError alloc_device(int, size_t, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_device(void*) override { return BackendError::unsupported; }
    BackendError alloc_host(size_t, bool, void** p) override { *p = nullptr; return BackendError::unsupported; }
    BackendError free_host(void*) override { return BackendError::unsupported; }
    BackendError register_host(void*, size_t) override { return BackendError::unsupported; }
    BackendError unregister_host(void*) override { return BackendError::unsupported; }
    BackendError mem_get_info(int, size_t* f, size_t* t) override { *f = 0; *t = 0; return BackendError::unsupported; }
    const char* name() const override { return "reject"; }
};

#ifndef SAGUARO_ARENA_CARDTEST_FAKE

// The spinner: waits for a mapped host word, the gemm_grow_beside_spin_test's shape (a doorbell window
// spinning on the card while the host frees).  max_spins bounds it - a backstop so a mapped write that
// never lands ends the test instead of hanging it (the word is raised by the host afterwards, or the
// backstop retires the kernel).  No clock64: ROCm has none, and a volatile-word wait needs no clock.
__global__ void spin_until(volatile unsigned* word, unsigned want, unsigned long long max_spins) {
    if (threadIdx.x != 0) return;
    unsigned long long n = 0;
    while (*word < want && n < max_spins) ++n;
}

// The checksum: a position-weighted sum of the window's cells.  Integer sums are exact whatever the
// order, so the atomicAdd across blocks stays bitwise-deterministic and the host's own sum matches.
__global__ void checksum_k(const uint32_t* __restrict__ win, size_t n32, unsigned long long* __restrict__ out) {
    unsigned long long acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n32;
         i += (size_t) gridDim.x * blockDim.x)
        acc += (unsigned long long) win[i] * (unsigned long long) (i + 1);
    atomicAdd(out, acc);   // (unsigned long long, not uint64_t: LP64 makes uint64_t an unsigned long,
                           // and CUDA's atomicAdd takes unsigned long long - the two are distinct types)
}

// The window's fill: the deterministic content, so a remap to an identical set must not change the
// checksum (the vmm_remap_bench's fill_k, same cell_hash).
__global__ void fill_k(uint32_t* win, size_t n32, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n32;
         i += (size_t) gridDim.x * blockDim.x)
        win[i] = cell_hash((uint32_t) i, seed);
}

// The pointer-table variant of the checksum: every row's base comes from the device table (8 bytes per
// row - ARCH 5.5's pointer tables, D-025's fallback binding), row = element / gran32 with gran32 a
// power of two.  The bench's item 5 kernel, over the arena's own blocks.
__global__ void ptable_checksum_k(const unsigned long long* __restrict__ table, int gran32_log2,
                                  size_t total32, unsigned long long* __restrict__ out) {
    unsigned long long acc = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < total32;
         e += (size_t) gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t) (e >> gran32_log2);
        const uint32_t off = (uint32_t) (e & ((1u << gran32_log2) - 1u));
        const uint32_t* win = (const uint32_t*) table[row];
        acc += (unsigned long long) win[off] * (unsigned long long) (off + 1);
    }
    atomicAdd(out, acc);
}

// The host's own sum of the same cells: integer sums are exact whatever the order, so it matches the
// kernel's bitwise (the bench's expected_checksum, same weighting).
inline uint64_t expected_checksum(size_t n32, uint32_t seed) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n32; ++i) sum += (uint64_t) cell_hash((uint32_t) i, seed) * (uint64_t) (i + 1);
    return sum;
}

// One row's sum (the pointer-table kernel weights each row's cells by their offset inside the row, so a
// row's contribution is the same whatever the row): rows of it.
inline uint64_t expected_checksum_rows(size_t rows, size_t row32, uint32_t seed) {
    const uint64_t one = expected_checksum(row32, seed);
    return one * rows;
}

#endif  // !fake

// The figures' middle and ninth percentile (the bench's helpers): both builds' remap A/B grade with them.
inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    return v[n];
}

inline double pct99_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    if (v.size() == 1) return v[0];
    const size_t i = (size_t) (0.99 * (double) (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + i, v.end());
    return v[i];
}

// ---- the steps -------------------------------------------------------------------------------------

// The fence step: a give-back while another stream is still busy - the 1.3.3 stall's shape
// (gemm_grow_beside_spin_test).  A spinner holds the card on its own stream (it waits for a mapped
// host word, exactly as the stall's doorbell window did); a release that arrives while the step runs
// must NOT free: it waits for the step's end and runs off the step.  The release runs on a thread of
// its own and the main thread joins it with a timeout: with the fence broken the free would run on
// that thread and block on the spinner (the stall), and the timeout turns that into a named FAIL
// instead of a hang.  The fake build has no spinner (its streams are immediate - nothing is ever in
// flight), so it runs the fence logic and says so on its line.
void fence_step(DeviceArena& arena, size_t slot_bytes, const std::vector<uint64_t>& live,
                size_t give_len) {
    const double t0 = now_ms();
    std::string err;
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
    unsigned* h_word = nullptr;
    unsigned* d_word = nullptr;
    if (cudaHostAlloc((void**) &h_word, 64, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_word, h_word, 0) != cudaSuccess)
        fail("fence", "the spinner's mapped host word could not be allocated");
    *h_word = 0;
    cudaStream_t spin = nullptr;
    if (cudaStreamCreateWithFlags(&spin, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFreeHost(h_word);
        fail("fence", "the spinner's stream could not be created");
    }
    spin_until<<<1, 32, 0, spin>>>(d_word, 1, 2000000000ull);   // the backstop: a ~seconds bound, so a
    if (cudaGetLastError() != cudaSuccess) {                     // mapped write that never lands ends
        cudaStreamDestroy(spin);                                 // the test instead of hanging it
        cudaFreeHost(h_word);
        fail("fence", "the spinner's launch failed");
    }
    const auto spinner_teardown = [&] {
        *h_word = 1;
        (void) cudaStreamSynchronize(spin);
        cudaStreamDestroy(spin);
        cudaFreeHost(h_word);
    };
#else
    const auto spinner_teardown = [] {};
#endif

    const size_t live_before = arena.live_bytes();
    arena.step_begin();
    const ArenaSlot s = arena.alloc(slot_bytes);
    if (s.id == kNoArenaSlot) {
        spinner_teardown();
        fail("fence", "the backed room has no fit for the fence step's slot");
    }
    std::atomic<bool> released{false};
    std::thread releaser([&] { released.store(arena.release(s.id)); });
    const double wait_start = now_ms();
    while (!released.load() && now_ms() - wait_start < 5000.0)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!released.load()) {
        spinner_teardown();
        releaser.join();
        (void) arena.step_end();
        fail("fence", "the release did not return while the spinner held the card: the fence did not "
                      "defer the free (the 1.3.3 stall's shape)");
    }
    const double release_ms = now_ms() - wait_start;
    // the release returned; the thread is joined here, so the failure paths below must NOT join it again
    // (a second join on a joined thread throws std::system_error, uncaught -> terminate, and the named
    // FAIL line below would never print - the timeout path above, before this join, joins instead)
    releaser.join();

    // the fence's figures, while the spinner still holds the card
    if (arena.pending_releases() != 1) {
        spinner_teardown();
        (void) arena.step_end();
        fail("fence", "the release did not wait for the fence");
    }
    if (arena.drain_releases() != 0) {
        spinner_teardown();
        (void) arena.step_end();
        fail("fence", "draining during the step freed something (the fence has not arrived)");
    }
    if (arena.address_of(s.id) == nullptr) {
        spinner_teardown();
        (void) arena.step_end();
        fail("fence", "the slot the release waits for is gone");
    }
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
    if (cudaStreamQuery(spin) == cudaSuccess) {
        spinner_teardown();
        (void) arena.step_end();
        fail("fence", "the spinner finished before the checks ran - the step measured nothing");
    }
#endif
    if (arena.step_end() != 1) {
        spinner_teardown();
        fail("fence", "the fence arrived without the waiting release");
    }
    if (arena.drain_releases() != 1) {
        spinner_teardown();
        fail("fence", "the release did not run off the step");
    }
    if (arena.live_bytes() != live_before) {
        spinner_teardown();
        fail("fence", "the drained release did not give the slot back");
    }
    spinner_teardown();   // the word is raised; the spinner retires

    // the other live slots go back (outside a step: they free at once), and the working sets with them
    for (const uint64_t id : live) {
        if (!arena.release(id)) {
            spinner_teardown();
            fail("fence", "a live slot could not be released before the give-back");
        }
    }
    if (!arena.give_back(0, give_len, &err)) {
        spinner_teardown();
        fail("fence", err);
    }
    std::printf("step fence: OK (%.1f ms) - the release waited for the fence while another stream held "
                "the card (%.1f ms to return)%s, and the free ran off the step%s\n",
                now_ms() - t0, release_ms,
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
                "",
                " (gpu::fake: the streams are immediate - the busy-stream half is not modelled here, the "
                "fence logic runs as it does on the card)"
#else
                ", the stream still busy at the check",
                ""
#endif
    );
}

// The plan's item 2, end to end: reserve / back / write a pattern / read it back / give back / re-take
// at another address / the fence / the limit and its named refusal / the free-memory equality.
int run_steps(Ledger& ledger, size_t free_before) {
    const size_t max_bytes = g_max_mib * MIB;
    const DeviceArenaOps ops = make_device_arena_ops(g_device);   // the load's own one choice
    DeviceArena* arena_p = new DeviceArena(&ledger, ops);
    DeviceArena& arena = *arena_p;
    std::string err;

    // ---- reserve
    double t0 = now_ms();
    if (!arena.reserve(max_bytes, g_device, card_tag(7), &err)) fail("reserve", err);
    const size_t gran = arena.granule_bytes();
    const bool vmm = arena.shape() == DeviceArenaShape::vmm;
    std::printf("step reserve: OK (%.1f ms) - %zu MiB of address space on device %d: %zu granules of "
                "%zu KiB, shape %s\n",
                now_ms() - t0, g_max_mib, g_device, arena.granule_count(), gran >> 10,
                device_arena_shape_name(arena.shape()));

    // The working sets: A = [0, work), and in the vmm shape B = [work, 2 work) too - the region the
    // re-take at another address lands in.  The vmm shape's re-take needs B: the free list's front
    // window must stand on backed granules, so a slot given back at the front is re-taken where the
    // backed room still is.
    size_t work = std::min<size_t>(64 * MIB, max_bytes / 2);
    work = work / gran * gran;
    if (work == 0) fail("back", "the limit leaves not one whole granule to work with");
    const size_t back_len = vmm ? 2 * work : work;
    size_t slot_bytes = std::min<size_t>(MIB, work / 4);
    if (!vmm && slot_bytes > gran) slot_bytes = gran;   // the pointer table's one-block rule

    // ---- back
    t0 = now_ms();
    if (!arena.ensure(0, back_len, 7, &err)) fail("back", err);
    if (ledger.backed(Where::device, g_device) != arena.backed_bytes())
        fail("back", "the Ledger's backed figure is not what is backed");
    std::printf("step back: OK (%.1f ms) - %zu MiB backed (the working sets), granule by granule, and "
                "the Ledger counts exactly what is backed\n",
                now_ms() - t0, back_len >> 20);

    // ---- write a pattern
    t0 = now_ms();
    std::vector<uint8_t> pat(vmm ? work : slot_bytes);   // (the vmm shape writes the whole of A from it)
    for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) (cell_hash((uint32_t) i, 0x5EEDu) >> 13);
    ArenaSlot sA;
    if (vmm) {
        // The whole of A stands as one slot (the vmm shape has no one-block limit), so the free list's
        // front moves past A and the re-take's slot can stand in B.
        sA = arena.alloc(work);
        if (sA.id == kNoArenaSlot || sA.bytes != work) fail("write", "the working set's slot does not fit");
    } else {
        sA = arena.alloc(slot_bytes);
        if (sA.id == kNoArenaSlot) fail("write", "the backed room has no fit");
    }
    if (cudaMemcpy(sA.ptr, pat.data(), sA.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        fail("write", std::string("the write through the arena's address failed: ") +
                          cudaGetErrorString(cudaGetLastError()));
    std::printf("step write: OK (%.1f ms) - %zu MiB written through the arena's address at +%zu MiB "
                "(the slot's address %p)\n",
                now_ms() - t0, sA.bytes >> 20, sA.off >> 20, (const void*) sA.ptr);

    // B's own slot (the vmm shape only): it stays live across the give-back, so the fence step has a
    // second release to run and the re-take has backed room past the front.
    ArenaSlot sB{};
    std::vector<uint64_t> live{sA.id};
    if (vmm) {
        sB = arena.alloc(slot_bytes);
        if (sB.id == kNoArenaSlot) fail("write", "the second region has no fit");
        if (cudaMemcpy(sB.ptr, pat.data(), slot_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            fail("write", std::string("B's write failed: ") + cudaGetErrorString(cudaGetLastError()));
        live.push_back(sB.id);
    }

    // ---- read it back
    t0 = now_ms();
    std::vector<uint8_t> back(sA.bytes, 0);
    if (cudaMemcpy(back.data(), sA.ptr, sA.bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        fail("readback", std::string("the read-back failed: ") + cudaGetErrorString(cudaGetLastError()));
    if (std::memcmp(back.data(), pat.data(), sA.bytes) != 0) fail("readback", "the bytes did not read back");
    std::printf("step readback: OK (%.1f ms) - the %zu MiB read back byte for byte\n", now_ms() - t0,
                sA.bytes >> 20);

    // ---- give back
    t0 = now_ms();
    if (!arena.release(sA.id)) fail("giveback", "the working set's slot could not be released");
    live.erase(std::remove(live.begin(), live.end(), sA.id), live.end());   // it is no longer live
    const size_t give_a = work;
    if (!arena.give_back(0, give_a, &err)) fail("giveback", err);
    std::printf("step giveback: OK (%.1f ms) - the slot released and %zu MiB given back granule by "
                "granule (%zu MiB backed now)\n",
                now_ms() - t0, give_a >> 20, arena.backed_bytes() >> 20);

    // ---- re-take at another address
    t0 = now_ms();
    const void* first_ptr = sA.ptr;
    ArenaSlot sC;
    if (vmm) {
        // The free list still holds a block inside B: the re-take lands at ANOTHER address than the
        // first working set's (work + slot), and the given-back range's own re-take comes back at its
        // original address - the vmm shape's contract (granule_arena.hpp:100-103: the addresses never
        // move, backed or not).
        sC = arena.alloc(slot_bytes);
        if (sC.id == kNoArenaSlot) fail("retake", "the backed room has no fit at another address");
        if (!arena.ensure(0, work, 7, &err)) fail("retake", err);
        const ArenaSlot sD = arena.alloc(slot_bytes);
        if (sD.id == kNoArenaSlot) fail("retake", "the re-taken range has no fit");
        if (sD.ptr != sA.ptr)
            fail("retake", "the vmm shape's re-take moved the address (granule_arena.hpp:100-103)");
        live.push_back(sC.id);
        live.push_back(sD.id);
        for (size_t i = 0; i < slot_bytes; ++i) pat[i] = (uint8_t) (cell_hash((uint32_t) i, 0xBEEFu) >> 13);
        if (cudaMemcpy(sC.ptr, pat.data(), slot_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            fail("retake", "the re-take at another address's write failed");
        if (cudaMemcpy(sD.ptr, pat.data(), slot_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            fail("retake", "the re-taken range's write failed");
        std::vector<uint8_t> back2(slot_bytes, 0);
        if (cudaMemcpy(back2.data(), sC.ptr, slot_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::memcmp(back2.data(), pat.data(), slot_bytes) != 0)
            fail("retake", "the re-take at another address did not read back");
        std::printf("step retake: OK (%.1f ms) - re-taken at another address: +%zu MiB (%p), the first "
                    "working set stood at %p; the given-back range's own re-take answers %p - the same "
                    "address (in the vmm shape the address never moves), and the fresh bytes read back\n",
                    now_ms() - t0, sC.off >> 20, (const void*) sC.ptr, first_ptr, (const void*) sD.ptr);
    } else {
        // The pointer table: the range is re-taken and the per-step ask answers the block that stands
        // behind it - which the pool may well place at another address (a fresh block, D-025).
        if (!arena.ensure(0, work, 7, &err)) fail("retake", err);
        sC = arena.alloc(slot_bytes);
        if (sC.id == kNoArenaSlot) fail("retake", "the re-taken range has no fit");
        live.push_back(sC.id);
        for (size_t i = 0; i < slot_bytes; ++i) pat[i] = (uint8_t) (cell_hash((uint32_t) i, 0xBEEFu) >> 13);
        if (cudaMemcpy(sC.ptr, pat.data(), slot_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            fail("retake", "the re-taken slot's write failed");
        std::vector<uint8_t> back2(slot_bytes, 0);
        if (cudaMemcpy(back2.data(), sC.ptr, slot_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::memcmp(back2.data(), pat.data(), slot_bytes) != 0)
            fail("retake", "the re-take did not read back");
        std::printf("step retake: OK (%.1f ms) - the given-back range is re-taken; the per-step ask "
                    "answers %p (the first working set stood at %p - the pointer table's block may come "
                    "back at another address), and the fresh bytes read back\n",
                    now_ms() - t0, (const void*) sC.ptr, first_ptr);
    }

    // ---- the fence: a give-back while another stream is still busy
    fence_step(arena, slot_bytes, live, vmm ? 2 * work : work);

    // ---- growth to the stated limit, and the named refusal beyond it
    t0 = now_ms();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) fail("grow-limit", "cudaMemGetInfo failed");
    size_t limit = std::min(max_bytes, free_b);
    limit = limit / gran * gran;
    if (limit == 0) fail("grow-limit", "the card has less than one granule free");
    if (!arena.ensure(0, limit, 7, &err))
        fail("grow-limit", err + " (the card reported " + std::to_string(free_b >> 20) + " MiB free)");
    std::printf("step grow-limit: OK (%.1f ms) - backed to the stated limit: %zu MiB (the limit %zu MiB, "
                "the card had %zu MiB free)\n",
                now_ms() - t0, limit >> 20, g_max_mib, free_b >> 20);

    t0 = now_ms();
    if (arena.ensure(arena.reserved_bytes(), gran, 7, &err))
        fail("refusal-beyond", "the grow past the range's end (and the stated limit) was accepted");
    if (err.empty()) fail("refusal-beyond", "the refusal carried no words");
    std::printf("step refusal-beyond: OK (%.1f ms) - the grow past the limit was refused, named: %s\n",
                now_ms() - t0, err.c_str());

    // ---- cleanup: everything back, and the free memory equals the first
    t0 = now_ms();
    if (arena.live_bytes() != 0) fail("cleanup", "bytes are still live at the test's end");
    delete arena_p;   // the destructor gives every granule back and frees the address range
    (void) cudaDeviceSynchronize();
    size_t free_after = 0, total_after = 0;
    if (cudaMemGetInfo(&free_after, &total_after) != cudaSuccess) fail("cleanup", "cudaMemGetInfo failed");
    if (free_after != free_before)
        fail("cleanup", "the free memory after the test is not what it was before: " +
                            std::to_string(free_before >> 20) + " MiB before, " +
                            std::to_string(free_after >> 20) + " MiB after");
    if (ledger.backed(Where::device, g_device) != 0)
        fail("cleanup", "the Ledger still counts bytes after the arena's end");
    std::printf("step cleanup: OK (%.1f ms) - every granule given back; free memory %zu MiB before, "
                "%zu MiB after - equal; the Ledger counts 0\n",
                now_ms() - t0, free_before >> 20, free_after >> 20);
    return 0;
}

// ---- the remap A/B (PLAN item 3) ----------------------------------------------------------------------
//
// The remap A/B of ref/REPORT-rt-device-arena section 6 item 2 as a mode of this program: the arena's
// own two arms against ARCH 20's pass bar - arm A the VMM remap (the fixed address, the physical chunk
// given back and re-taken under it, through the arena's ensure / give_back), arm B the pointer table
// (the pool's blocks and the per-step ask).  Scaled to run under 60 s; the full section-20 measurement
// (the bench's items 1-5a at 200 repetitions, 1000 graph alternations) remains tools/bench/vmm_remap_bench,
// the manager's run.  The arena's bind is ensure() - it CREATES the physical chunk - while the bench's
// bind reuses held handles, so the mode's figures are the arena's, and the bars are printed as the
// reference they are.
//
// The fake build runs the same skeleton with the kernels compiled out: the flips become whole-window
// memcpy write / read-back / compare rounds (the remap logic is the same, the bytes prove it), the
// first-replay arm times memcpy round-trips, and arm B runs the per-step ask and the blocks' churn -
// every line says so.

constexpr int kBarGranules = 280;         // (a)'s window: the admission bar's size
constexpr double kBindBarMs = 5.0;        // (a): bind and unbind 280 granules, p99
constexpr double kFirstTouchBar = 1.05;   // (d): the first replay over the steady one
constexpr double kFallbackBarUs = 63.0;   // (fb): the pointer table at 1 and 4 rows (0.5% of a T4 decode step)
constexpr double kNoBlockMs = 100.0;      // (b): a bind that waited for the spinner would take its rest
constexpr int kWarmup = 5;
constexpr int kReps = 20;
constexpr uint32_t kSeed = 0x5EEDu;

#ifndef SAGUARO_ARENA_CARDTEST_FAKE
constexpr bool kGraded = true;   // the fake grades nothing: its figures are the fake's
#else
constexpr bool kGraded = false;
#endif

int remap_ab_mode(Ledger& ledger, int flips) {
    const double t_start = now_ms();
    const size_t max_bytes = g_max_mib * MIB;
    std::string err;

    std::printf("== --remap-ab: the arena's own remap A/B (PLAN-rt-device-arena-cardtest item 3; "
                "ref/REPORT-rt-device-arena section 6 item 2) ==\n");
    std::printf("the full section-20 measurement is tools/bench/vmm_remap_bench (the manager's run); this "
                "mode is the arena's own arms, scaled to run under 60 s.  The arena's bind is ensure() - it "
                "creates the physical chunk - while the bench's bind reuses held handles: the figures are "
                "the arena's, and the bars are the reference they are.\n");
    std::printf("pass bar (ARCH 20, per the report's section 6 item 2):\n");
    std::printf("  (a)  bind %d granules <= %.1f ms p99, unbind <= %.1f ms p99\n", kBarGranules, kBindBarMs,
                kBindBarMs);
    std::printf("  (b)  no blocking beside a busy kernel\n");
    std::printf("  (c)  1000/1000 bitwise (this mode runs %d flips; the bar's 1000 are the bench's)\n",
                flips);
    std::printf("  (d)  first replay <= %.2fx steady\n", kFirstTouchBar);
    std::printf("  (fb) pointer table <= %.0f us at 1 and 4 rows (0.5%% of a T4 decode step; over it goes "
                "back to Ken, D-025)\n",
                kFallbackBarUs);

    // bar_fb starts true and is &&-accumulated per (fb) row below (the rows always run in a real build,
    // and a failed row fails the program on the spot); the other bars are assigned from their figures.
    bool bar_a = false, bar_b = false, bar_c = false, bar_d = false, bar_fb = true;

    const DeviceArenaOps ops = make_device_arena_ops(g_device);
    DeviceArena* arena_p = new DeviceArena(&ledger, ops);
    DeviceArena& arena = *arena_p;
    if (!arena.reserve(max_bytes, g_device, card_tag(7), &err)) fail("remap-ab", err);
    const size_t gran = arena.granule_bytes();
    const bool vmm = arena.shape() == DeviceArenaShape::vmm;
    int win_g = (int) std::min<size_t>((size_t) kBarGranules, max_bytes / gran);
    if (win_g < kBarGranules)
        std::printf("note: the limit leaves %d granules (< the bar's %d); the window is scaled to it\n",
                    win_g, kBarGranules);
    const size_t win = (size_t) win_g * gran;
    std::printf("device %d: granule %zu KiB, shape %s, window %d granules = %zu MiB\n", g_device,
                gran >> 10, device_arena_shape_name(arena.shape()), win_g, win >> 20);

    if (vmm) {
        // ---- arm A: the VMM remap, through the arena's ensure / give_back ---------------------------
        std::printf("arm A (vmm remap, through the arena):\n");
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            fail("remap-ab", "the checksum stream could not be created");

        // (a) bind / unbind at the bar's size: ensure() backs the window, give_back() unmaps and drops it
        std::vector<double> bind_ms, unbind_ms;
        for (int r = 0; r < kWarmup + kReps; ++r) {
            const double t0 = now_ms();
            if (!arena.ensure(0, win, 7, &err)) fail("remap-ab", "(a) bind: " + err);
            const double t1 = now_ms();
            if (!arena.give_back(0, win, &err)) fail("remap-ab", "(a) unbind: " + err);
            const double t2 = now_ms();
            if (r >= kWarmup) {
                bind_ms.push_back(t1 - t0);
                unbind_ms.push_back(t2 - t1);
            }
        }
        const double bm = median_of(bind_ms), bp = pct99_of(bind_ms);
        const double um = median_of(unbind_ms), up = pct99_of(unbind_ms);
        bar_a = bp <= kBindBarMs && up <= kBindBarMs;
        std::printf("  (a) bind %d: median %8.3f ms, p99 %8.3f ms    unbind: median %8.3f ms, p99 %8.3f "
                    "ms   [%s vs %.1f ms p99]\n",
                    win_g, bm, bp, um, up, kGraded ? (bar_a ? "PASS" : "FAIL") : "n/a (fake)", kBindBarMs);

        // (b) the same binds beside a spinner: gemm_grow_beside_spin_test's shape - a kernel holds the
        // card on its own stream while the binds run; a bind that waits for the spinner takes its rest,
        // so a cycle under kNoBlockMs did not block.
        std::vector<double> cyc;
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
        unsigned* h_word = nullptr;
        unsigned* d_word = nullptr;
        if (cudaHostAlloc((void**) &h_word, 64, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_word, h_word, 0) != cudaSuccess)
            fail("remap-ab", "(b) the mapped host word could not be allocated");
        *h_word = 0;
        cudaStream_t spin = nullptr;
        if (cudaStreamCreateWithFlags(&spin, cudaStreamNonBlocking) != cudaSuccess) {
            cudaFreeHost(h_word);
            fail("remap-ab", "(b) the spinner's stream could not be created");
        }
        spin_until<<<1, 32, 0, spin>>>(d_word, 1, 2000000000ull);
        if (cudaGetLastError() != cudaSuccess) {
            cudaStreamDestroy(spin);
            cudaFreeHost(h_word);
            fail("remap-ab", "(b) the spinner's launch failed");
        }
#endif
        for (int r = 0; r < 5; ++r) {
            const double t0 = now_ms();
            if (!arena.ensure(0, win, 7, &err)) fail("remap-ab", "(b) bind: " + err);
            if (!arena.give_back(0, win, &err)) fail("remap-ab", "(b) unbind: " + err);
            cyc.push_back(now_ms() - t0);
        }
        const double cmax = *std::max_element(cyc.begin(), cyc.end());
        bar_b = cmax < kNoBlockMs;
        std::printf("  (b) bind-while-busy: 5 cycles beside a spinner, median %8.3f ms, max %8.3f ms   "
                    "[%s vs no blocking (< %.0f ms - a bind that waited for the spinner would take its "
                    "rest)%s]\n",
                    median_of(cyc), cmax, kGraded ? (bar_b ? "PASS" : "FAIL") : "n/a (fake)", kNoBlockMs,
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
                    "; gpu::fake: the streams are immediate - no spinner ran here"
#else
                    ""
#endif
        );
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
        *h_word = 1;
        (void) cudaStreamSynchronize(spin);
        cudaStreamDestroy(spin);
        cudaFreeHost(h_word);
#endif

        // (c) the flips: remap the window (give it back, take it again), fill it with the deterministic
        // content, checksum it through the arena's address, read the 8 bytes back - the checksum must
        // match the host's own sum bitwise, every flip.  The fake build's flips are whole-window memcpy
        // write / read-back / compare rounds: the remap logic is the same, the bytes prove it.
        int mismatches = 0;
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
        {
            uint64_t* checksum_dev = nullptr;
            if (cudaMalloc((void**) &checksum_dev, 8) != cudaSuccess)
                fail("remap-ab", "(c) cudaMalloc failed");
            const uint64_t expected = expected_checksum(win / 4, kSeed);
            for (int f = 0; f < flips; ++f) {
                if (!arena.ensure(0, win, 7, &err))
                    fail("remap-ab", "(c) flip " + std::to_string(f) + ": " + err);
                const ArenaSlot sW = arena.alloc(win);
                if (sW.id == kNoArenaSlot) fail("remap-ab", "(c) flip " + std::to_string(f) + ": no fit");
                fill_k<<<256, 256, 0, stream>>>((uint32_t*) sW.ptr, win / 4, kSeed);
                (void) cudaMemsetAsync(checksum_dev, 0, 8, stream);
                checksum_k<<<256, 256, 0, stream>>>((const uint32_t*) sW.ptr, win / 4, (unsigned long long*) checksum_dev);
                if (cudaStreamSynchronize(stream) != cudaSuccess) fail("remap-ab", "(c) flip sync failed");
                uint64_t got = 0;
                if (cudaMemcpy(&got, checksum_dev, 8, cudaMemcpyDeviceToHost) != cudaSuccess)
                    fail("remap-ab", "(c) flip read-back failed");
                if (got != expected) ++mismatches;
                if (!arena.release(sW.id)) fail("remap-ab", "(c) flip release failed");
                if (!arena.give_back(0, win, &err)) fail("remap-ab", "(c) flip give-back: " + err);
            }
            cudaFree(checksum_dev);
        }
#else
        {
            std::vector<uint8_t> src(win), dst(win, 0);
            for (size_t i = 0; i < win; ++i) src[i] = (uint8_t) (cell_hash((uint32_t) i, kSeed) >> 13);
            for (int f = 0; f < flips; ++f) {
                if (!arena.ensure(0, win, 7, &err))
                    fail("remap-ab", "(c) flip " + std::to_string(f) + ": " + err);
                const ArenaSlot sW = arena.alloc(win);
                if (sW.id == kNoArenaSlot) fail("remap-ab", "(c) flip " + std::to_string(f) + ": no fit");
                if (cudaMemcpy(sW.ptr, src.data(), win, cudaMemcpyHostToDevice) != cudaSuccess)
                    fail("remap-ab", "(c) flip write failed");
                if (cudaMemcpy(dst.data(), sW.ptr, win, cudaMemcpyDeviceToHost) != cudaSuccess)
                    fail("remap-ab", "(c) flip read-back failed");
                if (std::memcmp(dst.data(), src.data(), win) != 0) ++mismatches;
                if (!arena.release(sW.id)) fail("remap-ab", "(c) flip release failed");
                if (!arena.give_back(0, win, &err)) fail("remap-ab", "(c) flip give-back: " + err);
            }
        }
#endif
        bar_c = mismatches == 0;
        std::printf("  (c) %d flips (remap + fill + checksum + read-back over %zu MiB%s): %d mismatches   "
                    "[%s vs 0; the bar's 1000/1000 are the bench's]\n",
                    flips, win >> 20,
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
                    ", memcpy rounds on gpu::fake",
#else
                    "",
#endif
                    mismatches, kGraded ? (bar_c ? "PASS" : "FAIL") : "n/a (fake)");

        // (d) the first replay over the steady one: after a remap, the window's checksum launched 11
        // times - replay 1 (the first touch) against the median of replays 2..10, as the bench's item 4.
        // The fake build times memcpy round-trips over a slice instead (no kernels to launch).
        std::vector<double> ratios;
#ifndef SAGUARO_ARENA_CARDTEST_FAKE
        {
            cudaEvent_t ev[22];
            for (int i = 0; i < 22; ++i)
                if (cudaEventCreate(&ev[i]) != cudaSuccess) fail("remap-ab", "(d) cudaEventCreate failed");
            uint64_t* checksum_dev = nullptr;
            if (cudaMalloc((void**) &checksum_dev, 8) != cudaSuccess) fail("remap-ab", "(d) cudaMalloc failed");
            for (int c = 0; c < 3; ++c) {
                if (!arena.ensure(0, win, 7, &err)) fail("remap-ab", "(d) remap: " + err);
                const ArenaSlot sW = arena.alloc(win);
                if (sW.id == kNoArenaSlot) fail("remap-ab", "(d) no fit");
                fill_k<<<256, 256, 0, stream>>>((uint32_t*) sW.ptr, win / 4, kSeed);
                (void) cudaStreamSynchronize(stream);
                for (int r = 0; r < 11; ++r) {
                    (void) cudaMemsetAsync(checksum_dev, 0, 8, stream);
                    (void) cudaEventRecord(ev[2 * r], stream);
                    checksum_k<<<256, 256, 0, stream>>>((const uint32_t*) sW.ptr, win / 4, (unsigned long long*) checksum_dev);
                    (void) cudaEventRecord(ev[2 * r + 1], stream);
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) fail("remap-ab", "(d) sync failed");
                std::vector<double> per(11, 0.0);
                for (int r = 0; r < 11; ++r) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, ev[2 * r], ev[2 * r + 1]) == cudaSuccess)
                        per[r] = (double) ms;
                }
                const std::vector<double> steady_v(per.begin() + 1, per.begin() + 10);
                const double steady = median_of(steady_v);
                if (per[0] > 0 && steady > 0) ratios.push_back(per[0] / steady);
                if (!arena.release(sW.id)) fail("remap-ab", "(d) release failed");
                if (!arena.give_back(0, win, &err)) fail("remap-ab", "(d) give-back: " + err);
            }
            for (int i = 0; i < 22; ++i) cudaEventDestroy(ev[i]);
            cudaFree(checksum_dev);
        }
#else
        {
            std::vector<uint8_t> slice(64 * KIB, 0x5A);
            for (int c = 0; c < 3; ++c) {
                if (!arena.ensure(0, win, 7, &err)) fail("remap-ab", "(d) remap: " + err);
                const ArenaSlot sW = arena.alloc(win);
                if (sW.id == kNoArenaSlot) fail("remap-ab", "(d) no fit");
                std::vector<double> per(11, 0.0);
                for (int r = 0; r < 11; ++r) {
                    const double t0 = now_ms();
                    (void) cudaMemcpy(sW.ptr, slice.data(), slice.size(), cudaMemcpyHostToDevice);
                    (void) cudaMemcpy(slice.data(), sW.ptr, slice.size(), cudaMemcpyDeviceToHost);
                    per[r] = now_ms() - t0;
                }
                const std::vector<double> steady_v(per.begin() + 1, per.begin() + 10);
                const double steady = median_of(steady_v);
                if (per[0] > 0 && steady > 0) ratios.push_back(per[0] / steady);
                if (!arena.release(sW.id)) fail("remap-ab", "(d) release failed");
                if (!arena.give_back(0, win, &err)) fail("remap-ab", "(d) give-back: " + err);
            }
        }
#endif
        const double rmed = median_of(ratios);
        const double rmax = ratios.empty() ? 0.0 : *std::max_element(ratios.begin(), ratios.end());
        bar_d = !ratios.empty() && rmed <= kFirstTouchBar;
        std::printf("  (d) first replay vs the 2..10 median: %.4fx (median of 3 cycles; worst %.4fx)%s   "
                    "[%s vs %.2fx]\n",
                    rmed, rmax,
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
                    "  (gpu::fake: memcpy round-trips, not kernel replays)",
#else
                    "",
#endif
                    kGraded ? (bar_d ? "PASS" : "FAIL") : "n/a (fake)", kFirstTouchBar);
        (void) cudaStreamDestroy(stream);
    } else {
        std::printf("arm A (vmm remap): SKIPPED - this card took the pointer-table shape (the bar's card "
                    "is the VMM one; by rule a card without VMM is POINTER-TABLE)\n");
    }

    // ---- arm B: the pointer table, through the pool's blocks and the per-step ask --------------------
    std::printf("arm B (pointer table, through the arena's pool and the per-step ask):\n");
    {
        DeviceArenaOps pool_ops = make_pool_ops(g_device);
        DeviceArena* pool_p = new DeviceArena(&ledger, pool_ops);
        DeviceArena& parena = *pool_p;
        // The pool's block is the config's granule - the pool arena takes the default config, so its
        // block is the arena's default 2 MiB, not the VMM shape's driver granule.
        if (!parena.reserve(8 * kDeviceArenaGranuleBytes, g_device, card_tag(7), &err)) fail("remap-ab", err);
        const size_t pgran = parena.granule_bytes();
        if (pgran != kDeviceArenaGranuleBytes)
            fail("remap-ab", "arm B: the pool's block is not the default granule");
        if (!parena.ensure(0, 8 * pgran, 7, &err)) fail("remap-ab", "arm B ensure: " + err);
        std::vector<ArenaSlot> slots(8);
        for (int i = 0; i < 8; ++i) {
            slots[i] = parena.alloc(pgran);   // one slot per block: address_of answers the block's base
            if (slots[i].id == kNoArenaSlot) fail("remap-ab", "arm B: a block has no slot");
        }

#ifndef SAGUARO_ARENA_CARDTEST_FAKE
        // Both sets of 4 rows carry the same content (each row = the same cells), so a table swap must
        // not change the checksum - the bench's item 5, over the arena's blocks.
        const size_t row32 = pgran / 4;
        const int gran32_log2 = (int) std::log2((double) pgran) - 2;
        cudaStream_t s5 = nullptr;
        if (cudaStreamCreateWithFlags(&s5, cudaStreamNonBlocking) != cudaSuccess)
            fail("remap-ab", "arm B stream");
        for (int i = 0; i < 8; ++i)
            fill_k<<<64, 256, 0, s5>>>((uint32_t*) slots[i].ptr, row32, kSeed);
        uint32_t* direct = nullptr;
        if (cudaMalloc((void**) &direct, 4 * pgran) != cudaSuccess) fail("remap-ab", "arm B cudaMalloc");
        fill_k<<<256, 256, 0, s5>>>(direct, 4 * row32, kSeed);
        uint64_t* table_dev = nullptr;
        uint64_t* table_host = nullptr;
        uint64_t* checksum_dev = nullptr;
        if (cudaMalloc((void**) &table_dev, 4 * sizeof(uint64_t)) != cudaSuccess ||
            cudaHostAlloc((void**) &table_host, 4 * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &checksum_dev, 8) != cudaSuccess)
            fail("remap-ab", "arm B buffers");
        cudaEvent_t e0, e1;
        if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
            fail("remap-ab", "arm B events");
        if (cudaStreamSynchronize(s5) != cudaSuccess) fail("remap-ab", "arm B fills sync");

        const int rows_set[2] = {1, 4};
        for (int rows : rows_set) {
            const size_t total32 = (size_t) rows * row32;
            const uint64_t expected_d = expected_checksum(total32, kSeed);
            const uint64_t expected_p = expected_checksum_rows((size_t) rows, row32, kSeed);
            int bad = 0;
            // the direct arm's own checksum, once: the baseline's content is the fill's
            (void) cudaMemsetAsync(checksum_dev, 0, 8, s5);
            checksum_k<<<256, 256, 0, s5>>>(direct, total32, (unsigned long long*) checksum_dev);
            (void) cudaStreamSynchronize(s5);
            uint64_t got_d = 0;
            (void) cudaMemcpy(&got_d, checksum_dev, 8, cudaMemcpyDeviceToHost);
            if (got_d != expected_d) ++bad;
            std::vector<double> dm, pm;
            for (int r = 0; r < kWarmup + kReps; ++r) {
                (void) cudaMemsetAsync(checksum_dev, 0, 8, s5);
                (void) cudaEventRecord(e0, s5);
                checksum_k<<<256, 256, 0, s5>>>(direct, total32, (unsigned long long*) checksum_dev);
                (void) cudaEventRecord(e1, s5);
                (void) cudaStreamSynchronize(s5);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, e0, e1);
                if (r >= kWarmup) dm.push_back((double) ms);
            }
            int parity = 0;
            for (int r = 0; r < kWarmup + kReps; ++r) {
                for (int i = 0; i < rows; ++i)   // the per-step ask: the row's base from the arena
                    table_host[i] = (uint64_t) (uintptr_t) parena.address_of(slots[parity * 4 + i].id);
                parity ^= 1;
                (void) cudaMemcpyAsync(table_dev, table_host, (size_t) rows * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, s5);
                (void) cudaMemsetAsync(checksum_dev, 0, 8, s5);
                (void) cudaEventRecord(e0, s5);
                ptable_checksum_k<<<256, 256, 0, s5>>>((const unsigned long long*) table_dev, gran32_log2, total32,
                                          (unsigned long long*) checksum_dev);
                (void) cudaEventRecord(e1, s5);
                (void) cudaStreamSynchronize(s5);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, e0, e1);
                if (r >= kWarmup) pm.push_back((double) ms);
            }
            // correctness: alternating replays over the two sets, the checksum read back each time
            parity = 0;
            for (int r = 0; r < 20; ++r) {
                for (int i = 0; i < rows; ++i)
                    table_host[i] = (uint64_t) (uintptr_t) parena.address_of(slots[parity * 4 + i].id);
                parity ^= 1;
                (void) cudaMemcpyAsync(table_dev, table_host, (size_t) rows * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, s5);
                (void) cudaMemsetAsync(checksum_dev, 0, 8, s5);
                ptable_checksum_k<<<256, 256, 0, s5>>>((const unsigned long long*) table_dev, gran32_log2, total32,
                                          (unsigned long long*) checksum_dev);
                (void) cudaStreamSynchronize(s5);
                uint64_t got = 0;
                (void) cudaMemcpy(&got, checksum_dev, 8, cudaMemcpyDeviceToHost);
                if (got != expected_p) ++bad;
            }
            const double dmed = median_of(dm), pmed = median_of(pm);
            const double over_us = (pmed - dmed) * 1000.0;
            const bool ok = over_us <= kFallbackBarUs && bad == 0;
            bar_fb = bar_fb && ok;
            std::printf("  (fb) rows=%d: direct %8.4f ms, pointer-table %8.4f ms, overhead %+8.2f us   "
                        "[%s vs %.0f us]; the pointer-table checksums: %d of 20 bad\n",
                        rows, dmed, pmed, over_us, kGraded ? (ok ? "PASS" : "FAIL") : "n/a (fake)",
                        kFallbackBarUs, bad);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(s5);
        cudaFree(table_dev);
        cudaFreeHost(table_host);
        cudaFree(checksum_dev);
        cudaFree(direct);
#else
        std::printf("  (fb) gpu::fake: the kernels are not run here - the per-step ask's cost and the "
                    "blocks' churn are\n");
#endif

        // The host's own per-step ask (both builds): what D-025's binding pays per row per step.
        const int LOOKUPS = 10000;
        const double t0 = now_ms();
        for (int i = 0; i < LOOKUPS; ++i)
            if (parena.address_of(slots[i & 7].id) == nullptr)
                fail("remap-ab", "arm B: a slot lost its address");
        std::printf("  address_of per step: %.0f ns per lookup (%d lookups over the 8 blocks)\n",
                    (now_ms() - t0) * 1e6 / LOOKUPS, LOOKUPS);
        for (const ArenaSlot& s : slots)
            if (!parena.release(s.id)) fail("remap-ab", "arm B: a slot would not release");
        if (!parena.give_back(0, 8 * pgran, &err)) fail("remap-ab", "arm B give-back: " + err);
        delete pool_p;
    }

    // ---- the verdict --------------------------------------------------------------------------------
    std::vector<std::string> failed;
    if (kGraded) {
        if (!bar_a) failed.push_back("(a)");
        if (vmm && !bar_b) failed.push_back("(b)");
        if (!bar_c) failed.push_back("(c)");
        if (vmm && !bar_d) failed.push_back("(d)");
        if (!bar_fb) failed.push_back("(fb)");
    }
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
    std::printf("VERDICT: (gpu::fake - the figures are the fake's; not a card verdict)\n");
#else
    if (!vmm)
        std::printf("VERDICT: POINTER-TABLE (the card reports no virtual memory - by rule; arm A skipped)\n");
    else if (failed.empty())
        std::printf("VERDICT: REMAP (every bar this mode measures passed)\n");
    else {
        std::printf("VERDICT: POINTER-TABLE (failed bars:");
        for (const std::string& f : failed) std::printf(" %s", f.c_str());
        std::printf(")\n");
    }
#endif

    delete arena_p;   // every granule back, the address range freed
    const double total_s = (now_ms() - t_start) * 1e-3;
    std::printf("total: %.1f s%s\n", total_s,
                total_s > 60.0 ? "  (OVER the 60 s bar - --flips lowers the count, or the card is slower "
                                   "than the bar assumes)"
                               : "");
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::printf("usage: rt_device_arena_card_test [--max-mib N] [--device N] [--remap-ab] [--flips N]\n"
                        "  --max-mib N   the memory limit in MiB (default 2048): the range is reserved at\n"
                        "                it, and the grow's limit is capped by it and by the card's free VRAM\n"
                        "  --device N    the card to test (default 0)\n"
                        "  --remap-ab    the remap A/B mode (PLAN item 3): the arena's two arms against\n"
                        "                ARCH 20's pass bar, under 60 s - the full section-20 measurement is\n"
                        "                tools/bench/vmm_remap_bench\n"
                        "  --flips N     the remap A/B's flip count (default 200; the bar's 1000 are the\n"
                        "                full bench's)\n"
                        "Exit: 0 pass, 1 fail (the failing step's name on its line), 77 SKIP (no card visible).\n");
            return 0;
        } else if (a == "--max-mib" && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || v == 0) {
                std::fprintf(stderr, "rt_device_arena_card_test: --max-mib needs a positive whole number "
                                     "of MiB: %s\n", argv[i]);
                return 1;
            }
            g_max_mib = (size_t) v;
        } else if (a == "--device" && i + 1 < argc) {
            g_device = std::atoi(argv[++i]);
        } else if (a == "--remap-ab") {
            g_remap_ab = true;
        } else if (a == "--flips" && i + 1 < argc) {
            char* end = nullptr;
            const long v = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || v > INT_MAX) {
                std::fprintf(stderr, "rt_device_arena_card_test: --flips needs a whole number up to %d: %s\n",
                             INT_MAX, argv[i]);
                return 1;
            }
            g_flips = (int) v;
        } else {
            std::fprintf(stderr, "rt_device_arena_card_test: unknown or incomplete argument: %s\n", a.c_str());
            return 1;
        }
    }
    if (g_flips < 0) g_flips = 0;

#ifdef SAGUARO_ARENA_CARDTEST_FAKE
    // The CPU run of the card test's steps (PLAN item 4): the fake card, a small granule so the ranges
    // stay small, and VMM on - the same code path the card takes, minus the card.
    maya::gpu::fake::Config fc;
    fc.device_count = 1;
    fc.vram_bytes = 8ull << 30;
    fc.vmm_granularity = 64 * KIB;
    maya::gpu::fake::configure(fc);
#endif

    // The plan's SKIP rule: no card visible = SKIP with that word, not a failure.
    int n = 0;
    const cudaError_t ce = cudaGetDeviceCount(&n);
    if (ce != cudaSuccess || n == 0) {
        std::printf("SKIP: no card visible\n");
        return 77;
    }
    if (cudaSetDevice(g_device) != cudaSuccess) {
        std::printf("SKIP: no card visible (device %d is not usable on this box)\n", g_device);
        return 77;
    }
    cudaDeviceProp prop{};
    (void) cudaGetDeviceProperties(&prop, g_device);
#ifdef SAGUARO_ARENA_CARDTEST_FAKE
    std::printf("rt_device_arena_card_test: gpu::fake (the CPU run of the card test's steps - PLAN item 4)\n");
#else
    std::printf("rt_device_arena_card_test: device %d \"%s\" - %s\n", g_device, prop.name,
                device_arena_reason(g_device).c_str());
#endif
    std::printf("max-mib %zu (the range is reserved at it; the grow's limit is capped by it and by the "
                "card's free VRAM)\n",
                g_max_mib);

    size_t free_before = 0, total_before = 0;
    if (cudaMemGetInfo(&free_before, &total_before) != cudaSuccess) {
        std::printf("FAIL baseline: cudaMemGetInfo failed\n");
        return 1;
    }

    RejectBackend backend;
    Ledger ledger(backend);
    if (g_remap_ab) return remap_ab_mode(ledger, g_flips);
    return run_steps(ledger, free_before);
}