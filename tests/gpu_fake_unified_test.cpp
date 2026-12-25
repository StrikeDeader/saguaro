// tests/gpu_fake_unified_test.cpp - MU-4 (1.4 P3 item 16; DESIGN-metal-unify's MU-4 row, Ken 12-18's Metal
// decisions): gpu::fake's unified-memory mode - the "as a Mac" device the L1 scenario tests run on Linux.
//
//   cmake: gpu_fake_unified_test   (registered under MAYA_BUILD_TESTS; no GPU, no CUDA toolkit)
//
// The three properties the plan names, and the two the mode exists for:
//   1. allocation from both sides draws the one pool: the device's (malloc_device / VMM chunks) and the
//      host's (host_alloc / host_register) bytes come off ONE capacity - the fake's unified mode has no
//      separate host tier (D-045, SPEC LIFE-10's unified wording: on a give-way's "move to RAM" nothing
//      frees, so the L1 scenario's parking goes to disk);
//   2. the footprint cap is enforced as a ceiling: the capacity the MetalFacts-style input computes (the
//      planner's own unified_capacity rule) bounds the one pool, and a byte past it refuses on either side;
//   3. over-allocation is reported, never refused (D-041): the same facts through the planner report the
//      over-allocated plan (the shortfall, the "unified pool" entry - the report, never a refusal), and
//      the load's verdict is kOverAllocated - it warns and goes on.
//
// The Ledger seat runs the REAL Ledger over the fake's unified pool: the mem:: backend
// (runtime/mem/src/backend_cuda.cpp - the one source of the CUDA/HIP/Metal builds, ARCH 14) compiled
// against the fake's compat shim, so Where::unified and Where::host_pinned allocations both draw the one
// pool through the Ledger's own backend path.  The planner seat converts the fake's unified_facts into
// saguaro::mem::MachineFacts field for field - the UnifiedFacts mirror is the contract it pins.
//
// No Metal code, no SAGUARO_* env knobs: the mode is configured through the library, like every other
// shape of the fake.

#include "gpu_fake.hpp"

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro_qfn/core/load_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace gf = maya::gpu::fake;

using namespace saguaro::mem;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
static constexpr size_t M = 1ull << 20;

// The fake's "as a Mac" config: a 64 MiB pool, 4 MiB of OS allowance, a 48 MiB working-set ceiling and a
// 20 MiB raised wired limit - the planner's Metal fixture's shape at the test's scale, so the capacity is
// min(64 - 4, 48, 20) = 20 MiB (the wired limit binds, as on the raised-limit Mac).
static gf::Config mac_shape() {
    gf::Config c;
    c.unified = true;
    c.unified_facts.pool_bytes = 64 * M;
    c.unified_facts.os_allowance_bytes = 4 * M;
    c.unified_facts.recommended_max_working_set_bytes = 48 * M;
    c.unified_facts.wired_limit_bytes = 20 * M;
    return c;
}

static size_t free_now() {
    size_t f = 0, t = 0;
    if (gf::mem_get_info(&f, &t) != gf::kSuccess) {
        std::fprintf(stderr, "FAIL: mem_get_info\n");
        std::exit(1);
    }
    return f;
}

int main() {
    // ---- the shape: one pool, the capacity from the MetalFacts-style input (the planner's rule)
    {
        gf::configure(mac_shape());
        check(gf::is_unified(), "the fake is unified");
        // min(64 - 4, 48, 20): the wired limit binds (planner.hpp's Metal branch, the same order)
        check(gf::unified_capacity() == 20 * M, "the capacity is the min of the binding terms");
        check(gf::unified_used_bytes() == 0, "a fresh pool is whole");
        check(free_now() == 20 * M, "mem_get_info's free is the pool's room");
        size_t f2 = 0, t = 0;
        gf::mem_get_info(&f2, &t);
        check(t == 20 * M, "mem_get_info's total is the footprint cap");
        int iv = 0;
        check(gf::device_integrated(&iv, 0) == gf::kSuccess && iv == 1, "unified answers integrated");
        check(gf::device_get_attribute(gf::kAttrIntegrated, &iv, 0) == gf::kSuccess && iv == 1,
              "the attribute answers it too");
        // the formula's terms, one at a time (the mem_planner_test Metal block's shape, on the fake)
        gf::Config no_wired = mac_shape();
        no_wired.unified_facts.wired_limit_bytes = 0;
        gf::configure(no_wired);
        check(gf::unified_capacity() == 48 * M, "not raised: the working-set ceiling binds");
        gf::Config no_ws = mac_shape();
        no_ws.unified_facts.recommended_max_working_set_bytes = 0;
        no_ws.unified_facts.wired_limit_bytes = 0;
        gf::configure(no_ws);
        check(gf::unified_capacity() == 60 * M, "no working set, no wired limit: the pool less the OS allowance");
        gf::Config bare = mac_shape();
        bare.unified_facts.os_allowance_bytes = 0;
        bare.unified_facts.recommended_max_working_set_bytes = 0;
        bare.unified_facts.wired_limit_bytes = 0;
        gf::configure(bare);
        check(gf::unified_capacity() == 64 * M, "no terms: the whole pool");
        // the discrete shape is untouched: the unified figures answer 0
        gf::Config discrete;
        discrete.vram_bytes = 64 * M;
        gf::configure(discrete);
        check(!gf::is_unified(), "the default shape is not unified");
        check(gf::unified_capacity() == 0 && gf::unified_used_bytes() == 0, "the unified figures answer 0");
        check(free_now() == 64 * M, "and the discrete card is whole");
    }

    // ---- allocation from both sides draws the one pool (the plan's first test)
    {
        gf::configure(mac_shape());
        void* d = nullptr;
        check(gf::malloc_device(&d, 12 * M) == gf::kSuccess, "the device side takes 12");
        check(free_now() == 8 * M, "the device's bytes leave the one pool");
        void* h = nullptr;
        check(gf::host_alloc(&h, 5 * M) == gf::kSuccess, "the host side takes 5");
        check(free_now() == 3 * M, "the host's bytes leave the SAME pool");
        check(gf::unified_used_bytes() == 17 * M, "the used figure counts both sides");
        std::vector<char> plain(2 * M, 0);
        check(gf::host_register(plain.data(), 2 * M) == gf::kSuccess, "a registered buffer draws the pool too");
        check(free_now() == 1 * M, "and leaves the same pool");
        check(gf::pinned_bytes() == 7 * M, "the pinned figure still counts the host's bytes");
        void* x = nullptr;
        check(gf::malloc_device(&x, 2 * M) == gf::kErrorMemoryAllocation,
              "the device side refuses under the host's bytes (one pool)");
        check(gf::host_alloc(&x, 2 * M) == gf::kErrorMemoryAllocation, "so does the host's, under the same room");
        check(gf::node_free_bytes(0) == 1 * M, "the node's free figure is the pool's free (no separate host RAM)");
        check(gf::free_host(h) == gf::kSuccess, "free the host's 5");
        check(free_now() == 6 * M, "the pool gives them back");
        check(gf::host_unregister(plain.data()) == gf::kSuccess, "unregister");
        check(gf::free_device(d) == gf::kSuccess, "free the device's 12");
        check(free_now() == 20 * M, "the pool is whole again");
        // a VMM chunk (the arena's shape) draws the one pool as well
        uint64_t chunk = 0;
        check(gf::vmm_create(&chunk, 4 * M) == gf::kSuccess, "a VMM chunk");
        check(free_now() == 16 * M, "the chunk leaves the one pool");
        check(gf::malloc_device(&d, 16 * M) == gf::kSuccess, "the device side takes what is left");
        check(gf::vmm_create(&chunk, 1) == gf::kErrorMemoryAllocation, "a chunk under it refuses");
        check(gf::free_device(d) == gf::kSuccess && gf::vmm_release(chunk) == gf::kSuccess, "free both");
        check(free_now() == 20 * M, "the pool is whole again");
        // the fake foreign process grabs the one pool (the pressure case, on the Mac's shape)
        gf::grab_vram(4 * M);
        check(free_now() == 16 * M, "the grab leaves the one pool");
        check(gf::unified_used_bytes() == 4 * M, "the used figure counts it");
        gf::release_vram(4 * M);
        check(free_now() == 20 * M, "the give-back shows as free");
    }

    // ---- the footprint cap is enforced as a ceiling (the plan's second test)
    {
        gf::configure(mac_shape());
        void* h = nullptr;
        check(gf::host_alloc(&h, 20 * M) == gf::kSuccess, "the host's side fills the whole cap");
        check(free_now() == 0, "the pool is whole");
        void* d = nullptr;
        check(gf::malloc_device(&d, 1) == gf::kErrorMemoryAllocation, "the device's side refuses one byte");
        check(gf::host_alloc(&d, 1) == gf::kErrorMemoryAllocation, "so does the host's");
        uint64_t chunk = 0;
        check(gf::vmm_create(&chunk, 1) == gf::kErrorMemoryAllocation, "a chunk refuses too");
        check(gf::free_host(h) == gf::kSuccess, "free");
        check(gf::malloc_device(&d, 20 * M) == gf::kSuccess, "the device's side takes the whole cap");
        check(gf::malloc_device(&d, 1) == gf::kErrorMemoryAllocation, "and one byte past it refuses");
        check(gf::free_device(d) == gf::kSuccess, "free");
        // the ceiling is on the pool's total, not per side: 12 + 8 fills it either way round
        gf::configure(mac_shape());
        check(gf::malloc_device(&d, 12 * M) == gf::kSuccess, "the device's 12");
        check(gf::host_alloc(&h, 8 * M) == gf::kSuccess, "the host's 8");
        check(free_now() == 0, "the pool is whole from both sides");
        check(gf::free_host(h) == gf::kSuccess, "the host's side gives 8 back");
        check(gf::malloc_device(&d, 8 * M) == gf::kSuccess, "the device's side takes them");
        check(gf::free_device(d) == gf::kSuccess, "free");
    }

    // ---- the Ledger sees it as unified: the real backend over the fake's one pool (no separate host tier)
    {
        gf::configure(mac_shape());
        std::unique_ptr<Backend> backend(make_cuda_backend());
        Ledger led(*backend);
        Tag tu;
        tu.owner = Owner::kv;
        tu.conv = 7;
        tu.dev = 0;
        Block b1;
        check(led.alloc(Where::unified, 0, 8 * M, tu, &b1), "a unified reservation commits");
        check(b1.live && b1.ptr != nullptr, "the block is live");
        check(free_now() == 12 * M, "the unified bytes leave the fake's one pool");
        Tag th;
        th.owner = Owner::kv;
        th.conv = 7;
        th.node = 0;
        Block b2;
        // the host tier on the Mac is the pool's other end (D-045: there is no separate host RAM to move
        // to, so the L1 give-way's "move to RAM" frees nothing and the parking goes to disk) - here the
        // pinned host allocation draws the SAME pool the device's did
        check(led.alloc(Where::host_pinned, 0, 5 * M, th, &b2), "a pinned host reservation commits");
        check(free_now() == 7 * M, "the host's bytes left the same pool");
        check(gf::unified_used_bytes() == 13 * M, "the one pool counts both kinds once (CTX-3)");
        check(led.bytes(Owner::kv, Where::unified, 0) == 8 * M, "the Ledger's unified view counts its share");
        check(led.bytes(Owner::kv, Where::host_pinned, 0) == 5 * M, "and its host view");
        check(led.backed(Where::unified, 0) == 8 * M && led.backed(Where::host_pinned, 0) == 5 * M,
              "the backed figures follow");
        Block b3;
        check(led.alloc(Where::unified, 0, 7 * M, tu, &b3), "the pool's last 7 commit");
        check(free_now() == 0, "the pool is whole");
        Block b4;
        check(!led.alloc(Where::host_pinned, 0, 1 * M, th, &b4),
              "the host kind refuses under the one pool's ceiling (the ceiling binds both sides)");
        led.free_block(b1);
        led.free_block(b2);
        led.free_block(b3);
        check(free_now() == 20 * M, "the pool is whole again");
    }

    // ---- the planner sees it as unified, and over-allocation is reported, never refused (D-041)
    {
        gf::configure(mac_shape());
        // the contract the two libraries share: the fake's UnifiedFacts mirror the planner's MetalFacts
        // field for field, so the same figures give the fake's ceiling and the planner's capacity
        MachineFacts f;
        f.ram_bytes = 64 * M;
        MetalFacts m;
        const gf::UnifiedFacts& uf = gf::config().unified_facts;
        m.pool_bytes = uf.pool_bytes;
        m.os_allowance_bytes = uf.os_allowance_bytes;
        m.recommended_max_working_set_bytes = uf.recommended_max_working_set_bytes;
        m.wired_limit_bytes = uf.wired_limit_bytes;
        f.metal = m;
        ModelDemand d;
        d.weights_must_bytes = 1 * M;
        d.kv_bytes_per_token = 1000;
        PlanConfig c;
        c.max_context = 100000;
        c.parallel = 1;
        c.full_context_conversations = 1;
        const PlanResult r = plan(f, d, c);
        check(r.unified, "the planner sees the fake's machine as unified");
        check(r.unified_capacity == gf::unified_capacity(),
              "the planner's unified_capacity is the fake's ceiling - one number, one rule");
        // need = 1 MiB of weights + 100000 x 1000 B of K/V = 101048576, against the 20 MiB cap
        check(!r.valid, "the over-allocated plan is invalid");
        check(r.shortfall == 101048576ull - 20 * M, "the shortfall is reported");
        check(r.largest_term == "unified K/V", "the largest term is the K/V");
        check(r.short_by.size() == 1 && r.short_by[0].where == "unified pool",
              "one pool, one report entry (the planner's D-041 shape)");
        check(r.short_by.size() == 1 && r.short_by[0].bytes == r.shortfall, "the entry carries the shortfall");
        check(r.configured.g == 1 && r.configured.context == 100000, "the report states what was asked");
        // the largest the 20 MiB pool guarantees under the request: 1 x (20971520 - 1048576) / 1000 = 19922
        check(r.guaranteed.g == 1 && r.guaranteed.context == 19922,
              "the report states what the machine CAN guarantee");
        check(strata::core::load_verdict(r) == strata::core::LoadVerdict::kOverAllocated,
              "the load's verdict is kOverAllocated - reported, never refused (D-041)");
        // a config that fits plans valid on the same facts, and the fake still serves its allocations
        PlanConfig small = c;
        small.max_context = 10000;
        const PlanResult r2 = plan(f, d, small);
        check(r2.valid && strata::core::load_verdict(r2) == strata::core::LoadVerdict::kValid,
              "the fitting plan is valid");
        void* p = nullptr;
        check(gf::malloc_device(&p, 10 * M) == gf::kSuccess, "the fake serves the fitting allocation");
        check(gf::free_device(p) == gf::kSuccess, "free");
    }

    // ---- the VMM family (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4 piece 1 "mem/ owns VMM"): CudaBackend's
    // virtual-memory shapes run on the fake's driver surface - reserve address space, back it granule at a
    // time, grant, give it back.  These are the shapes src/ds4/ds4_elastic.hpp carried; they live here now,
    // and the DS4 elastic pool calls them through a Backend instead of a second implementation.
    {
        gf::configure(mac_shape());
        std::unique_ptr<Backend> backend(make_cuda_backend());
        bool sup = false;
        check(backend->vmm_supported(0, &sup) == BackendError::ok && sup, "the fake offers virtual memory");
        size_t gran = 0;
        check(backend->vmm_granularity(0, &gran) == BackendError::ok && gran == 2 * M,
              "the granule is the fake's 2 MiB");
        // reserve a granule of address space, back it with one granule's chunk, map + grant + give it back
        void* va = nullptr;
        check(backend->vmm_reserve(0, gran, 0, &va) == BackendError::ok && va != nullptr,
              "the reservation takes address space");
        uint64_t h = 0;
        check(backend->vmm_create(0, gran, &h) == BackendError::ok && h != 0, "the granule's chunk is created");
        check(backend->vmm_map(0, va, gran, h) == BackendError::ok, "the chunk maps at the reservation");
        check(backend->vmm_set_access(0, va, 0, gran) == BackendError::ok, "the run is granted read-write");
        check(backend->vmm_unmap(0, va, gran) == BackendError::ok, "the mapping goes");
        check(backend->vmm_release(h) == BackendError::ok, "the chunk is released");
        check(backend->vmm_addr_free(va, gran) == BackendError::ok, "the address space is given back");
        // the family is additive: a backend that does not override it refuses, so the platforms without
        // virtual memory (the Metal build, gfx906, the DS4 route's rejecting observer) are unchanged
        struct BareBackend final : Backend {
            BackendError alloc_device(int, size_t, void** ptr) override { *ptr = nullptr; return BackendError::ok; }
            BackendError free_device(void*) override { return BackendError::ok; }
            BackendError alloc_host(size_t, bool, void** ptr) override { *ptr = nullptr; return BackendError::ok; }
            BackendError free_host(void*) override { return BackendError::ok; }
            BackendError register_host(void*, size_t) override { return BackendError::ok; }
            BackendError unregister_host(void*) override { return BackendError::ok; }
            BackendError mem_get_info(int, size_t* f, size_t* t) override { *f = 0; *t = 0; return BackendError::ok; }
            const char* name() const override { return "bare"; }
        };
        BareBackend bare;
        bool bare_sup = true;
        check(bare.vmm_supported(0, &bare_sup) == BackendError::unsupported && !bare_sup,
              "a backend without the family reports no virtual memory");
        size_t bare_gran = 123;
        check(bare.vmm_granularity(0, &bare_gran) == BackendError::unsupported && bare_gran == 0,
              "and no granule");
        check(bare.vmm_reserve(0, gran, 0, nullptr) == BackendError::unsupported, "no reservation");
        check(bare.vmm_map(0, nullptr, gran, 1) == BackendError::unsupported, "no mapping");
        check(bare.vmm_set_access(0, nullptr, 0, gran) == BackendError::unsupported, "no grant");
    }

    std::printf("gpu_fake_unified_test: %d checks OK\n", checks);
    return 0;
}