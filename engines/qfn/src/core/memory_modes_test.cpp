// @rule MEM-11
// @rule CTX-7
// memory_modes_test.cpp - p3-memory-modes (1.4 P3 item 8; MEM-11, MEM-9 off in dedicated, D-008;
// UPDATE D-041): the memory modes' glue (saguaro_qfn/core/memory_modes.hpp) - the pure half.  The plan's
// step-4 tests that live here: "forced -> shared" (the pin's verdict, reworked for UPDATE D-041: a
// failed pin CONTINUES shared, loudly - there is no force_config and no stop) and "retag-only give"
// (the dedicated own give-way moves locked chunks by Ledger::retag, never by unpinning - ARCH 5.7's
// table).  Plus the mode parse, the dedicated load's byte plan over the REAL planner (the
// load_plan_test pattern: paul's box, the Qwen4-35B-A3B demand), the VRAM-backed == plan check and
// the lines.  Everything on CPU against the fake backend - no GPU, no CUDA, no engine (the
// ledger_test / load_plan_test pattern).
#include "saguaro_qfn/core/memory_modes.hpp"

#include "saguaro_qfn/core/load_plan.hpp"   // (the named-overhead constant the demand carries - the fixtures' figure)
#include "saguaro/mem/host_arena.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

using namespace strata::core;
using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

const uint64_t GI = 1024ull * 1024ull * 1024ull;

// The fake device backend (ledger_test's shape), with the free counters the retag-only rule reads:
// a give-way that frees is a give-way that unpins, and dedicated mode never unpins.
class FakeBackend : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void) dev;
        *ptr = std::malloc(bytes == 0 ? 1 : bytes);
        if (*ptr != nullptr) { ++alloc_device_calls; live_bytes_ += bytes; }
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_device(void* ptr) override {
        ++free_device_calls;
        std::free(ptr);
        return BackendError::ok;
    }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        (void) pinned;
        *ptr = std::malloc(bytes == 0 ? 1 : bytes);
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_host(void* ptr) override { std::free(ptr); return BackendError::ok; }
    BackendError register_host(void* ptr, size_t bytes) override { (void) ptr; (void) bytes; return BackendError::ok; }
    BackendError unregister_host(void* ptr) override { (void) ptr; return BackendError::ok; }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void) dev; (void) free_bytes; (void) total_bytes;
        return BackendError::ok;
    }
    const char* name() const override { return "fake"; }

    int alloc_device_calls = 0, free_device_calls = 0;
    uint64_t live_bytes_ = 0;
};

// Paul's box and the Qwen4-35B-A3B UD-Q4_K_XL demand (load_plan_test's figures: tests/fixtures/
// mem_planner/paul.txt's machine, the production pack's split) - the plan the dedicated load's byte
// plan is read from.
ModelDemand qwen4_demand() {
    ModelDemand d;
    d.weights_must_bytes = 1407835755;
    d.expert_bytes = 23311270389;
    d.kv_bytes_per_token = 10560;
    d.kv_resident_cells = 32768;
    d.overhead_device_bytes = named_overhead_device_bytes(700);   // the fixtures' 2237241754
    return d;
}

MachineFacts paul_facts() {
    MachineFacts f;
    f.devices.push_back({25769803776, 0});
    f.ram_bytes = 34359738368;
    f.node_bytes = {34359738368};
    return f;
}

PlanConfig paul_config() {
    PlanConfig c;
    c.max_context = 524288;
    c.parallel = 2;
    c.full_context_conversations = 2;
    return c;
}

}  // namespace

int main() {
    // ---- the mode (MEM-11: shared is the default; the settings block is the only source - CFG-1/CTX-7) ----
    {
        check(memory_mode_of("shared") == MemoryMode::shared, "\"shared\" reads as shared");
        check(memory_mode_of("dedicated") == MemoryMode::dedicated, "\"dedicated\" reads as dedicated");
        check(memory_mode_of("") == MemoryMode::shared, "an absent mode reads as the default, shared");
        check(memory_mode_of("Dedicated") == MemoryMode::shared, "the value is the schema's, exact");
        check(std::string(memory_mode_name(MemoryMode::shared)) == "shared", "the name round-trips");
        check(std::string(memory_mode_name(MemoryMode::dedicated)) == "dedicated", "the name round-trips");
    }

    // ---- the dedicated load's byte plan, over the real planner (ARCH 5.7's table) -------------------------
    {
        const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config());
        check(r.valid, "paul's box holds the Qwen4 pack at 2 x 524288 (the plan the mode reads)");
        const DedicatedLoadPlan p = dedicated_load_plan(r);
        check(p.host_lock_bytes == r.kv_pinned + r.expert_ram,
              "the host lock is the guarantee's host share + the expert RAM tier");
        check(p.host_lock_bytes > 0 && p.host_lock_bytes == r.kv_total + r.expert_ram,
              "the K/V pool is the pinned host share (CTX-3: the whole K/V against it)");
        check(p.device_share.size() == r.devices.size(), "one device share per card");
        uint64_t sum = 0;
        for (size_t i = 0; i < p.device_share.size(); ++i) {
            check(p.device_share[i] == r.devices[i].guarantee, "the device share is the card's guarantee line (the window split)");
            sum += p.device_share[i];
        }
        check(p.device_total == sum && p.device_total == r.kv_window, "the device total is the plan's VRAM window");
        // the unified (Apple) shape: one pool, the whole K/V is the device share, no expert RAM tier
        MachineFacts metal_facts;
        MetalFacts m;
        m.pool_bytes = 32 * GI;
        m.os_allowance_bytes = 0;
        m.recommended_max_working_set_bytes = 24 * GI;
        m.wired_limit_bytes = 0;
        metal_facts.metal = m;
        const PlanResult u = plan(metal_facts, qwen4_demand(), paul_config());
        const DedicatedLoadPlan up = dedicated_load_plan(u);
        check(u.valid && up.device_share.size() == 1 && up.device_share[0] == u.kv_total,
              "the unified pool's device share is the whole K/V (counted once, CTX-3a)");
        check(up.host_lock_bytes == u.kv_pinned, "the unified host lock is the K/V (the tier is the pool's own)");
    }

    // ---- the VRAM-backed check (MEM-11: "VRAM backed == plan") ----------------------------------------------
    {
        const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config());
        const DedicatedLoadPlan p = dedicated_load_plan(r);
        check(vram_backed_matches(p.device_total, p), "backed == plan passes");
        check(!vram_backed_matches(p.device_total - 1, p), "a byte short fails (== is the rule, not >=)");
        check(!vram_backed_matches(p.device_total + 1, p), "a byte over fails (the share is the pool's own)");
    }

    // ---- the pin's verdict: a failed pin continues SHARED (UPDATE D-041; MEM-11) ----------------------------
    {
        const ModeVerdict ok = dedicated_verdict(true, 0, "");
        check(ok.mode == MemoryMode::dedicated && !ok.pin_failed, "the pin holds: dedicated");

        const ModeVerdict failed = dedicated_verdict(false, 84 * GI, "host");
        check(failed.mode == MemoryMode::shared && failed.pin_failed,
              "a failed pin continues SHARED (UPDATE D-041: there is no force_config - the load never stops on the pin)");
        check(failed.short_by == 84 * GI && failed.short_where == "host", "the verdict carries the pin's numbers");
    }

    // ---- the lines: the loud pin-failed line (UPDATE D-041) and the dedicated load's -------------------------
    {
        const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config());
        const ModeVerdict mv = dedicated_verdict(false, 84 * GI, "host");
        const std::string line = pin_failed_line(mv, "VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB");
        check(line.rfind("the dedicated pin failed: VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB - ", 0) == 0,
              "the loud line leads with the failed pin and carries the pin's numbers and the fix");
        check(line.find("short 84.00 GiB host") != std::string::npos,
              "the loud line carries the shortfall");
        check(line.find("the load continues SHARED") != std::string::npos,
              "the loud line says the load continues shared");
        check(line.find("FORCED") == std::string::npos,
              "no FORCED label (UPDATE D-041: there is no force_config)");

        const DedicatedLoadPlan p = dedicated_load_plan(r);
        const std::string dl = dedicated_load_line(p, p.host_lock_bytes, p.device_total, "");
        check(dl.rfind("dedicated mode: the guarantee's host share + the expert RAM tier locked (", 0) == 0 &&
                  dl.find("the device share backed into the Ledger pool") != std::string::npos &&
                  dl.find("the pin holds") != std::string::npos,
              "the dedicated load line carries what was locked and backed");
        check(dl.find("P10") == std::string::npos, "no platform note: nothing trailing");
        const std::string dl_note = dedicated_load_line(p, 0, 0, "the Metal heaps lock at P10");
        check(dl_note.find("the Metal heaps lock at P10") != std::string::npos,
              "the platform note rides the line (macOS: the heaps are P10, ARCH 17.1)");
    }

    // ---- retag-only give (ARCH 5.7: "by retagging locked chunks; nothing unpinned") --------------------------
    {
        FakeBackend fake;
        Ledger led(fake);
        Tag t_experts;
        t_experts.owner = Owner::experts;
        t_experts.dev = 0;
        Block b;
        check(led.alloc(Where::device, 0, 4096, t_experts, &b) && b.live, "the locked chunk commits (the load backed it)");
        check(led.bytes(Owner::experts, Where::device, 0) == 4096, "the experts hold it");
        const int frees_before = fake.free_device_calls;

        Tag t_kv = t_experts;
        t_kv.owner = Owner::kv;
        t_kv.conv = 7;
        check(retag_give(led, b.chunk, t_kv), "retag_give moves the chunk to K/V (the lent guarantee)");
        check(led.bytes(Owner::experts, Where::device, 0) == 0 &&
                  led.bytes(Owner::kv, Where::device, 0) == 4096,
              "the bytes moved between the owners");
        check(led.chunk_count() == 1, "the chunk stays committed (the give-way never unbacks)");
        check(fake.free_device_calls == frees_before, "never unpin: no free ran during the give-way");

        Tag t_other_dev = t_kv;
        t_other_dev.dev = 1;
        check(!retag_give(led, b.chunk, t_other_dev), "a retag never moves memory between devices");
        check(!retag_give(led, 9999, t_kv), "an unknown chunk fails");
        check(led.bytes(Owner::kv, Where::device, 0) == 4096, "the failed retags moved nothing");

        Tag t_kv9 = t_kv;
        t_kv9.conv = 9;
        check(retag_give(led, b.chunk, t_kv9), "the conversation moves with the retag");
        check(fake.free_device_calls == frees_before, "still no free: the give-way is accounting-only");
        led.free_block(b);   // the teardown: the one free the test allows
        check(fake.free_device_calls == frees_before + 1, "the chunk frees only when the ledger frees it");
    }

    // ---- the HostArena's sub-allocation retag rides the same rule (host_arena.hpp's retag) -------------------
    {
        FakeBackend fake;
        Ledger led(fake);
        int reg_calls = 0, unreg_calls = 0;
        HostArenaOps aops;
        aops.alloc = [](size_t bytes, int) -> void* { return std::malloc(bytes == 0 ? 1 : bytes); };
        aops.free = [](void* p, size_t) { std::free(p); };
        aops.reg = [&reg_calls](void*, size_t, int) { ++reg_calls; return true; };
        aops.unreg = [&unreg_calls](void*) { ++unreg_calls; return true; };
        HostArenaConfig cfg;
        cfg.chunk_bytes = 1ull << 20;   // 1 MiB chunks for the test (the config's own knob)
        cfg.mode = HostArenaMode::dedicated;   // (the mode the dedicated load sets; the retag is mode-free)
        HostArena arena(&led, aops, cfg);
        check(arena.ensure_all(0, 1ull << 20) == 1, "the chunk is made and registered at load (all-at-load)");
        check(reg_calls == 1 && unreg_calls == 0, "one registration, nothing unregistered");
        void* p = arena.alloc(4096, 0, 3);
        check(p != nullptr, "the sub-allocation comes out of the registered chunk");
        check(led.bytes(Owner::kv, Where::host_pinned, 0) == 4096, "the bytes are recorded under kv on the node");
        check(arena.retag(p, 5), "the arena's retag moves the sub-allocation to another conversation");
        check(arena.conv_bytes(3) == 0 && arena.conv_bytes(5) == 4096, "the conversation rows moved");
        check(reg_calls == 1, "no new registration (the chunk was registered at load - N5)");
        check(unreg_calls == 0, "never unpin: nothing is unregistered while the arena lives");
    }

    std::printf("memory_modes_test: %d checks OK\n", checks);
    return 0;
}