// runtime/tests/p3_scenarios_test.cpp - the P3 L1 scenario suite (PLAN-p3-l1-scenarios step 1;
// ref/ARCH-saguaro.md 15's L1 list; ref/P3-BREAKDOWN.md Q9; PLAN-migration.md's P3 exit).
//
// Q9's answer, stated once: P3's L1 is the LIBRARIES on gpu::fake.  generate.cpp's main() cannot run
// on the fakes until P4 splits it (it needs the CUDA build; ARCH 0 says P3's code is libraries called
// from main()), so this file drives the P3 libraries the way the engine will call them - the claim
// book (runtime/conv), the give-way Broker over fake evictables (runtime/mem), displacement and the
// equal-rank break (runtime/sched), the pause bookkeeping (engines/qfn/src/program/pause_path.hpp),
// the planner and the memory modes (runtime/mem, engines/qfn/include/saguaro_qfn/core), the HostArena
// (runtime/mem) and the vision loan (engines/qfn/include/saguaro_qfn/program/vlen_loan.hpp) - against
// gpu::fake as the card and the host.  No GPU, no CUDA, no engine (the host_arena_test /
// gpu_fake_test pattern); the engine-integrated behaviour is proven by card G4/GM (P4).
//
// The scenarios, each the plan's own (ARCH 15's L1 list, the P3 exit):
//   1. the Paul 164K case - a 164K conversation on a 24 GB fake P40 with an 8 GiB resident budget,
//      restored, then a second admitted: ANSWERED (CTX-1, MEM-6);
//   2. two growing to exhaustion - the pool runs out under two growers: the claim asks the broker,
//      the broker answers needs_pause, nothing is refused (MEM-5, MEM-7, CTX-2);
//   3. the equal-rank break, forced and unforced (SCHED-9a, D-030);
//   4. a paused resume with no duplicate token (LIFE-8, LIFE-9, DET-4);
//   5. no refusal outcome anywhere - the three outcome sets pinned at compile time (CTX-1, MEM-5);
//   6. an impossible config rejected with numbers and a suggestion (CTX-3, PLAT-5);
//   7. a dedicated pin failure - the load CONTINUES shared, loudly (MEM-11, D-041);
//   8. forced continues shared - runs_shared's one rule (CTX-7, D-041);
//   9. game pressure with continuous heartbeats - the fake foreign process, the give, the reason
//      (MEM-9, SCHED-11, D-038, D-008);
//  10. vision wait + overrun - the loan in flight makes a K/V growth wait, the VOVER is absorbed
//      (MEM-5's one exception, MEM-12, MEM-13, D-026, D-031).  The >2x flag is the SERVER's
//      (serve/server.py's vision_overrun, pinned by serve/test_vision_scale_server.py); the engine
//      half pinned here is the wait and the absorption.
//
// The rules this file carries are tagged above (@rule ...), per VER-1/VER-3.  SCHED-3 (admission
// never refuses, it waits) is pinned behaviourally by scenario 1 but stays pending: P5 in spec.lock,
// so it carries no tag here.

// @rule CTX-1
// @rule CTX-2
// @rule CTX-3
// @rule CTX-7
// @rule MEM-5
// @rule MEM-6
// @rule MEM-9
// @rule MEM-11
// @rule MEM-12
// @rule MEM-13
// @rule LIFE-8
// @rule LIFE-9
// @rule SCHED-9
// @rule SCHED-9a
// @rule SCHED-11
// @rule DET-4
// @rule PERF-9
// @rule PLAT-5

#include "saguaro/conv/claims.hpp"
#include "saguaro/mem/broker.hpp"
#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/host_arena.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/mem/pressure.hpp"
#include "saguaro/sched/displace.hpp"
#include "grow_path.hpp"
#include "pause_path.hpp"
#include "saguaro_qfn/core/memory_modes.hpp"
#include "saguaro_qfn/program/vlen_loan.hpp"

#include "gpu_fake.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gf = maya::gpu::fake;

// The two GrowOutcome / GrowResult names collide across the two namespaces (the claim book's and the
// broker's), so every use is qualified - the collision is the point: neither API has a refusal.
using saguaro::conv::Cells;
using saguaro::conv::ClaimBook;
using saguaro::conv::context_too_long;
using saguaro::mem::Backend;
using saguaro::mem::BackendError;
using saguaro::mem::Broker;
using saguaro::mem::Evictable;
using saguaro::mem::GiveRank;
using saguaro::mem::HostArena;
using saguaro::mem::HostArenaConfig;
using saguaro::mem::HostArenaOps;
using saguaro::mem::Ledger;
using saguaro::mem::LoanId;
using saguaro::mem::MachineFacts;
using saguaro::mem::ModelDemand;
using saguaro::mem::Owner;
using saguaro::mem::PlanConfig;
using saguaro::mem::PlanResult;
using saguaro::mem::PressureMonitor;
using saguaro::mem::PressureRequest;
using saguaro::mem::Where;
using saguaro::mem::kNoLoan;
using saguaro::mem::kWaitReasonCardInUse;
using saguaro::mem::kWaitReasonGame;
using saguaro::mem::plan;
using saguaro::mem::over_allocated_line;
using saguaro::mem::runs_shared;
using saguaro::sched::ConvState;
using saguaro::sched::DisplaceInput;
using strata::program::GrowDecision;
using strata::program::GrowPath;
using strata::program::GrowTarget;
using strata::program::PauseConv;
using strata::program::PauseHooks;
using strata::program::PausePath;
using strata::program::WaitAction;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr uint64_t MIB = 1ull << 20;
constexpr uint64_t GIB = 1ull << 30;

// The Qwen4-35B-A3B UD-Q4_K_XL demand and Paul's box (tests/fixtures/mem_planner/paul.txt's figures,
// the production pack's split) - the scenario the plan names runs on them.
ModelDemand qwen4_demand() {
    ModelDemand d;
    d.weights_must_bytes = 1407835755;
    d.expert_bytes = 23311270389;
    d.kv_bytes_per_token = 10560;
    d.kv_resident_cells = 32768;
    d.overhead_device_bytes = 2237241754;   // the fixture's named overhead
    return d;
}

MachineFacts paul_facts() {
    MachineFacts f;
    f.devices.push_back({25769803776, 0});   // the Tesla P40, 24.0 GiB
    f.ram_bytes = 34359738368;
    f.node_bytes = {34359738368};
    return f;
}

PlanConfig paul_config(uint64_t max_context, uint64_t g) {
    PlanConfig c;
    c.max_context = max_context;
    c.parallel = 2;
    c.full_context_conversations = g;
    return c;
}

// The Ledger's backend is never touched by the HostArena's observe-only notes, so a backend that
// refuses everything satisfies the Ledger's constructor and proves the arena never routes an
// allocation through it (MEM-1: the arena makes no raw call, the Ledger records).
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

// The fake evictable (the broker_test pattern): a number of releasable bytes, a rank, a cost, and
// the calls it took.  offer() appends its owner to the shared order log so regrow's K/V-then-experts
// order (D-008) is visible.  The give-way order itself is giveway_order_test's.
class FakeEvictable : public Evictable {
public:
    FakeEvictable(Owner owner, GiveRank rank, double cost) : owner_(owner), rank_(rank), cost_(cost) {}

    Owner owner() const override { return owner_; }
    GiveRank rank() const override { return rank_; }
    size_t releasable(Where, int) const override { return releasable_; }
    double cost_per_byte() const override { return cost_; }
    size_t release(Where, int, size_t want, saguaro::mem::QuietPoint) override { return release_impl(want); }

    void offer(Where, int, size_t) override { offer_order().push_back(owner_); ++offers_; }

    void set_releasable(size_t n) { releasable_ = n; }
    size_t releases() const { return releases_; }
    size_t offers() const { return offers_; }

    static std::vector<Owner>& offer_order() {
        static std::vector<Owner> order;
        return order;
    }
    static void offer_order_reset() { offer_order().clear(); }

private:
    size_t release_impl(size_t want) {
        size_t got = want < releasable_ ? want : releasable_;
        releasable_ -= got;
        ++releases_;
        return got;
    }

    Owner owner_;
    GiveRank rank_;
    double cost_;
    size_t releasable_ = 0;
    size_t releases_ = 0;
    size_t offers_ = 0;
};

// ---- scenario 1: the Paul 164K case -------------------------------------------------------------
// A 164K conversation on a 24 GB fake P40 with an 8 GiB resident budget, restored from disk, then a
// second admitted beside it: both ANSWERED (CTX-1: never refused or truncated for memory).  The
// "restored" half is MEM-6's charged-once rule: the claim leaves with the row's owner (release) and
// comes back on the re-admit, charged once - never a second copy.
void scenario_paul_164k() {
    // the fake card: Paul's Tesla P40, 24 GiB, one NUMA node of host RAM
    gf::Config cfg;
    cfg.vram_bytes = 25769803776ull;
    cfg.device_count = 1;
    cfg.numa_nodes = 1;
    cfg.node_bytes = 34359738368ull;
    gf::configure(cfg);
    size_t free_b = 0, total_b = 0;
    check(gf::mem_get_info(&free_b, &total_b, 0) == gf::kSuccess && total_b == 25769803776ull,
          "the fake card is Paul's P40, 24 GiB");

    // the planner: Paul's box holds the pack at the configured guarantee (CTX-3)
    const PlanResult plan_r = plan(paul_facts(), qwen4_demand(), paul_config(262144, 2));
    check(plan_r.valid, "Paul's box holds the Qwen4 pack at 2 x 262144 (the plan the scenario loads)");

    // the claim book over an 8 GiB resident budget: the pool's cells at the model's K/V per token
    constexpr Cells kBytesPerCell = 10560;
    const Cells pool_cells = static_cast<Cells>(8 * GIB) / kBytesPerCell;
    ClaimBook claims(pool_cells, kBytesPerCell, "qfn");
    check(claims.reserve() == 32768, "the answer_reserve is the compiled 32K (D-001)");

    // the Broker over the card's free bytes, with the give-way table's holders registered.  The card
    // holds 4 GiB free of the 8 GiB the admission asks: the table's rank (1) covers the rest.
    uint64_t free_now = 4 * GIB;
    Broker broker([&](Where, int) { return free_now; });
    FakeEvictable saved_ram(Owner::kv, 1, 1.0);      // (1) saved conversations' RAM copies
    FakeEvictable idle_vram(Owner::kv, 3, 1.0);      // (3) idle conversations' VRAM
    FakeEvictable experts(Owner::experts, 7, 1.0);   // (7) the expert VRAM cache
    saved_ram.set_releasable(4 * GIB);
    idle_vram.set_releasable(4 * GIB);
    experts.set_releasable(4 * GIB);
    broker.add(&saved_ram);
    broker.add(&idle_vram);
    broker.add(&experts);

    GrowPath path(claims, broker);
    const std::vector<GrowTarget> targets{{Where::device, 0, 8 * GIB}};

    // the 164K conversation: 164 * 1024 tokens of prompt, admitted
    constexpr Cells kPrompt164K = 164 * 1024;
    const Cells claim_a = claims.admit(1, kPrompt164K, 32768, 262144);
    check(claim_a == kPrompt164K + 32768, "the claim is prompt + answer_reserve (MEM-6)");
    check(path.admit(1, kPrompt164K, 32768, 262144, targets) == GrowDecision::kBacked,
          "the 164K conversation is admitted and BACKED (CTX-1: answered, never refused)");
    check(saved_ram.releases() == 1, "the shortfall came through the table's rank (1) (MEM-7)");

    // restored from disk: the claim leaves with the row's owner and comes back charged ONCE
    claims.release(1);
    check(!claims.admitted(1) && claims.charged_cells() == 0, "the claim leaves with the row (MEM-6)");
    check(path.admit(1, kPrompt164K, 32768, 262144, targets) == GrowDecision::kBacked,
          "the restored conversation is re-admitted and backed");
    check(claims.charged_cells() == claim_a, "the re-admit charges the difference, never a second copy (MEM-6)");

    // a second conversation admitted beside it: both answered
    check(path.admit(2, kPrompt164K, 32768, 262144, targets) == GrowDecision::kBacked,
          "the second conversation is admitted beside the first");
    check(claims.charged_cells() == 2 * claim_a, "both claims are charged (MEM-6)");
    check(claims.free_cells() == pool_cells - 2 * claim_a, "the pool's free cells follow the claims");

    // growth inside the claim never waits and never asks the broker (MEM-6)
    const saguaro::conv::GrowResult g = claims.grow(1, claim_a - 1);
    check(g.outcome == saguaro::conv::GrowOutcome::kInside && g.need_bytes == 0,
          "growth inside the claim is always inside");
    check(path.grow(1, claim_a - 1, Where::device, 0) == GrowDecision::kBacked, "the step backs on itself");

    // the host side: the arena registers ahead of need and the growth sub-allocates WITHOUT
    // registering (PERF-9, ARCH 2.4: cudaHostRegister never runs on the step path)
    RejectBackend backend;
    Ledger ledger(backend);
    HostArenaOps ops;
    ops.alloc = [](size_t bytes, int) { return std::malloc(bytes == 0 ? 1 : bytes); };
    ops.free = [](void* p, size_t) { std::free(p); };
    ops.reg = [](void* p, size_t bytes, int node) { return gf::host_register(p, bytes, node) == gf::kSuccess; };
    ops.unreg = [](void* p) { return gf::host_unregister(p) == gf::kSuccess; };
    HostArenaConfig arena_cfg;
    arena_cfg.chunk_bytes = 64 * MIB;
    HostArena arena(&ledger, ops, arena_cfg);
    check(arena.ensure_ahead(0, 0) == 1, "the arena registers one chunk past the watermark, off the step");
    const uint64_t regs_before = gf::register_count();
    void* kv = arena.alloc(1 * MIB, 0, 1);
    check(kv != nullptr, "the conversation's host K/V sub-allocates from the registered chunk");
    check(gf::register_count() == regs_before, "alloc() makes NO registration call (PERF-9, ARCH 2.4)");
    arena.release(kv);
}

// ---- scenario 2: two growing to exhaustion -------------------------------------------------------
// Two conversations grow until the pool is exhausted.  The claim asks the broker for the bytes it
// needs; the broker walks free bytes then the table's ranks 1..7; when the table is dry the answer
// is needs_pause (the scheduler's ranks 8/9), NEVER a refusal (MEM-5, CTX-1).  The wait is visible
// (SCHED-11): the caller carries the reason, it does not end the answer.  The ONLY end is
// max_context (CTX-2).
void scenario_two_growing_to_exhaustion() {
    gf::configure(gf::Config{});   // the card is irrelevant here: the pool is the claim's

    // a pool two growers exhaust: 2 x 64K cells at 1 KiB per cell = 128 MiB
    constexpr Cells kCellBytes = 1024;
    ClaimBook claims(128 * 1024, kCellBytes, "qfn");   // 131072 cells
    uint64_t free_now = 128 * MIB;   // the pool's bytes, free while the claims are admitted
    Broker broker([&](Where, int) { return free_now; });
    FakeEvictable experts(Owner::experts, 7, 1.0);
    experts.set_releasable(0);   // the table is dry: nothing to give
    broker.add(&experts);

    GrowPath path(claims, broker);
    const std::vector<GrowTarget> targets{{Where::device, 0, 64 * MIB}};

    // both admitted inside the pool: each claim is 64K cells, the pool is 128K
    check(path.admit(1, 32 * 1024, 32768, 262144, targets) == GrowDecision::kBacked, "grower 1 admitted");
    check(path.admit(2, 32 * 1024, 32768, 262144, targets) == GrowDecision::kBacked, "grower 2 admitted");
    check(claims.charged_cells() == claims.pool_cells(), "the two claims fill the pool (MEM-6)");

    // the pool is now in use: free falls to zero and the table is dry
    free_now = 0;

    // both grow past their claims: the answer is a WAIT, never a refusal
    const GrowDecision d1 = path.grow(1, 64 * 1024, Where::device, 0);
    const GrowDecision d2 = path.grow(2, 64 * 1024, Where::device, 0);
    check(d1 == GrowDecision::kWaitMemory, "grower 1 exhausted: kWaitMemory, never a refusal (CTX-1, MEM-5)");
    check(d2 == GrowDecision::kWaitMemory, "grower 2 exhausted: kWaitMemory, never a refusal");
    check(claims.charged_cells() == claims.pool_cells(), "the pool is never over-charged (MEM-6)");

    // the ONLY end is max_context (CTX-2): a claim at max ends `length`
    ClaimBook capped(64 * 1024, kCellBytes, "qfn");
    capped.admit(1, 32 * 1024, 32768, 64 * 1024);
    check(capped.grow(1, 64 * 1024).outcome == saguaro::conv::GrowOutcome::kAtMaxContext,
          "at max_context the claim is at max (CTX-2)");
    check(context_too_long(64 * 1024, 64 * 1024), "prompt + 1 > max_context is the one refusal (CTX-2)");
    check(!context_too_long(64 * 1024 - 1, 64 * 1024), "a prompt inside max_context is never refused (CTX-1)");
}

// ---- scenario 3: the equal-rank break, forced and unforced --------------------------------------
// SCHED-9a / D-030: every grower blocked, one shared rank, the table exhausted -> the most recently
// admitted grower pauses.  The unforced case and the FORCED case (the plan's over-allocation
// shortfall: the machine cannot guarantee, so the break repeats until one grower fits) - ARCH 5.4's
// termination argument: a lone grower is never paused, so one always fits.
void scenario_equal_rank_break() {
    // the rows live here so the spans below stay valid
    std::vector<uint64_t> held_a{4 * GIB}, held_b{4 * GIB};

    auto row = [](int id, double admitted_at, const std::vector<uint64_t>& held) {
        ConvState c;
        c.id = id;
        c.base_rank = saguaro::config::kDefaultRank;   // P3 runs everyone at rank 5
        c.admitted_at = admitted_at;
        c.held_bytes = std::span<const uint64_t>(held);
        c.growing = true;
        c.blocked = true;
        return c;
    };

    // unforced: two equal-rank growers, both blocked, the table exhausted -> the break fires and
    // the MOST RECENTLY admitted pauses (SCHED-9a)
    {
        std::vector<ConvState> convs = {row(1, 100.0, held_a), row(2, 200.0, held_b)};
        DisplaceInput in;
        in.convs = convs;
        in.grower = 1;
        in.table_exhausted = true;
        in.now = 300.0;
        const auto ev = saguaro::sched::deadlock_break(in);
        check(ev.has_value(), "the unforced equal-rank deadlock breaks (SCHED-9a)");
        check(ev->paused == 2, "the most recently admitted grower pauses (SCHED-9a)");
        check(ev->paused_bytes == 4 * GIB && ev->waiting_bytes == 4 * GIB,
              "the event carries both conversations' sizes (D-030)");
        check(ev->waiting == 1, "the waiting grower is the one that keeps growing");
    }

    // the table is NOT exhausted: no break (MEM-7 (1)-(7) first, always)
    {
        std::vector<ConvState> convs = {row(1, 100.0, held_a), row(2, 200.0, held_b)};
        DisplaceInput in;
        in.convs = convs;
        in.grower = 1;
        in.table_exhausted = false;
        in.now = 300.0;
        check(!saguaro::sched::deadlock_break(in).has_value(),
              "with the table unexhausted there is no break (MEM-7 first)");
    }

    // a lone blocked grower: the break must NOT fire - ARCH 5.4's termination needs one grower left
    // RUNNING ("A lone conversation always fits a valid plan"); that is the broker's wait path.
    {
        std::vector<ConvState> convs = {row(1, 100.0, held_a)};
        DisplaceInput in;
        in.convs = convs;
        in.grower = 1;
        in.table_exhausted = true;
        in.now = 300.0;
        check(!saguaro::sched::deadlock_break(in).has_value(),
              "a lone blocked grower is the broker's wait, not a break (ARCH 5.4)");
    }

    // a spread of ranks is SCHED-9's, not the break's
    {
        ConvState low = row(1, 100.0, held_a);
        low.base_rank = saguaro::config::kDefaultRank - 1;
        std::vector<ConvState> convs = {low, row(2, 200.0, held_b)};
        DisplaceInput in;
        in.convs = convs;
        in.grower = 1;
        in.table_exhausted = true;
        in.now = 300.0;
        check(!saguaro::sched::deadlock_break(in).has_value(),
              "growers of different ranks are not the equal-rank break (SCHED-9)");
    }

    // FORCED: the over-allocated plan's shortfall - the planner reports what the machine CAN
    // guarantee; under it the break still terminates (pause_path's pinned shape).
    {
        const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config(1048576, 8));
        check(!r.valid, "the FORCED config is over-allocated (the plan says so, never refuses)");
        check(r.configured.g == 8 && r.configured.context == 1048576, "the configured pair is reported");
        check(r.guaranteed.g >= 1 && r.guaranteed.context >= 1, "the guaranteed pair is reported");
        check(r.guaranteed.g * r.guaranteed.context <= r.configured.g * r.configured.context,
              "the guaranteed pair is under the request's (the planner's own bound)");

        PausePath pp(PauseHooks{
            [](int) { return true; },
            [](int) { return true; },
            nullptr,
            [](std::string_view) {},
            [](std::string_view) {},
            nullptr,
        });
        pp.track(PauseConv{.slot = 0, .id = 1, .base_rank = saguaro::config::kDefaultRank,
                           .admitted_at = 100.0, .held = {4 * GIB}, .growing = true, .blocked = true});
        pp.track(PauseConv{.slot = 1, .id = 2, .base_rank = saguaro::config::kDefaultRank,
                           .admitted_at = 200.0, .held = {4 * GIB}, .growing = true, .blocked = true});
        // the paused conversation carries a real position into the pause, so the checks below say what
        // their messages say - a produced_of == 0 with set_produced never called is trivially true
        // (nits-g4-141 B13: the same shape as scenario 4's, fixed there too)
        pp.set_produced(2, 567);
        check(pp.on_wait(1) == WaitAction::kPauseRequested, "the FORCED deadlock asks for a pause");
        check(pp.run_boundary(), "the pause runs at the step boundary");
        check(pp.produced_of(2) == 567, "the paused conversation keeps its position (Q18)");
        check(pp.resume_next(), "the paused one resumes when there is room");
        check(pp.produced_of(2) == 567, "the resume continues at the same position - no token twice (DET-4)");
    }
}

// ---- scenario 4: a paused resume with no duplicate token ----------------------------------------
// LIFE-8 / LIFE-9 / DET-4: the pause defers to the next step boundary, the BSlot fields (x, p,
// produced, draft, sampler state) never leave memory, and the resume continues at the position it
// paused at - a seeded request draws the SAME token at the SAME position across a pause to RAM, so
// no token is sent twice.
void scenario_paused_resume_no_duplicate_token() {
    double now = 1000.0;
    std::vector<std::string> lines;
    std::vector<int> parked;
    std::vector<int> restored;
    PausePath pp(PauseHooks{
        [&](int slot) { parked.push_back(slot); return true; },
        [&](int slot) { restored.push_back(slot); return true; },
        nullptr,
        [&](std::string_view l) { lines.emplace_back(l); },
        [](std::string_view) {},
        [&now] { return now; },
    });

    // the conversation runs and produces: the position rides the row
    pp.track(PauseConv{.slot = 3, .id = 7, .base_rank = saguaro::config::kDefaultRank,
                       .admitted_at = 100.0, .held = {2 * GIB}});
    pp.set_produced(7, 1234);

    // a lower-rank conversation gives way (SCHED-9): the pick is DEFERRED to the boundary
    pp.track(PauseConv{.slot = 4, .id = 8, .base_rank = saguaro::config::kDefaultRank - 1,
                       .admitted_at = 50.0, .held = {1 * GIB}});
    // the paused conversation carries a real position into the pause, so the check below says what its
    // message says - produced_of(8) == 0 with set_produced never called is trivially true (nits-g4-141 B13)
    pp.set_produced(8, 4321);
    check(pp.on_wait(7) == WaitAction::kPauseRequested, "the lower-rank conversation is picked (SCHED-9)");
    check(parked.empty(), "the park is DEFERRED to the next step boundary (LIFE-8)");
    check(pp.run_boundary(), "the boundary runs the park");
    check(parked.size() == 1 && parked[0] == 4, "the park ran on the victim's slot");
    check(!lines.empty() && lines.back().rfind("BPAUSE 4 ", 0) == 0, "the BPAUSE line goes out (ARCH 1.2)");

    // the resume: the SAME slot (Q8), the position intact, no token sent twice (DET-4)
    now += 5.0;
    check(pp.resume_next(), "the paused conversation resumes");
    check(restored.size() == 1 && restored[0] == 4, "the restore ran on the SAME slot (Q8)");
    check(pp.produced_of(8) == 4321, "the resumed conversation's position is what it paused with");
    check(!lines.empty() && lines.back().rfind("BRESUME 4 ", 0) == 0, "the BRESUME line goes out");

    // the position of the conversation that kept running is untouched across the other's pause
    check(pp.produced_of(7) == 1234, "the running conversation's position is untouched (DET-4)");

    // the grace (D-032): a conversation resumed inside kResumeGraceS may not be displaced again;
    // the one resumed past the grace may (the grace check is the pick's only clock use)
    {
        std::vector<uint64_t> held{1 * GIB};
        ConvState grower;
        grower.id = 7;
        grower.base_rank = saguaro::config::kDefaultRank;
        grower.admitted_at = 10.0;
        grower.held_bytes = std::span<const uint64_t>(held);
        auto resumed_row = [&](int id, double admitted_at, double resumed_at) {
            ConvState c;
            c.id = id;
            c.base_rank = saguaro::config::kDefaultRank - 1;   // strictly lower than the grower's
            c.admitted_at = admitted_at;
            c.resumed_at = resumed_at;
            c.held_bytes = std::span<const uint64_t>(held);
            return c;
        };
        std::vector<ConvState> convs = {
            grower,
            resumed_row(9, 100.0, now - 1.0),                                  // resumed 1 s ago
            resumed_row(10, 200.0, now - (saguaro::config::kResumeGraceS + 1.0)),   // resumed past the grace
        };
        DisplaceInput in;
        in.convs = convs;
        in.grower = 7;
        in.table_exhausted = true;
        in.now = now;
        const auto victim = saguaro::sched::pick_victim(in);
        check(victim.has_value() && *victim == 10,
              "the just-resumed conversation is inside the grace, the older one is not (D-032, SCHED-9)");
    }
}

// ---- scenario 5: no refusal outcome anywhere ----------------------------------------------------
// CTX-1 / MEM-5: there is NO memory refusal in the API.  The three outcome sets are pinned at
// compile time - a switch with every enumerator listed and NO default, so a fourth outcome breaks
// the build - and at run time every outcome the scenarios produce is one of the listed ones.
void scenario_no_refusal_outcome() {
    // the claim book's three outcomes (claims.hpp): inside / needs room / at max.  No default arm:
    // a fourth enumerator is a compile error here (-Wswitch).
    auto known_conv = [](saguaro::conv::GrowOutcome o) {
        switch (o) {
            case saguaro::conv::GrowOutcome::kInside:
            case saguaro::conv::GrowOutcome::kNeedsRoom:
            case saguaro::conv::GrowOutcome::kAtMaxContext:
                return true;
        }
        return false;
    };
    // the broker's three outcomes (broker.hpp): granted / wait vision / needs pause.
    auto known_broker = [](saguaro::mem::GrowOutcome o) {
        switch (o) {
            case saguaro::mem::GrowOutcome::granted:
            case saguaro::mem::GrowOutcome::wait_vision:
            case saguaro::mem::GrowOutcome::needs_pause:
                return true;
        }
        return false;
    };
    // the glue's four decisions (grow_path.hpp): backed / wait memory / wait vision / at max.
    auto known_glue = [](GrowDecision d) {
        switch (d) {
            case GrowDecision::kBacked:
            case GrowDecision::kWaitMemory:
            case GrowDecision::kWaitVision:
            case GrowDecision::kAtMaxContext:
                return true;
        }
        return false;
    };

    check(known_conv(saguaro::conv::GrowOutcome::kInside) &&
              known_conv(saguaro::conv::GrowOutcome::kNeedsRoom) &&
              known_conv(saguaro::conv::GrowOutcome::kAtMaxContext),
          "the claim book's outcomes are exactly three, none a refusal (MEM-6, CTX-1)");
    check(known_broker(saguaro::mem::GrowOutcome::granted) &&
              known_broker(saguaro::mem::GrowOutcome::wait_vision) &&
              known_broker(saguaro::mem::GrowOutcome::needs_pause),
          "the broker's outcomes are exactly three, none a refusal (MEM-5)");
    check(known_glue(GrowDecision::kBacked) && known_glue(GrowDecision::kWaitMemory) &&
              known_glue(GrowDecision::kWaitVision) && known_glue(GrowDecision::kAtMaxContext),
          "the glue's decisions are exactly four, three of them waits (CTX-1)");
}

// ---- scenario 6: an impossible config rejected --------------------------------------------------
// CTX-3 / PLAT-5: the guarantee must physically exist.  An impossible config is INVALID with the
// numbers (need vs have per device and host, the largest term) and a suggested valid config - and
// disk never counts.  REFUSED at load is only what physically cannot run (the weights that must
// stay do not fit); an over-allocated context warns and flags (D-041), it does not stop.
void scenario_impossible_config() {
    // ARCH 5.2's own example: 8 x 1M needing ~100 GB on an 8 GB GPU + 16 GB RAM box
    MachineFacts small_box;
    small_box.devices.push_back({8 * GIB, 0});
    small_box.ram_bytes = 16 * GIB;
    small_box.node_bytes = {16 * GIB};
    ModelDemand big;
    big.weights_must_bytes = 20 * GIB;   // the weights alone do not fit an 8 GB card
    big.kv_bytes_per_token = 10560;
    const PlanResult r = plan(small_box, big, paul_config(1048576, 8));
    check(!r.valid, "the impossible config is invalid (CTX-3)");
    check(r.shortfall > 0 && !r.largest_term.empty(), "the verdict carries the shortfall and the largest term");
    check(!r.devices.empty() && !r.devices[0].ok, "the failing line is named per device");

    // an over-allocated (but physically runnable) config is REPORTED, never refused (D-041,
    // PLAT-5: refuse only what physically cannot run; otherwise warn and suggest): the numbers -
    // configured vs guaranteed, the shortfall per line - and a suggested valid config come with it.
    const PlanResult over = plan(paul_facts(), qwen4_demand(), paul_config(1048576, 8));
    check(!over.valid, "the over-allocated config is invalid too");
    check(over.short_by.size() > 0, "the shortfall is reported per line (the over-allocation report)");
    check(over.suggestions.max_g > 0 || over.suggestions.max_context > 0 || over.suggestions.pair_g > 0,
          "a suggested valid config comes with it (CTX-3, PLAT-5: warn and suggest, never refuse)");
    const std::string line = over_allocated_line(over);
    check(line.rfind("OVER-ALLOCATED: guaranteed ", 0) == 0, "the one load line says OVER-ALLOCATED");
}

// ---- scenario 7: a dedicated pin failure --------------------------------------------------------
// MEM-11 / D-041: a failed dedicated pin CONTINUES on SHARED, loudly - the load line carries the
// pin's numbers and the fix, the INFO line flags pin_failed=1.  There is no force_config and no
// stop: D-041 supersedes D-020's stop for the pin case.
void scenario_dedicated_pin_failure() {
    const strata::core::ModeVerdict v = strata::core::dedicated_verdict(false, 3 * GIB, "node 0");
    check(v.mode == strata::core::MemoryMode::shared, "a failed pin falls back to SHARED (MEM-11, D-041)");
    check(v.pin_failed, "the failure is flagged");
    check(v.short_by == 3 * GIB && v.short_where == "node 0", "the shortfall is carried");
    const std::string line = strata::core::pin_failed_line(v, "VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB");
    check(line.find("continues SHARED") != std::string::npos, "the loud line says the load continues SHARED");
    check(line.find("there is no force_config") != std::string::npos,
          "the line says there is no force_config (D-041)");

    // a good pin stays dedicated
    const strata::core::ModeVerdict ok = strata::core::dedicated_verdict(true, 0, "");
    check(ok.mode == strata::core::MemoryMode::dedicated && !ok.pin_failed, "a good pin stays dedicated");

    // the dedicated load's byte plan over the real planner (ARCH 5.7's table)
    const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config(524288, 2));
    const strata::core::DedicatedLoadPlan p = strata::core::dedicated_load_plan(r);
    check(p.host_lock_bytes == r.kv_pinned + r.expert_ram,
          "the host lock is the guarantee's host share + the expert RAM tier");
    check(strata::core::vram_backed_matches(p.device_total, p), "VRAM backed == plan (MEM-11)");
}

// ---- scenario 8: forced continues shared --------------------------------------------------------
// CTX-7 / D-041: a forced load ALWAYS runs shared.  runs_shared's one rule states it: shared
// unless the machine mode says otherwise AND nothing failed.
void scenario_forced_continues_shared() {
    check(runs_shared(true, "dedicated"), "a failed pin runs shared even in dedicated mode (D-041)");
    check(!runs_shared(false, "dedicated"), "a good dedicated pin runs dedicated");
    check(runs_shared(false, "shared"), "shared is the default");
    check(runs_shared(true, "shared"), "a failure in shared mode is still shared");

    // the over-allocation report carries the configured vs guaranteed pair and the shortfall
    const PlanResult r = plan(paul_facts(), qwen4_demand(), paul_config(1048576, 8));
    check(!r.pin_failed, "the planner does not set pin_failed in this tree (the pin check is the modes')");
    check(r.configured.g == 8 && r.configured.context == 1048576, "the configured pair is the config's");
    check(r.guaranteed.g >= 1 && r.guaranteed.context >= 1, "the guaranteed pair is reported");
}

// ---- scenario 9: game pressure with continuous heartbeats ---------------------------------------
// MEM-9 / SCHED-11 / D-038: a foreign process grabs the card; the table gives through its ranks;
// when the table is dry the game wins and the wait's reason is "game" - the heartbeats keep
// carrying it, the request is never refused (ERR-8: gpu_busy is gone).  On the clear, the regrow is
// K/V first then experts (D-008).
void scenario_game_pressure_heartbeats() {
    gf::Config cfg;
    cfg.vram_bytes = 64 * MIB;
    cfg.device_count = 1;
    gf::configure(cfg);

    // the game grabs 48 MiB: free falls to 16 MiB, under the 24 MiB reserve
    gf::grab_vram(48 * MIB);
    size_t free_b = 0, total_b = 0;
    check(gf::mem_get_info(&free_b, &total_b, 0) == gf::kSuccess && free_b == 16 * MIB,
          "the grab shows as used on the card");

    // the monitor samples the card-use figure and posts the ask
    std::vector<PressureRequest> posted;
    PressureMonitor::Config mcfg;
    mcfg.shared_mode = true;
    mcfg.devices = 1;
    mcfg.device_reserve = 24 * MIB;
    PressureMonitor::Samplers samplers;
    samplers.device = [](int dev) -> saguaro::mem::DeviceUseFigures {
        size_t f = 0, t = 0;
        if (gf::mem_get_info(&f, &t, dev) != gf::kSuccess) return saguaro::mem::DeviceUseFigures{};
        saguaro::mem::DeviceUseFigures fig;
        fig.dev = dev;
        fig.card_used = t - f;
        fig.own_used = 0;
        fig.valid = true;
        return fig;
    };
    samplers.card_total = [](int dev) -> uint64_t {
        size_t f = 0, t = 0;
        return gf::mem_get_info(&f, &t, dev) == gf::kSuccess ? t : 0;
    };
    PressureMonitor monitor(mcfg, samplers, [&](const PressureRequest& r) { posted.push_back(r); });
    monitor.set_log_sink([](std::string_view) {});
    monitor.beat();
    check(posted.size() == 1 && posted[0].want == 8 * MIB, "the monitor posts the shortfall under the reserve");
    check(monitor.device_pressed(0), "the card is pressed");

    // the serve loop's drain runs it through the table: K/V rank 3 before experts rank 7
    uint64_t free_now = 16 * MIB;
    Broker broker([&](Where, int) { return free_now; });
    FakeEvictable kv(Owner::kv, 3, 1.0);
    FakeEvictable experts(Owner::experts, 7, 1.0);
    kv.set_releasable(3 * MIB);     // the table is nearly dry
    experts.set_releasable(2 * MIB);
    broker.add(&kv);
    broker.add(&experts);
    size_t given = 0;
    for (const auto& r : posted)
        if (!r.host) given += broker.external_pressure(Where::device, r.dev, r.want);
    check(given == 5 * MIB && given < 8 * MIB, "the table gave all it can and is still short");
    check(kv.releases() == 1 && experts.releases() == 1, "the give ran through the table's ranks (MEM-7)");

    // the exhaustion the heartbeat reason names (the game wins, the request is never refused)
    check(std::string(kWaitReasonGame) == "game", "the heartbeat reason while the game holds the card");
    check(std::string(kWaitReasonCardInUse) == "card in use by another program",
          "D-038's unloaded clause carries the server's reason");

    // the game frees the card: the clear posts and the regrow is K/V first then experts (D-008)
    posted.clear();
    gf::release_vram(48 * MIB);
    monitor.beat();
    check(posted.size() == 1 && posted[0].want == 0, "the card ours again posts the clear");
    free_now = 64 * MIB;
    FakeEvictable::offer_order_reset();
    broker.regrow();
    const std::vector<Owner>& order = FakeEvictable::offer_order();
    check(order.size() == 2 && order[0] == Owner::kv && order[1] == Owner::experts,
          "the regrow is K/V first, then experts (D-008)");
}

// ---- scenario 10: vision wait + overrun ---------------------------------------------------------
// MEM-5's one named exception (D-031): during an encode the vision loan is not reclaimable, so a
// K/V growth that needs its bytes WAITS for the encode (counted, heartbeats) - never refused.
// MEM-13 / D-026: an encode that overran its loan sends VOVER; the excess is absorbed through the
// give-way table in order and the encode is NEVER stopped for it.  The >2x flag is the server's
// (serve/server.py's vision_overrun); the engine half is the wait and the absorption.
void scenario_vision_wait_and_overrun() {
    gf::Config cfg;
    cfg.vram_bytes = 64 * MIB;
    gf::configure(cfg);

    uint64_t free_now = 8 * MIB;   // the encode holds most of the card
    Broker broker([&](Where, int) { return free_now; });
    FakeEvictable experts(Owner::experts, 7, 1.0);
    experts.set_releasable(0);     // the table is dry while the loan is out
    broker.add(&experts);

    strata::program::vlen_loan::VisionLoan loan(broker);

    // the loan goes out at a VLEND: in flight, not reclaimable
    const LoanId id = loan.begin(0, 48 * MIB);
    check(id != kNoLoan && loan.out(), "the VLEND puts the loan out (MEM-12, D-031)");

    // a K/V growth that needs the loan's bytes WAITS for the encode (MEM-5's exception)
    const saguaro::mem::GrowResult g = loan.grow(1, Where::device, 0, 48 * MIB);
    check(g.outcome == saguaro::mem::GrowOutcome::wait_vision,
          "the growth waits for the encode, never refused (MEM-5's one exception)");
    loan.note_wait_vision();
    check(loan.wait_vision_total() == 1, "the wait is counted (saguaro_wait_vision_total)");

    // the encode's end: the loan reclaims and the bytes are back with the lender
    check(loan.end(), "the VRECLAIM reclaims the loan");
    check(!loan.out(), "no loan between encodes (D-031)");
    experts.set_releasable(64 * MIB);   // the take-back gives the cache its room again
    check(loan.grow(1, Where::device, 0, 48 * MIB).outcome == saguaro::mem::GrowOutcome::granted,
          "the growth is granted once the encode is over");

    // the VOVER path (MEM-13): a malformed line is dropped, never answered
    int64_t excess = 0;
    check(!strata::program::vlen_loan::parse_vover("VOVER", excess), "\"VOVER\" alone is dropped");
    check(!strata::program::vlen_loan::parse_vover("VOVERX 5", excess), "a malformed line is dropped");
    check(strata::program::vlen_loan::parse_vover("VOVER 16", excess) &&
              excess == static_cast<int64_t>(16 * MIB),
          "the one line shape parses");

    // the excess is absorbed through the table in order; the encode is never stopped (D-026)
    const size_t absorbed = loan.vover(Where::device, 0, static_cast<size_t>(excess));
    check(absorbed == static_cast<size_t>(excess), "the VOVER excess is absorbed through the table (MEM-13)");
    const std::string line =
        strata::program::vlen_loan::vover_line(excess, absorbed, loan.loan_bytes());
    check(line.rfind("vision.loan_overrun{excess_mib=16", 0) == 0, "the one overrun line is the engine's half");
}

}  // namespace

int main() {
    scenario_paul_164k();
    scenario_two_growing_to_exhaustion();
    scenario_equal_rank_break();
    scenario_paused_resume_no_duplicate_token();
    scenario_no_refusal_outcome();
    scenario_impossible_config();
    scenario_dedicated_pin_failure();
    scenario_forced_continues_shared();
    scenario_game_pressure_heartbeats();
    scenario_vision_wait_and_overrun();
    std::printf("p3_scenarios_test: %d checks OK\n", checks);
    return 0;
}