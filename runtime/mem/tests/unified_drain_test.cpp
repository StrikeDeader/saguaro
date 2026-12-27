// runtime/mem/tests/unified_drain_test.cpp - MU-2's CPU test (PLAN-mu-2-mac-drain step 2;
// ref/DESIGN-metal-unify.md 6's MU-2 row; ref/SPEC-saguaro.md MEM-9; D-008, D-046).  The plan's
// "CPU tests with mu-4's fake unified-memory host": gpu::fake's unified mode (MU-4) is the "as a Mac"
// pool, a fake arena (the Metal tree's ExpertStream give_way / grow_back semantics at the test's
// scale) stands in for the streamed expert arena, and the whole path the engine now runs - the
// PressureMonitor's Mac beat (MU-3) posts Where::unified asks, UnifiedGiveDrain's two gates decide,
// Broker::external_pressure / regrow give through the table, the arena's Evictable acts - runs here
// end to end on Linux.  No Apple API, no Mac, no GPU: the sampler is a script (mac_pressure_test's
// pattern), the clock is beat_at's injected one.
//
// What the plan names, pinned here:
//   * warn -> give: a warn posts the ask, the drain runs it through the Broker's rank 7 (the arena
//     gives slots back, the pool's free grows by what was freed), the gave-back log lines present;
//   * clear -> regrow: the 10 s hold + the hysteresis room post the CLEAR, Broker::regrow offers the
//     pool's room, the arena revives its retired slots - and the regrow stays under the pool's
//     capacity (the footprint cap: free bytes judged against the cap, D-046);
//   * no thrash (hysteresis): the counted rule (a lasting warn whose share rose gives nothing),
//     gate 1 (a give skipped while the available share stands high - the arena HOLDS ITS FILL, the
//     32 GB Mac's acceptance) and gate 2 (a give that freed NOTHING suppresses further asks until
//     the CLEAR - the arena is not flogged at its least layout);
//   * K/V growth beside it (D-019's reserve): while the arena has given back, a growing K/V takes
//     the freed room from the SAME pool, and the pool's capacity - the OS working set subtracted,
//     D-019's reserve counted once - refuses past it; the regrow afterwards is bounded by what is
//     free under that cap.
//
// Plus DESIGN-metal-unify 4's two L1 cases this suite did not yet carry (the P3 exit names them;
// ref/PLAN-migration.md's P3 exit "the Mac: DESIGN-metal-unify 4's L1 cases green on Linux and
// macOS CI"), on gpu::fake's unified pool with the REAL Ledger over it (the mem:: backend -
// runtime/mem/src/backend_cuda.cpp - compiled against the fake's compat shim, gpu_fake_unified_test's
// seat):
//   * case 1 - two conversations; one grows to 100K and ends: the arena is back at its target after
//     ONE regrow, with the bytes checked in the fake Ledger (MEM-14: the arena gives way to K/V and
//     regrows when the bytes return; MEM-6: the K/V is charged once, to the conversation; MEM-9's
//     regrow clause - D-008's K/V-first order is broker_test's / scenario 9's);
//   * case 2 - an idle conversation's 262K K/V parks BEFORE the arena gives (MEM-7's unified wording,
//     D-045: on one pool "move to RAM" frees nothing, so ranks 3/6 park to disk - the parts freed from
//     the one pool - and the order is unchanged: the idle conversation gives before the arena's rank
//     7; the save-if-not-clean half is LIFE-11's, park_policy_test's).
//
// The seams' definitions (window.cpp) and the Apple adapter are the Mac build's checks (the plan:
// "Metal build cannot run here"); REPORT-mu-2-mac-drain.md lists them.

// @rule MEM-7
// @rule MEM-9
// @rule MEM-14

#include "gpu_fake.hpp"

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/broker.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/mac_pressure.hpp"
#include "saguaro/mem/pressure.hpp"
#include "saguaro/mem/unified_drain.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gf = maya::gpu::fake;

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr size_t M = 1ull << 20;
constexpr size_t SLOT = 1 * M;   // one arena slot: give_way / grow_back move whole slots (the engine's chunks' ends)

// The fake's "as a Mac" config - gpu_fake_unified_test's shape: a 64 MiB pool, 4 MiB of OS allowance,
// a 48 MiB working-set ceiling, a 20 MiB raised wired limit; the capacity is min(64 - 4, 48, 20) = 20.
gf::Config mac_shape() {
    gf::Config c;
    c.unified = true;
    c.unified_facts.pool_bytes = 64 * M;
    c.unified_facts.os_allowance_bytes = 4 * M;
    c.unified_facts.recommended_max_working_set_bytes = 48 * M;
    c.unified_facts.wired_limit_bytes = 20 * M;
    return c;
}

size_t pool_free() {
    size_t f = 0, t = 0;
    if (gf::mem_get_info(&f, &t) != gf::kSuccess) {
        std::fprintf(stderr, "FAIL: mem_get_info\n");
        std::exit(1);
    }
    return f;
}

// The fake arena: the Metal tree's ExpertStream give_way / grow_back at the test's scale (stream.h:72-79).
// Slots are whole pool allocations (the engine's arena chunks' pages); give_way retires slots from the
// ends until `want` bytes were given and unmaps them (the bytes go back to the one pool); grow_back
// revives the retired slots while `room` allows AND the pool takes them (the engine's fits lambda -
// pressure_regrow_fits against the footprint cap - is the pool's ceiling here, D-046's "free bytes
// judged against the cap").
class FakeArena {
public:
    void fill(size_t slots) {
        for (size_t i = 0; i < slots; ++i) {
            void* p = nullptr;
            if (gf::malloc_device(&p, SLOT) != gf::kSuccess) break;
            live_.push_back(p);
        }
    }
    size_t give(size_t want) {
        size_t freed = 0;
        while (freed < want && !live_.empty()) {
            void* p = live_.back();
            live_.pop_back();
            retired_.push_back(p);
            gf::free_device(p);   // give_way unmaps: the bytes go back to the pool
            freed += SLOT;
        }
        return freed;
    }
    size_t grow(size_t room) {
        size_t back = 0;
        while (back < room && !retired_.empty()) {
            void* p = nullptr;
            if (gf::malloc_device(&p, SLOT) != gf::kSuccess) break;   // the ceiling refuses (the engine: pressure_regrow_fits)
            retired_.pop_back();
            live_.push_back(p);
            back += SLOT;
        }
        return back;
    }
    size_t mapped() const { return live_.size() * SLOT; }
    size_t retired() const { return retired_.size(); }

private:
    std::vector<void*> live_;
    std::vector<void*> retired_;
};

// The compiled table's rank of a step's id (D-002: read, never retyped - unified_arena_rank()'s is
// the arena's read, this is the idle conversations' step's).  0 when the id is not in the table.
GiveRank table_rank(const char* id) {
    for (size_t i = 0; i < kGiveWaySteps; ++i)
        if (std::strcmp(saguaro::config::kGiveWayOrder[i].id, id) == 0)
            return static_cast<GiveRank>(saguaro::config::kGiveWayOrder[i].rank);
    return 0;
}

// The shared give-order log: release() appends the holder's owner, so a scenario's "who gave before
// whom" is visible (p3_scenarios_test's offer_order pattern, on the give side).
std::vector<Owner>& give_order() {
    static std::vector<Owner> order;
    return order;
}
void give_order_reset() { give_order().clear(); }

// The idle conversation's K/V as the table's rank-3 holder on the unified pool (MEM-7 (3): "VRAM of
// conversations idle longer than recent_s"; DESIGN-metal-unify 4's evictables table: on unified the
// release IS the park to disk - D-045: moving to RAM frees nothing on one pool, so the parts are
// freed from the pool here; the save-if-not-clean half is LIFE-11's, park_policy_test's).  The parts
// are whole pool allocations (the conversation's K/V parts at the test's scale; the case's 262K
// cells stand in as the pool bytes they held).
class IdleConvEvictable : public Evictable {
public:
    IdleConvEvictable(std::vector<void*> parts) : parts_(std::move(parts)) {}

    Owner owner() const override { return Owner::kv; }
    GiveRank rank() const override { return table_rank("idle_vram_old"); }
    double cost_per_byte() const override { return 1.0; }

    size_t releasable(Where where, int) const override {
        if (where != Where::unified) return 0;
        return parts_.size() * SLOT;
    }

    // The park: the parts freed from the one pool, up to `want` (the bytes the give needs come back).
    size_t release(Where where, int, size_t want, QuietPoint) override {
        if (where != Where::unified || want == 0) return 0;
        size_t freed = 0;
        while (freed < want && !parts_.empty()) {
            void* p = parts_.back();
            parts_.pop_back();
            gf::free_device(p);
            freed += SLOT;
        }
        if (freed > 0) {
            ++releases_;
            give_order().push_back(Owner::kv);
        }
        return freed;
    }

    size_t releases() const { return releases_; }
    size_t parts() const { return parts_.size(); }

private:
    std::vector<void*> parts_;
    size_t releases_ = 0;
};

// The recorded Mac-like sample (mac_pressure_test's shape)
MacUseFigures sample(int level, double pct, uint64_t pool_used, uint64_t phys = 64 * M) {
    MacUseFigures f;
    f.valid = true;
    f.level = level;
    f.pct = pct;
    f.phys = phys;
    f.pool_used = pool_used;
    return f;
}

std::chrono::steady_clock::time_point at(std::chrono::steady_clock::time_point t0, double ms) {
    return t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                   std::chrono::duration<double, std::milli>(ms));
}

// The seat: the monitor + the drain + the Broker + the arena, wired as generate.cpp wires them
// (the unified Broker's free bytes are the pool's free; the drain's pct is the test's figure).
struct Seat {
    FakeArena arena;
    MacUseFigures script;
    double pct_now = -1;
    std::vector<PressureRequest> posted;
    std::vector<std::string> logs;
    std::chrono::steady_clock::time_point t0;
    std::unique_ptr<PressureMonitor> monitor;
    std::unique_ptr<UnifiedArenaEvictable> ev;
    std::unique_ptr<Broker> broker;
    std::unique_ptr<UnifiedGiveDrain> drain;

    explicit Seat(uint64_t warn_give) {
        PressureMonitor::Samplers sam;
        sam.mac = [this] { return script; };
        monitor = std::make_unique<PressureMonitor>(cfg(warn_give), sam,
                                                    [this](const PressureRequest& r) { posted.push_back(r); });
        monitor->set_log_sink([this](std::string_view line) { logs.emplace_back(line); });
        t0 = std::chrono::steady_clock::now();
        UnifiedArenaEvictable::Ops aops;
        aops.give = [this](size_t want) { return arena.give(want); };
        aops.grow = [this](size_t room) { return arena.grow(room); };
        aops.mapped = [this] { return arena.mapped(); };
        ev = std::make_unique<UnifiedArenaEvictable>(std::move(aops));
        broker = std::make_unique<Broker>([this](Where w, int) -> uint64_t {
            if (w != Where::unified) return 0;
            const size_t f = pool_free();
            return f < limit_ ? f : limit_;
        });
        broker->set_log_sink([this](std::string_view line) { logs.emplace_back(line); });
        broker->add(ev.get());
        broker->add_slot(Where::unified, 0);   // (as generate.cpp)
        UnifiedGiveDrain::Ops dop;
        dop.give = [this](size_t want) { return broker->external_pressure(Where::unified, 0, want); };
        dop.regrow = [this](size_t limit) {   // generate.cpp's wiring: the Broker's room bounded by the limit
            limit_ = limit;
            broker->regrow();
            limit_ = SIZE_MAX;
        };
        dop.pct = [this] { return pct_now; };
        dop.log = [this](std::string_view line) { logs.emplace_back(line); };
        drain = std::make_unique<UnifiedGiveDrain>(std::move(dop));
    }

    // The armed regrow's figures, as generate.cpp wires them to the window's seams: the arena's given bytes,
    // the room under the cap (the pool's free), macOS's level, and an idle conversation's K/V (a pool
    // allocation the test frees when it yields).
    int level_now = 0;
    std::vector<void*> idle_kv;
    bool running_now = false;
    void arm_ops(UnifiedGiveDrain::Config c = {}, uint64_t phys = 0, bool by_answers = false) {
        UnifiedGiveDrain::Ops dop;
        dop.give = [this](size_t want) { return broker->external_pressure(Where::unified, 0, want); };
        dop.regrow = [this](size_t limit) {
            limit_ = limit;
            broker->regrow();
            limit_ = SIZE_MAX;
        };
        dop.pct = [this] { return pct_now; };
        dop.log = [this](std::string_view line) { logs.emplace_back(line); };
        dop.arena_given = [this] { return (uint64_t) arena.retired() * SLOT; };
        dop.cap_room = [] { return (uint64_t) pool_free(); };
        dop.level = [this] { return level_now; };
        dop.idle_kv = [this] { return !idle_kv.empty(); };
        dop.kv_yield = [this]() -> uint64_t {
            if (idle_kv.empty()) return 0;
            void* p = idle_kv.back();
            idle_kv.pop_back();
            gf::free_device(p);
            return 2 * M;
        };
        dop.phys = phys;
        if (by_answers) dop.running = [this] { return running_now; };
        drain = std::make_unique<UnifiedGiveDrain>(std::move(dop), c);
    }
    size_t limit_ = SIZE_MAX;

    static PressureMonitor::Config cfg(uint64_t warn_give) {
        PressureMonitor::Config c;
        c.shared_mode = true;
        c.devices = 0;   // the Mac's press is not a card-use press (mac_pressure_test's rule)
        c.mac.warn_give = warn_give;
        return c;
    }

    // generate.cpp's foreign_unified_tick's shape: the posted asks drain as one decision (run_batch: the
    // asks before the last CLEAR stale - REVIEW N3 -, the gives after it one give), then the armed regrow's
    // retry at the same quiet point
    void tick(double now_ms = 0.0) {
        std::vector<PressureRequest> reqs;
        reqs.swap(posted);
        if (drain == nullptr) return;
        if (!reqs.empty()) (void) drain->run_batch(reqs);
        (void) drain->tick(now_ms);
    }
};

}  // namespace

int main() {
    // ---- the seat's pieces: the rank, the owner, the Where filter (the table's rank, D-002) -------------
    {
        check(unified_arena_rank() == 7, "the arena stands at the compiled table's rank 7 (expert_vram_cache)");
        FakeArena arena;
        UnifiedArenaEvictable::Ops aops;
        aops.give = [&arena](size_t want) { return arena.give(want); };
        aops.mapped = [&arena] { return arena.mapped(); };
        UnifiedArenaEvictable ev(std::move(aops));
        check(ev.owner() == Owner::experts, "the arena is the experts' holder (DESIGN MU-2's row)");
        check(ev.rank() == 7, "and ranks 7");
        check(ev.releasable(Where::device, 0) == 0, "not releasable on a card");
        check(ev.releasable(Where::host_pinned, kNoDevice) == 0, "nor on the pinned host");
        // the release caps at the ask (the Broker's contract: got < want ? got : want)
        UnifiedArenaEvictable::Ops caps;
        caps.give = [](size_t) { return (size_t) 999; };   // more than the ask: the evictable still answers the ask
        UnifiedArenaEvictable ev2(std::move(caps));
        check(ev2.release(Where::unified, 0, 5, QuietPoint::decode_step_end) == 5, "the release never gives more than asked");
        check(ev2.releasable(Where::unified, 0) == 0, "a null mapped() releases nothing (the releasable is 0)");
    }

    // ---- the drain's gates, pure (no fake): the asks that are not the unified pool's ----------------------
    {
        size_t gives = 0, regrows = 0;
        UnifiedGiveDrain::Ops dop;
        dop.give = [&gives](size_t) { ++gives; return (size_t) 100; };
        dop.regrow = [&regrows](size_t) { ++regrows; };
        UnifiedGiveDrain d(std::move(dop));
        check(d.run(PressureRequest{Where::device, 0, 500, false}) == 0 && gives == 0,
              "a card's ask is not the drain's");
        check(d.run(PressureRequest{Where::host_pinned, kNoDevice, 500, true}) == 0 && gives == 0,
              "the host's ask is not the drain's");
        check(d.run(PressureRequest{Where::unified, 0, 0, false}) == 0 && regrows == 1,
              "the CLEAR is the drain's: Broker::regrow ran");
        check(d.given() == 0 && d.asks() == 0 && d.clears() == 1, "the counters follow");
    }

    // ---- warn -> give (the plan's first case): the monitor posts, the drain gives through the table --------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);   // the warn gives 3 MiB at the test's scale
        // the engine beside the arena: 8 MiB of "the rest" + an 8-slot arena; the pool is 20 MiB of cap
        void* base = nullptr;
        check(gf::malloc_device(&base, 8 * M) == gf::kSuccess, "the engine's other bytes take 8");
        seat.arena.fill(8);
        check(seat.arena.mapped() == 8 * M, "the arena is filled to 8 MiB");
        check(pool_free() == 4 * M, "the pool's free is the cap less both (20 - 8 - 8)");

        seat.script = sample(1, 18, seat.arena.mapped());   // macOS says warn at 18% available
        seat.pct_now = 18;
        seat.monitor->beat_at(at(seat.t0, 1000));
        check(seat.posted.size() == 1 && seat.posted[0].where == Where::unified && seat.posted[0].dev == 0 &&
                  seat.posted[0].want == 3 * M,
              "the warn posts the give ask on Where::unified (MU-3's table, the test's step)");
        seat.tick();
        check(seat.arena.mapped() == 5 * M && seat.arena.retired() == 3,
              "the arena gave 3 slots back (warn -> give, through the Broker's rank 7)");
        check(pool_free() == 7 * M, "the pool's free grew by what was freed");
        check(seat.drain->given() == 3 * M, "the drain counts what the arena gave");
        bool give_line = false, broker_line = false;
        for (const std::string& l : seat.logs) {
            if (l.rfind("mem.unified_give{want=3145728,freed=3145728}", 0) == 0) give_line = true;
            if (l.rfind("mem.give{from_owner=experts,", 0) == 0 && l.find("rank=7") != std::string::npos) broker_line = true;
        }
        check(give_line, "the drain's gave-back line (the Mac's acceptance reads it)");
        check(broker_line, "the Broker's one-line-per-give carries the rank (MEM-7)");

        // the counted rule: the warn lasts, the share ROSE above the last give (18 -> 23): nothing posts
        seat.script = sample(1, 23, seat.arena.mapped());
        seat.monitor->beat_at(at(seat.t0, 4000));
        check(seat.posted.empty(), "a lasting warn whose share rose gives nothing again (the counted rule)");
        seat.tick();
        check(seat.arena.mapped() == 5 * M, "and the arena stands where the give left it (no thrash)");

        // the pressure clears: normal, the share over the floor plus a step - the hold then the CLEAR
        seat.script = sample(0, 26, seat.arena.mapped());
        seat.monitor->beat_at(at(seat.t0, 5000));   // the return to normal starts the hold
        seat.monitor->beat_at(at(seat.t0, 16000));  // over the 10 s hold, the share 26% (floor 18 + the step)
        check(seat.posted.size() == 1 && seat.posted[0].want == 0, "the CLEAR posts over the hold with the room");
        seat.tick();
        check(seat.arena.mapped() == 8 * M && seat.arena.retired() == 0,
              "clear -> regrow: the arena took its slots back (Broker::regrow offered the pool's room)");
        check(pool_free() == 4 * M, "the pool is back to its shape before the warn");
        check(!seat.monitor->mac_pressed(), "the press is over");
        gf::free_device(base);
    }

    // ---- gate 1: skip when available is high (the arena HOLDS ITS FILL - the 32 GB Mac's acceptance) -------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        void* base = nullptr;
        check(gf::malloc_device(&base, 8 * M) == gf::kSuccess, "the engine's other bytes take 8");
        seat.arena.fill(8);

        // the M2 Max's stale warn: macOS says warn at 46% available (the level lags its own count -
        // the give there freed 0.00).  The monitor posts (its table does not read the share on the
        // first action); the drain's gate 1 skips it: the arena keeps its whole fill.
        seat.script = sample(1, 46, seat.arena.mapped());
        seat.pct_now = 46;
        seat.monitor->beat_at(at(seat.t0, 1000));
        check(seat.posted.size() == 1 && seat.posted[0].want == 3 * M, "the stale warn still posts (the monitor's table)");
        for (int i = 0; i < 5; ++i) {
            seat.monitor->beat_at(at(seat.t0, 3000 + i * 1000));   // the warn beats on (the 2 s window passed)
            seat.tick();
        }
        check(seat.arena.mapped() == 8 * M, "the arena holds its fill while the share stands high (gate 1)");
        check(seat.drain->skipped_high() >= 1, "the skips are counted");
        bool skip_line = false;
        for (const std::string& l : seat.logs)
            if (l.rfind("mem.unified_skip{available_pct=46", 0) == 0) skip_line = true;
        check(skip_line, "the skip says the share and the bar (once per stand)");

        // the level catches up with the memory: the share drops under the bar - the next warn gives
        // (the tick after each beat drained the queue, so this beat's ask is the one there)
        seat.script = sample(1, 20, seat.arena.mapped());
        seat.pct_now = 20;
        seat.monitor->beat_at(at(seat.t0, 9000));
        check(seat.posted.size() == 1 && seat.posted[0].want == 3 * M,
              "the warn under the bar posts again (the share fell below pct_gave)");
        seat.tick();
        check(seat.arena.mapped() == 5 * M, "and the arena answers it (the gate opened)");
        gf::free_device(base);
    }

    // ---- gate 2: a give that freed NOTHING suppresses until the CLEAR (hysteresis) --------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        void* base = nullptr;
        check(gf::malloc_device(&base, 8 * M) == gf::kSuccess, "the engine's other bytes take 8");
        seat.arena.fill(4);   // a 4-slot arena: two 3 MiB asks empty it (3 + 1 slots), the third finds nothing
        check(seat.arena.mapped() == 4 * M, "the arena is filled to 4 MiB");

        const PressureRequest g3{Where::unified, 0, 3 * M, false};
        check(seat.drain->run(g3) == 3 * M, "the first give frees 3 slots' worth");
        check(seat.drain->run(g3) == 1 * M, "the second gives the last slot (1 MiB - the arena's least)");
        check(seat.drain->run(g3) == 0 && seat.drain->suppressed(),
              "the give that freed NOTHING suppresses the drain (gate 2)");
        for (int i = 0; i < 5; ++i)
            check(seat.drain->run(g3) == 0, "the flogging stops: the suppressed asks change nothing");
        check(seat.drain->skipped_dry() == 5, "the dry skips are counted");
        check(seat.arena.mapped() == 0, "the arena stands at its least (nothing was unmaped past it)");
        bool dry_line = false;
        for (const std::string& l : seat.logs)
            if (l.rfind("mem.unified_dry{want=3145728", 0) == 0) dry_line = true;
        check(dry_line, "the dry give says so (the log names the want)");

        // the CLEAR resets the suppression and regrows
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false});
        check(!seat.drain->suppressed(), "the CLEAR resets the suppression");
        check(seat.arena.mapped() == 4 * M, "and the regrow took the slots back (the pool's room was there)");
        check(seat.drain->run(g3) == 3 * M, "the arena answers again after the clear");
        gf::free_device(base);
    }

    // ---- K/V growth beside the arena (D-019's reserve): the freed room is the K/V's, the cap holds -----------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        void* base = nullptr;
        check(gf::malloc_device(&base, 12 * M) == gf::kSuccess, "the engine's other bytes take 12");
        seat.arena.fill(8);   // 12 + 8 = 20: the pool whole
        check(pool_free() == 0, "the pool is whole at the cap");

        seat.script = sample(1, 18, seat.arena.mapped());
        seat.pct_now = 18;
        seat.monitor->beat_at(at(seat.t0, 1000));
        seat.tick();
        check(seat.arena.mapped() == 5 * M, "the warn gave 3 MiB back");

        // a growing conversation's K/V (kv_resize's alloc_lazy shape) takes the freed room from the SAME pool
        void* kv1 = nullptr;
        check(gf::malloc_device(&kv1, 2 * M) == gf::kSuccess, "the K/V grows 2 into the arena's give-back");
        check(pool_free() == 1 * M, "the pool's free is the cap's last MiB");
        void* kv2 = nullptr;
        check(gf::malloc_device(&kv2, 1 * M) == gf::kSuccess, "the K/V takes the last MiB");
        check(pool_free() == 0, "the pool is whole again - at the cap, not past it");
        void* kv3 = nullptr;
        check(gf::malloc_device(&kv3, 1) == gf::kErrorMemoryAllocation,
              "one byte past the cap refuses (D-019's reserve: the OS working set counted once, never eaten)");
        check(gf::unified_capacity() == 20 * M, "the capacity is the planner's rule's figure throughout");

        // the regrow afterwards is bounded by what is free under the cap: the room is 0, nothing revives
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false});
        check(seat.arena.mapped() == 5 * M && seat.arena.retired() == 3,
              "the regrow with no room under the cap leaves the arena given (the rest when macOS has the memory)");
        check(pool_free() == 0, "and the pool stays whole");
        gf::free_device(kv1);
        gf::free_device(kv2);
        // the K/V's bytes back: the room appears and the regrow takes it (the arena fills to the cap, D-046)
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false});
        check(seat.arena.mapped() == 8 * M && seat.arena.retired() == 0,
              "with the room back the arena regrows to its target (fill-to-cap)");
        check(pool_free() == 0, "the pool whole at the cap again");
        gf::free_device(base);
    }

    // ---- gate 1 does not veto an insisting give (a warn past macOS's lag) -------------------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arena.fill(16);
        seat.pct_now = 45;   // the share stands high
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 0, "a plain ask at 45%: gate 1 skips it");
        PressureRequest in{Where::unified, 0, 3 * M, false};
        in.insist = true;
        check(seat.drain->run(in) == 3 * M && seat.arena.mapped() == 13 * M,
              "an insisting ask (macOS held its warn past the lag) gives though the share is high");
        std::vector<PressureRequest> q = {PressureRequest{Where::unified, 0, 3 * M, false}, in};
        check(seat.drain->run_batch(q) == 6 * M, "a batch with an insisting ask gives the sum");
    }

    // ---- the regrow step, pure (unified_regrow_step: the P3 exit's fix) ----------------------------------------
    {
        UnifiedRegrowStep st = unified_regrow_step(0, 10 * M, 10 * M, 0, true);
        check(!st.kv_yield && st.grow_limit == 0, "nothing given: nothing to regrow, no K/V asked");
        st = unified_regrow_step(4 * M, 10 * M, 10 * M, 1, true);
        check(!st.kv_yield && st.grow_limit == 0, "a warn standing: the regrow waits (the give side's turn)");
        st = unified_regrow_step(4 * M, 10 * M, 0, 0, true);
        check(!st.kv_yield && st.grow_limit == 0, "the CLEAR's room spent: no regrow");
        st = unified_regrow_step(4 * M, 10 * M, 10 * M, 0, true);
        check(!st.kv_yield && st.grow_limit == 4 * M, "room under the cap: the arena takes back all it gave, no K/V asked");
        st = unified_regrow_step(4 * M, 1 * M, 10 * M, 0, true);
        check(st.kv_yield && st.grow_limit == 1 * M,
              "the cap leaves less than the arena wants and a K/V idles: the idle K/V gives first (MEM-7's ranks)");
        st = unified_regrow_step(4 * M, 1 * M, 10 * M, 0, false);
        check(!st.kv_yield && st.grow_limit == 1 * M, "no idle K/V: the arena takes what the cap leaves");
        st = unified_regrow_step(4 * M, 10 * M, 3 * M, 0, true);
        check(st.grow_limit == 3 * M, "the hysteresis's allowance bounds the regrow (macOS's keep)");
    }

    // ---- the backlog: asks queued while no quiet point came run as ONE give (the P3 exit's wear-down) -------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        void* base = nullptr;
        check(gf::malloc_device(&base, 4 * M) == gf::kSuccess, "the engine's other bytes take 4");
        seat.arena.fill(16);
        check(seat.arena.mapped() == 16 * M, "a 16-slot arena");
        seat.pct_now = 15;
        // a 100K prompt read: no quiet point for minutes, the warn lasts, the share does not rise (nothing was
        // given yet) - the monitor posts a give every 2 s; seven of them queue
        for (int i = 0; i < 7; ++i) {
            seat.script = sample(1, 15, seat.arena.mapped());
            seat.monitor->beat_at(at(seat.t0, 1000 + i * 2500));
        }
        check(seat.posted.size() == 7, "seven gives queued behind the prompt read");
        seat.tick();
        check(seat.arena.mapped() == 13 * M && seat.drain->asks() == 1,
              "the read's end runs ONE give of the need, not of the repeats' sum (7 asks against one pool figure: "
              "3 MiB, the arena 16 -> 13; round 3: the 21 x 1.5 GB sum took the live arena to 3.07 GB)");
        check(seat.drain->coalesced() == 6, "the six others were folded into it");
        bool line = false;
        for (const std::string& l : seat.logs)
            if (l.rfind("mem.unified_coalesce{asks=7,needs=1,want=3145728", 0) == 0) line = true;
        check(line, "the coalesce says how many asks it folded and how many needs they were");

        // a CLEAR then gives queued after it: the gives are the news - one give, no regrow
        std::vector<PressureRequest> q = {PressureRequest{Where::unified, 0, 3 * M, false},
                                          PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M},
                                          PressureRequest{Where::unified, 0, 3 * M, false},
                                          PressureRequest{Where::unified, 0, 3 * M, false}};
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        check(seat.arena.mapped() == 16 * M, "the CLEAR regrows the arena the sum emptied");
        const size_t before = seat.arena.mapped();
        check(seat.drain->run_batch(q) == before - seat.arena.mapped() && before - seat.arena.mapped() <= 6 * M &&
                  before > seat.arena.mapped(),
              "asks before the last CLEAR are stale; the two after it run as one give of their 6 MiB");
        check(seat.arena.mapped() == 10 * M, "the arena gave the sum: 16 -> 10");
        check(!seat.drain->armed(), "and no regrow is armed (the pressure came back after the clear)");
        // a batch whose last word is the CLEAR regrows
        q = {PressureRequest{Where::unified, 0, 3 * M, false},
             PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M}};
        (void) seat.drain->run_batch(q);
        check(seat.arena.mapped() == 16 * M, "a batch that ends in the CLEAR regrows (the bare drain: one attempt)");
        // a card's / the host's asks in the batch are not the drain's
        q = {PressureRequest{Where::device, 0, 3 * M, false}, PressureRequest{Where::host_pinned, kNoDevice, 3 * M, true}};
        check(seat.drain->run_batch(q) == 0 && seat.arena.mapped() == 16 * M, "other pools' asks change nothing");
        gf::free_device(base);
    }

    // ---- distinct needs (asks against different pool figures) do add up; a critical's bigger ask is the need
    {
        gf::configure(mac_shape());
        PressureRequest a{Where::unified, 0, 2 * M, false}, b = a, c = a;
        a.seen = 100;
        b.seen = 100;
        b.want = 5 * M;   // the same need, judged bigger (a critical's half of the pool)
        c.seen = 90;      // a need the monitor saw after the pool moved
        Seat s2(3 * M);
        s2.arena.fill(16);
        s2.pct_now = 15;
        std::vector<PressureRequest> v = {a, b, c};
        const size_t got = s2.drain->run_batch(v);
        check(got == 7 * M && s2.arena.mapped() == 9 * M,
              "repeats take their largest ask (5), distinct needs add (5 + 2 = 7)");
    }

    // ---- the armed regrow: retried until the arena is back (the P3 exit's one-shot regrow) ----------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops();
        void* base = nullptr;
        check(gf::malloc_device(&base, 8 * M) == gf::kSuccess, "the engine's other bytes take 8");
        seat.arena.fill(12);   // 8 + 12 = 20: whole at the cap
        seat.pct_now = 15;
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 3 * M, "a warn gave 3 slots");
        // the conversation being answered grows its K/V into the freed room (the arena gave way for it)
        void* kv = nullptr;
        check(gf::malloc_device(&kv, 3 * M) == gf::kSuccess, "the live K/V takes the 3 MiB");
        check(pool_free() == 0, "the pool is whole again");
        // the CLEAR comes with a room of 40 MiB of hysteresis; the cap leaves nothing now: armed, nothing grows
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        check(seat.drain->armed() && seat.arena.retired() == 3, "the CLEAR arms the regrow; no room under the cap yet");
        seat.tick(1000);
        check(seat.arena.retired() == 3, "the retry waits its pace (5 s)");
        // the conversation ends and nobody idles long enough yet: the K/V is dropped by its owner (a slot that
        // took another, shorter conversation) - the room is back
        gf::free_device(kv);
        seat.tick(4000);
        check(seat.arena.retired() == 3, "still inside the pace: nothing");
        seat.tick(5100);
        check(seat.arena.retired() == 0 && seat.arena.mapped() == 12 * M,
              "the retry finds the room: the arena is back at its size (no new CLEAR was needed)");
        check(!seat.drain->armed(), "the regrow is done and disarms");
        bool grew = false, done = false;
        for (const std::string& l : seat.logs) {
            if (l.rfind("mem.unified_regrow{grew=3145728", 0) == 0) grew = true;
            if (l.rfind("mem.unified_regrow_done{", 0) == 0) done = true;
        }
        check(grew && done, "the regrow says what it grew and that it is done");
        gf::free_device(base);
    }

    // ---- between two chunks of a prompt read: gives and regrows, no idle conversation saved for it --------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops();
        void* base = nullptr;
        check(gf::malloc_device(&base, 6 * M) == gf::kSuccess, "the engine's other bytes take 6");
        seat.arena.fill(14);
        seat.pct_now = 15;
        seat.drain->set_mid_read(true);
        check(seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false}) == 6 * M, "mid-read: the arena gives");
        void* idle = nullptr;
        void* live = nullptr;
        check(gf::malloc_device(&idle, 4 * M) == gf::kSuccess, "an idle conversation's K/V (4 MiB)");
        check(gf::malloc_device(&live, 1 * M) == gf::kSuccess, "1 MiB held, 1 MiB free");
        seat.idle_kv.push_back(idle);
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        check(seat.drain->kv_yields() == 0 && seat.idle_kv.size() == 1, "mid-read: the idle K/V is left alone");
        check(seat.arena.retired() == 5 && seat.drain->armed(), "the arena took the free room and the regrow stays armed");
        seat.drain->set_mid_read(false);
        seat.tick(5100);
        check(seat.drain->kv_yields() == 1 && seat.arena.retired() == 1, "the read over: the idle K/V gives, the arena regrows");
        gf::free_device(live);
        gf::free_device(base);
    }

    // ---- the between-chunk gap's own switch (SAGUARO_METAL_CHUNK_GAP): unset = no gap, set = gap ---------------
    {
        check(!chunk_gap_on(nullptr), "the gap's switch: unset - no gap");
        check(!chunk_gap_on(""), "the gap's switch: empty - no gap");
        check(!chunk_gap_on("0"), "the gap's switch: 0 - no gap");
        check(chunk_gap_on("1"), "the gap's switch: 1 - the gap");
        check(chunk_gap_on("2"), "the gap's switch: any nonzero is on");
    }

    // ---- the idle K/V gives back so the arena regrows (the P3 exit's held slots) --------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops();
        void* base = nullptr;
        check(gf::malloc_device(&base, 6 * M) == gf::kSuccess, "the engine's other bytes take 6");
        seat.arena.fill(14);   // 6 + 14 = 20
        seat.pct_now = 15;
        check(seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false}) == 6 * M, "two warns' worth given (6 slots)");
        // two conversations' K/V took the room (2 MiB each) and their turns ended; one more MiB is the live rest
        for (int i = 0; i < 2; ++i) {
            void* p = nullptr;
            check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "an idle conversation's K/V (2 MiB)");
            seat.idle_kv.push_back(p);
        }
        void* live = nullptr;
        check(gf::malloc_device(&live, 2 * M) == gf::kSuccess, "the rest of the room (2 MiB) is held");
        check(pool_free() == 0, "the cap is whole");
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        check(seat.drain->kv_yields() == 1 && seat.idle_kv.size() == 1, "the CLEAR's first look: one idle K/V gave back");
        check(seat.arena.retired() == 4, "and the arena took its room (2 slots)");
        seat.tick(5100);
        check(seat.drain->kv_yields() == 2 && seat.idle_kv.empty() && seat.arena.retired() == 2,
              "the next retry: the second idle K/V, two more slots");
        // a warn while the regrow is armed: the regrow stands down, the next look waits for the clear
        seat.level_now = 1;
        seat.tick(10200);
        check(seat.arena.retired() == 2 && seat.drain->armed(), "macOS not normal: the regrow waits, still armed");
        seat.level_now = 0;
        gf::free_device(live);
        seat.tick(15300);
        check(seat.arena.retired() == 0 && !seat.drain->armed(), "normal again with room: the arena is whole");
        // a give disarms an armed regrow
        seat.tick(60000);   // (long after the last step: a warn at once would be the regrow's own, and the next step wait)
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 3 * M, "a warn gives again");
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        // (the pool has the room: the CLEAR's first look took it all)
        check(seat.arena.retired() == 0 && !seat.drain->armed(), "the CLEAR's first look is enough when the room is there");
        seat.tick(90000);
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 3 * M, "warn");
        void* hog = nullptr;
        check(gf::malloc_device(&hog, 3 * M) == gf::kSuccess, "something takes the room");
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        check(seat.drain->armed(), "armed with no room");
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 3 * M && !seat.drain->armed(),
              "a new give disarms the regrow");
        gf::free_device(hog);
        gf::free_device(base);
    }

    // ---- the CLEAR's allowance bounds the regrow (the hysteresis: macOS's keep) ------------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops();
        void* base = nullptr;
        check(gf::malloc_device(&base, 8 * M) == gf::kSuccess, "the engine's other bytes take 8");
        seat.arena.fill(12);
        seat.pct_now = 15;
        check(seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false}) == 6 * M, "6 slots given");
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 2 * M});
        check(seat.arena.retired() == 4 && seat.drain->armed(), "the regrow took the 2 MiB the CLEAR allowed, then waits armed");
        bool spent = false;
        for (const std::string& l : seat.logs)
            if (l.find("the CLEAR's room is spent") != std::string::npos) spent = true;
        check(spent, "and says the room is spent");
        seat.tick(5100);
        check(seat.arena.retired() == 4, "the share below gate 1's bar: still waiting");
        seat.pct_now = 45;   // the drop: macOS has plenty again
        seat.tick(10200);
        check(seat.arena.retired() == 0 && !seat.drain->armed(), "the share at the bar: the regrow goes on to the arena's size");
        gf::free_device(base);
    }

    // ---- the regrow in steps; a wait after the share fell, or after a warn that answers our own step ------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M);   // (a slot is 1.6 points of the share)
        seat.arena.fill(12);
        const PressureRequest warn{Where::unified, 0, 6 * M, false}, clear{Where::unified, 0, 0, false, HostCause::none, 40 * M};
        seat.pct_now = 15;
        check(seat.drain->run(warn) == 6 * M, "a warn gave 6 slots");
        seat.pct_now = 70;
        seat.tick(100000);
        seat.drain->run(clear);
        check(seat.arena.retired() == 5 && seat.drain->armed(), "the CLEAR regrows one step, not all six");
        seat.tick(101000);
        check(seat.arena.retired() == 5, "the next step waits its pace");
        seat.pct_now = 68;   // the step's own share: no sign
        seat.tick(105000);
        check(seat.arena.retired() == 4, "the share fell by the step alone: the next step");
        seat.level_now = 1;
        seat.tick(110000);
        check(seat.arena.retired() == 4, "a level above normal between two steps: no step");
        seat.level_now = 0;
        seat.pct_now = 40;   // 28 points for a step of 1.6
        seat.tick(115000);
        check(seat.arena.retired() == 4, "the share fell by more than the step: the first sign stops the regrow");
        seat.tick(130000);
        check(seat.arena.retired() == 4, "and it waits");
        seat.tick(135100);
        check(seat.arena.retired() == 3, "after the wait it goes on by itself");
        // macOS warns 2 s after that step: our own doing
        seat.tick(137000);
        check(seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false}) == 0 && seat.drain->own_warns() == 1 &&
                  seat.drain->wait_ms() == 20000.0, "a warn right after a step is the step's: the wait begins (gate 1 skips the give)");
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false});
        check(seat.drain->own_warns() == 1, "the same warn's next ask is not counted again");
        seat.drain->run(clear);
        check(seat.arena.retired() == 3 && seat.drain->armed(), "the CLEAR arms, the step waits");
        seat.tick(156000);
        check(seat.arena.retired() == 3, "still inside the wait");
        seat.tick(162100);
        check(seat.arena.retired() == 2, "the wait over: the next step");
        seat.tick(163000);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false});
        check(seat.drain->own_warns() == 2 && seat.drain->wait_ms() == 40000.0, "a second warn of our own: twice the wait");
        seat.drain->run(clear);
        for (int i = 0; i < 20; ++i) seat.tick(163000 + i * 5100);
        check(seat.arena.retired() == 0 && !seat.drain->armed(), "with macOS quiet the arena is back at its full size, always");
        // a warn long after the last step is somebody else's
        seat.tick(400000);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 3 * M, false});
        check(seat.drain->own_warns() == 2 && seat.drain->wait_ms() == 0.0, "a later warn is not ours: the waits start over");
        // the longest wait is bounded
        for (int i = 0; i < 12; ++i) {
            const double t = 1e6 + i * 1e6;
            seat.pct_now = 15;
            seat.tick(t);
            (void) seat.drain->run(PressureRequest{Where::unified, 0, 1 * M, false});
            seat.pct_now = 70;
            seat.drain->run(clear);
            seat.tick(t + 900000);
            (void) seat.drain->run(PressureRequest{Where::unified, 0, 1 * M, false});
        }
        check(seat.drain->wait_ms() <= 160000.0, "a wait is never longer than its bound");
    }

    // ---- the quick pace: while a step leaves a quarter of the RAM available, the next look comes sooner ----------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);   // (a slot is 1.6 points of the share)
        seat.running_now = true;
        seat.tick(90000);          // (an answer runs since 10 s: settled)
        seat.arena.fill(12);
        const PressureRequest warn{Where::unified, 0, 6 * M, false}, clear{Where::unified, 0, 0, false, HostCause::none, 40 * M};
        seat.pct_now = 15;
        check(seat.drain->run(warn) == 6 * M, "a warn gave 6 slots");
        seat.pct_now = 30;
        seat.tick(100000);
        seat.drain->run(clear);
        check(seat.arena.retired() == 5, "one step at the CLEAR");
        seat.tick(101000);
        check(seat.arena.retired() == 5, "not before the quick pace");
        seat.pct_now = 28;
        seat.tick(101600);
        check(seat.arena.retired() == 4, "28 %, 26.4 after the step: the next step after 1.5 s");
        seat.pct_now = 26;   // 24.4 after the step: below the bar
        seat.tick(103200);
        check(seat.arena.retired() == 3, "this look still came at the quick pace");
        seat.tick(105000);
        check(seat.arena.retired() == 3, "from there on the usual pace");
        seat.tick(108300);
        check(seat.arena.retired() == 2, "5 s after it: the next step");
        // a warn of our own ends the quick pace, whatever the share
        seat.tick(109000);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 1 * M, false});
        check(seat.drain->own_warns() == 1, "the warn is the step's");
        const auto left = seat.arena.retired();
        seat.pct_now = 60;
        seat.drain->run(clear);
        seat.tick(129100);
        check(seat.arena.retired() == left - 1, "after the wait one step");
        seat.tick(131000);
        check(seat.arena.retired() == left - 1, "and no quick pace after a warn of our own");
    }

    // ---- no step while no answer runs (macOS holds the arena only while the GPU works) ----------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);
        seat.arena.fill(12);
        const PressureRequest clear{Where::unified, 0, 0, false, HostCause::none, 2 * M};
        seat.running_now = true;
        seat.pct_now = 15;
        seat.tick(90000);
        seat.tick(95000);
        check(seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false}) == 6 * M, "a warn during an answer at 15%: 6 slots");
        void* idle = nullptr;
        check(gf::malloc_device(&idle, 2 * M) == gf::kSuccess, "an idle conversation's K/V");
        seat.idle_kv.push_back(idle);
        seat.running_now = false;
        seat.pct_now = 75;   // (what macOS says 2 s after the answer: mostly the arena itself)
        seat.tick(100000);
        seat.drain->run(clear);
        for (int i = 1; i <= 120; ++i) seat.tick(100000 + i * 1000);
        check(seat.arena.retired() == 6 && seat.drain->armed(), "two idle minutes at 75%: not one step, still armed");
        check(seat.drain->kv_yields() == 0 && seat.idle_kv.size() == 1, "and no K/V was asked for it");
        // the next answer: the share is the idle one for a moment, then macOS warns - at a share that is just the usual one
        seat.running_now = true;
        seat.tick(215000);
        check(seat.arena.retired() == 6, "an answer just began: no step yet, whatever the share");
        seat.pct_now = 24;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 1 * M, false});
        const size_t given = seat.arena.retired();
        check(seat.drain->own_warns() == 0, "a warn in the first seconds of an answer is not a step's");
        seat.drain->run(clear);
        seat.running_now = false;
        seat.tick(217000);
        seat.running_now = true;   // (a short gap between two answers does not start it over)
        seat.pct_now = 25;
        seat.tick(219000);
        check(seat.arena.retired() == given, "still settling");
        seat.tick(221000);
        check(seat.arena.retired() == given - 1, "settled: one step, and the first seconds' warn at 24% did not bar it");
        seat.tick(222000);
        check(seat.arena.retired() == given - 1, "the next one at the pace");
        for (int i = 1; i <= 3; ++i) seat.tick(221000 + i * 5000);
        check(seat.arena.retired() == 3, "and on, past the 2 MiB the idle CLEAR allowed (its share was not real)");
        seat.pct_now = 18;   // one more step (1.6 points) would end 1.4 above the warn's 15
        seat.tick(241000);
        seat.tick(246000);
        check(seat.arena.retired() == 3 && seat.drain->armed(), "a step to where macOS last asked is not taken: the arena stays smaller");
        seat.pct_now = 25;
        seat.tick(251000);
        check(seat.arena.retired() == 2, "with room again it goes on");
        seat.pct_now = 18;
        seat.tick(260000);
        check(seat.arena.retired() == 2, "short again");
        for (int i = 0; i < 4; ++i) seat.tick(401000 + i * 5000);
        check(seat.arena.retired() == 0 && !seat.drain->armed(), "the warn's share is forgotten after 5 minutes: full size");
        for (void* p : seat.idle_kv) gf::free_device(p);
        seat.idle_kv.clear();
    }

    // ---- a warn that lasts asks the idle conversations' K/V, one at a time -------------------------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops({}, 64 * M, true);
        seat.arena.fill(12);
        for (int i = 0; i < 2; ++i) {
            void* p = nullptr;
            check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "an idle conversation's K/V");
            seat.idle_kv.push_back(p);
        }
        auto run = [&](double from, double to) { for (double t = from; t <= to; t += 1000) seat.tick(t); };
        seat.running_now = true;
        seat.level_now = 1;
        seat.pct_now = 21;
        run(0, 200000);
        check(seat.drain->kv_yields() == 0, "the arena has its size: a warn is not the K/V's matter");
        seat.level_now = 0;
        run(201000, 201000);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});
        check(seat.arena.retired() == 6, "the arena gave");
        seat.level_now = 1;
        run(202000, 261000);
        check(seat.drain->kv_yields() == 0, "59 s of warn: not yet");
        seat.level_now = 0;
        run(262000, 262000);
        seat.level_now = 1;
        run(263000, 322000);
        check(seat.drain->kv_yields() == 0, "it ended in between: the minute starts over");
        seat.drain->set_mid_read(true);
        run(323000, 330000);
        check(seat.drain->kv_yields() == 0, "between two chunks of a read: left alone");
        seat.drain->set_mid_read(false);
        run(331000, 331000);
        check(seat.drain->kv_yields() == 1 && seat.idle_kv.size() == 1, "a minute of warn: one gives");
        run(332000, 350000);
        check(seat.drain->kv_yields() == 1, "then a look whether that was enough");
        run(351000, 351000);
        check(seat.drain->kv_yields() == 2 && seat.idle_kv.empty(), "the warn still stands: the next one");
        check(seat.arena.retired() == 6, "no regrow under the warn");
        run(352000, 400000);
        check(seat.drain->kv_yields() == 2, "nothing left to ask");
        seat.level_now = 0;
        seat.pct_now = 34;
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 2 * M});
        run(401000, 460000);
        check(seat.arena.retired() == 0, "the warn is over: the arena is back at its size");
    }
    // ---- a warn that giving does not end (another program's): the waits double, and conversations that come back are not
    // put away again and again --------------------------------------------------------------------------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops({}, 64 * M, true);
        seat.arena.fill(12);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});
        seat.running_now = true;
        seat.pct_now = 21;
        std::vector<double> gave;
        auto run = [&](double from, double to) {
            for (double t = from; t <= to; t += 1000) {
                if (seat.idle_kv.empty()) {   // it is back at once
                    void* p = nullptr;
                    check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "a conversation came back");
                    seat.idle_kv.push_back(p);
                }
                const auto n = seat.drain->kv_yields();
                seat.tick(t);
                if (seat.drain->kv_yields() != n) gave.push_back(t);
            }
        };
        seat.level_now = 1;
        run(0, 700000);
        check(gave == std::vector<double>({60000, 80000, 120000, 200000, 360000, 520000, 680000}),
              "20, 40, 80, then every 160 s");
        gave.clear();
        seat.level_now = 0;
        run(701000, 710000);
        seat.level_now = 1;
        run(711000, 880000);
        check(gave == std::vector<double>({871000}), "it ended for a moment and is back: the long wait stays");
        gave.clear();
        seat.level_now = 0;
        run(881000, 1190000);
        seat.level_now = 1;
        run(1191000, 1280000);
        check(gave == std::vector<double>({1251000, 1271000}), "five minutes without a warn: the waits start over");
        for (void* p : seat.idle_kv) gf::free_device(p);
        seat.idle_kv.clear();
    }
    // ---- the size that brought a warn is forgotten once an idle K/V gave: it was the size beside that K/V ----------------
    // (M2 Max 32 GB, 12-25: a step at 30 % free, the warn 0.6 s later; the K/V gave, 29 % free, and no step for 5 minutes)
    // (or once a slot's K/V shrank to a shorter conversation that took it: kv_gave)
    for (const int how : {0, 1, 2}) {
        const bool kv = how == 1;
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);
        seat.arena.fill(12);
        const PressureRequest clear{Where::unified, 0, 0, false, HostCause::none, 40 * M};
        if (kv) {
            void* p = nullptr;
            check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "an idle conversation's K/V");
            seat.idle_kv.push_back(p);
        }
        auto run = [&](double from, double to) { for (double t = from; t <= to; t += 1000) seat.tick(t); };
        seat.running_now = true;
        seat.pct_now = 15;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});
        run(0, 6000);
        seat.pct_now = 30;
        seat.drain->run(clear);
        check(seat.arena.retired() == 5, "one step");
        seat.level_now = 1;
        seat.pct_now = 20;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 1 * M, false});
        check(seat.drain->own_warns() == 1 && seat.arena.retired() == 6, "it brings the warn at once, and is given back");
        run(7000, 67000);
        check(seat.drain->kv_yields() == (kv ? 1u : 0u), "a minute of warn: the idle K/V, if there is one");
        seat.level_now = 0;
        seat.pct_now = 29;
        if (how == 2) seat.drain->kv_gave();
        seat.drain->run(clear);
        run(68000, 130000);
        check(how > 0 ? seat.arena.retired() == 0 : seat.arena.retired() == 6,
              how > 0 ? "it gave: the arena goes on past that size" : "nothing gave: the arena stays below that size");
    }

    // ---- no warn, but the free share holds the regrow back: the idle K/V gives as under a warn, and the arena goes on ----
    for (const bool room : {false, true}) {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops({}, 64 * M, true);
        seat.arena.fill(12);
        void* p = nullptr;
        check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "an idle conversation's K/V");
        seat.idle_kv.push_back(p);
        auto run = [&](double from, double to) { for (double t = from; t <= to; t += 1000) seat.tick(t); };
        seat.running_now = true;
        seat.pct_now = 22;
        run(0, 6000);
        seat.level_now = 1;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});   // macOS last asked at 22 %
        run(7000, 30000);
        seat.level_now = 0;
        if (room) seat.pct_now = 60;
        seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 2 * M});
        run(31000, 66000);
        if (room) {
            check(seat.arena.retired() == 0 && seat.drain->kv_yields() == 0, "room enough: the arena is back, the idle K/V stays");
        } else {
            check(seat.arena.retired() == 6 && seat.drain->kv_yields() == 0, "held at the warn's share: no step, not yet a minute");
            run(67000, 67000);
            check(seat.drain->kv_yields() == 1 && seat.idle_kv.empty(), "a minute short, the warn's time included: the idle K/V gives");
            seat.pct_now = 34;
            run(68000, 130000);
            check(seat.arena.retired() == 0, "its room lets the arena go on, to its size");
        }
        for (void* q : seat.idle_kv) gf::free_device(q);
        seat.idle_kv.clear();
    }
    for (const int level : {1, 2}) {   // nobody answers beside it, or macOS is critical: not this rule's
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.arm_ops({}, 64 * M, true);
        seat.arena.fill(12);
        void* p = nullptr;
        check(gf::malloc_device(&p, 2 * M) == gf::kSuccess, "an idle conversation's K/V");
        seat.idle_kv.push_back(p);
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});
        seat.running_now = level == 2;
        seat.level_now = level;
        seat.pct_now = 21;
        for (double t = 0; t <= 300000; t += 1000) seat.tick(t);
        check(seat.drain->kv_yields() == 0 && seat.idle_kv.size() == 1,
              level == 1 ? "no answer beside it: a single user's chat stays" : "critical: the engine's own give-way");
        gf::free_device(p);
        seat.idle_kv.clear();
    }

    // ---- a read took the arena's memory (past the broker), macOS never asked: the regrow still comes --------------------
    // (M2 Max 32 GB, 12-26: 4 GB given to two 100K reads, the CLEAR of a stale ask, 31 % free, and no step for 13 minutes)
    for (const bool clear : {true, false}) {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);
        seat.arena.fill(12);
        check(seat.arena.give(4 * M) == 4 * M && seat.arena.retired() == 4, "the read's room, not through the broker");
        if (clear) seat.drain->run(PressureRequest{Where::unified, 0, 0, false, HostCause::none, 40 * M});
        seat.running_now = true;
        seat.pct_now = 31;
        seat.level_now = 1;
        if (!clear) {
            for (double t = 0; t <= 20000; t += 1000) seat.tick(t);
            check(seat.arena.retired() == 4 && !seat.drain->armed(), "while macOS warns nothing starts");
        }
        seat.level_now = 0;
        for (double t = 21000; t <= 61000; t += 1000) seat.tick(t);
        check(seat.arena.retired() == 0, clear ? "after a CLEAR alone: back to its size" : "without a CLEAR: back to its size");
        // macOS asks: the regrow waits for the CLEAR as before
        seat.pct_now = 20;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 2 * M, false});
        seat.pct_now = 31;
        const size_t gone = seat.arena.retired();
        for (double t = 62000; t <= 90000; t += 1000) seat.tick(t);
        check(gone > 0 && seat.arena.retired() == gone && !seat.drain->armed(), "asked, no CLEAR yet: no step");
    }

    // ---- the no-CLEAR start waits for the share as well as the level (the level lags the count: gate 1) -----------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);
        seat.arena.fill(12);
        check(seat.arena.give(4 * M) == 4 * M && seat.arena.retired() == 4, "the read's room, not through the broker");
        seat.running_now = true;
        seat.level_now = 0;   // normal, but the share is still the warn's: 20%
        seat.pct_now = 20;
        for (double t = 0; t <= 20000; t += 1000) seat.tick(t);
        check(seat.arena.retired() == 4 && !seat.drain->armed(),
              "level normal at 20% available: no start, the share is below gate 1's bar");
        seat.pct_now = 31;
        for (double t = 21000; t <= 61000; t += 1000) seat.tick(t);
        check(seat.arena.retired() == 0, "the share at the bar: the regrow starts without a CLEAR");
    }

    // ---- the size at which a step of our own made macOS warn is remembered -----------------------------------------
    for (const bool freed : {false, true}) {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        UnifiedGiveDrain::Config c;
        c.step_bytes = 1 * M;
        seat.arm_ops(c, 64 * M, true);
        seat.arena.fill(12);
        const PressureRequest clear{Where::unified, 0, 0, false, HostCause::none, 40 * M};
        seat.running_now = true;
        seat.pct_now = 15;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 6 * M, false});   // (not settled: no share remembered)
        seat.pct_now = 25;
        seat.tick(100000);
        seat.drain->run(clear);
        seat.tick(106000);
        seat.tick(111100);
        check(seat.arena.retired() == 4, "two steps while an answer runs");
        seat.tick(113000);
        seat.pct_now = 15;
        (void) seat.drain->run(PressureRequest{Where::unified, 0, 2 * M, false});
        check(seat.drain->own_warns() == 1 && seat.arena.retired() == 6, "macOS warns 2 s after the second: it gives two slots");
        seat.pct_now = 26;
        seat.drain->run(clear);
        double t = 113000;
        for (int i = 0; i < 40; ++i) seat.tick(t += 5100);
        check(seat.arena.retired() == 5 && seat.drain->armed(), "one step back, then it stays a step below that size");
        t = 113000 + 400000;   // the warn's share (5 minutes) is forgotten, the size is not
        for (int i = 0; i < 10; ++i) seat.tick(t += 5100);
        check(seat.arena.retired() == 5, "also when the warn's share is forgotten");
        if (freed) {
            seat.pct_now = 45;
            for (int i = 0; i < 10; ++i) seat.tick(t += 5100);
            check(seat.arena.retired() == 0 && !seat.drain->armed(), "much more memory free: back to its full size");
        } else {
            t = 113000 + 1801000;
            for (int i = 0; i < 10; ++i) seat.tick(t += 5100);
            check(seat.arena.retired() == 0 && !seat.drain->armed(), "half an hour later it is tried again: full size");
        }
    }

    // ---- the monitor's CLEAR carries the hysteresis room (PressureRequest::room) ---------------------------
    {
        gf::configure(mac_shape());
        Seat seat(3 * M);
        seat.script = sample(1, 18, 8 * M);
        seat.monitor->beat_at(at(seat.t0, 1000));
        seat.posted.clear();
        seat.script = sample(0, 30, 8 * M);
        seat.monitor->beat_at(at(seat.t0, 2000));
        seat.monitor->beat_at(at(seat.t0, 13000));
        // room = (30 - 18)% of 64 MiB less the 3 MiB step
        const size_t want_room = (size_t) ((30.0 - 18.0) / 100.0 * (double) (64 * M) - (double) (3 * M));
        check(seat.posted.size() == 1 && seat.posted[0].want == 0 && seat.posted[0].room == want_room,
              "the CLEAR posts the hysteresis's room with it");
    }

    // ---- nothing in dedicated mode (MEM-11: the unified slot posts nothing whatever the sampler says) --------
    {
        gf::configure(mac_shape());
        PressureMonitor::Config cfg = Seat::cfg(3 * M);
        cfg.shared_mode = false;
        MacUseFigures s = sample(2, 5, 8 * M);   // critical
        PressureMonitor::Samplers sam;
        sam.mac = [&s] { return s; };
        std::vector<PressureRequest> posted;
        PressureMonitor mon(cfg, sam, [&](const PressureRequest& r) { posted.push_back(r); });
        mon.beat_at(std::chrono::steady_clock::now());
        check(posted.empty(), "dedicated mode posts nothing - the unified give-back is off (MEM-11)");
    }

    // ---- DESIGN-metal-unify 4's case 1: two conversations; one grows to 100K and ends - the arena ----
    // is back at its target after ONE regrow, the bytes checked in the fake Ledger (MEM-14: the
    // arena gives way to K/V and regrows when the bytes return; MEM-6: the K/V is charged once, to
    // the conversation; the regrow's K/V-first-then-experts order is D-008's, broker_test's and
    // scenario 9's).  The case's 100K tokens stand in as the pool bytes they hold at the test's
    // scale; the real Ledger (the mem:: backend over the fake's one pool, gpu_fake_unified_test's
    // seat) is where the conversation K/V is charged and checked.
    {
        gf::configure(mac_shape());
        give_order_reset();
        std::unique_ptr<Backend> backend(make_cuda_backend());
        Ledger led(*backend);

        // conv 2 (the runner) holds its K/V in the Ledger; the arena stands at its 8-slot target:
        // 8 + 8 = 16 of the 20 MiB cap, 4 free
        Tag t2;
        t2.owner = Owner::kv;
        t2.conv = 2;
        t2.dev = 0;
        Block kv2;
        check(led.alloc(Where::unified, 0, 8 * M, t2, &kv2), "the runner's K/V commits to the Ledger");
        FakeArena arena;
        arena.fill(8);
        check(arena.mapped() == 8 * M && pool_free() == 4 * M, "the arena at its target, 4 MiB free");

        UnifiedArenaEvictable::Ops aops;
        aops.give = [&arena](size_t want) {
            const size_t got = arena.give(want);
            if (got > 0) give_order().push_back(Owner::experts);
            return got;
        };
        aops.grow = [&arena](size_t room) { arena.grow(room); };
        aops.mapped = [&arena] { return arena.mapped(); };
        UnifiedArenaEvictable evict(std::move(aops));
        Broker broker([](Where w, int) -> uint64_t { return w == Where::unified ? pool_free() : 0; });
        std::vector<std::string> broker_lines;
        broker.set_log_sink([&](std::string_view line) { broker_lines.emplace_back(line); });
        broker.add(&evict);

        // conv 1 (the grower) arrives: its first 4 MiB commit from the pool's free (0 left)
        Tag t1;
        t1.owner = Owner::kv;
        t1.conv = 1;
        t1.dev = 0;
        Block kv1;
        Block kv1b;
        check(led.alloc(Where::unified, 0, 4 * M, t1, &kv1), "the grower's first 4 commit from the free");
        check(pool_free() == 0, "the pool is whole at the cap");

        // its growth to 8 MiB: the claim asks the broker, free is 0, the table walks to the arena's
        // rank 7 - the arena gives way to K/V (MEM-14, MEM-7 (7)), one log line for the give
        const GrowResult g = broker.grow(1, Where::unified, 0, 4 * M);
        check(g.outcome == GrowOutcome::granted && g.granted == 4 * M && g.short_by == 0,
              "the growth is granted through the table (never refused, MEM-5)");
        check(arena.retired() == 4 && arena.mapped() == 4 * M, "the arena gave 4 slots back at rank 7");
        bool rank7_line = false;
        for (const std::string& l : broker_lines)
            if (l.rfind("mem.give{from_owner=experts,", 0) == 0 && l.find("rank=7") != std::string::npos)
                rank7_line = true;
        check(rank7_line, "the give is logged with the arena's rank (MEM-7: one line per give)");
        check(led.alloc(Where::unified, 0, 4 * M, t1, &kv1b), "the grown 4 commit into the arena's give-back");
        check(pool_free() == 0, "the pool is whole again at the cap (20 = 8 + 8 + 4)");

        // the grower ENDS: the claim leaves with the row and the K/V is freed - the bytes return to
        // the pool (MEM-6: charged once, to the conversation; the Ledger's figure follows)
        led.free_block(kv1);
        led.free_block(kv1b);
        check(led.bytes(Owner::kv, Where::unified, 0) == 8 * M, "the Ledger holds the runner's K/V only");
        check(led.backed(Where::unified, 0) == 8 * M, "the backed figure follows");
        check(pool_free() == 8 * M, "the grower's 8 MiB are back in the pool");

        // ONE regrow (the bytes-returning event the step loop runs - DESIGN 4's "regrow, which fixes
        // the live bug"): the arena is back at its target, the bytes checked in the fake Ledger
        broker.regrow();
        check(arena.mapped() == 8 * M && arena.retired() == 0,
              "the arena is back at its target after ONE regrow (MEM-14's regrow)");
        check(pool_free() == 4 * M && gf::unified_used_bytes() == 16 * M,
              "the pool is back to its shape before the grower (the one pool counted once, CTX-3)");
        check(led.bytes(Owner::kv, Where::unified, 0) == 8 * M,
              "and the Ledger's conversation rows are unchanged by the regrow (the arena's bytes are the experts')");

        led.free_block(kv2);
    }

    // ---- DESIGN-metal-unify 4's case 2: an idle conversation's 262K K/V parks BEFORE the arena ----
    // gives (MEM-7's unified wording, D-045: on one pool "move to RAM" frees nothing, so ranks 3/6
    // park to disk - save if not clean, then free the parts, LIFE-11's half - and the order is
    // unchanged: the idle conversation (3) gives before the arena (7)).  The case's 262K cells stand
    // in as the 6 pool MiB their K/V held at the test's scale.
    {
        gf::configure(mac_shape());
        give_order_reset();

        // the idle conversation's K/V: 6 parts in the one pool (its VRAM share; on unified the park
        // frees them from the pool - moving to RAM would free nothing, D-045)
        std::vector<void*> parts;
        for (int i = 0; i < 6; ++i) {
            void* p = nullptr;
            check(gf::malloc_device(&p, SLOT) == gf::kSuccess, "the idle conversation's K/V parts commit");
            parts.push_back(p);
        }
        IdleConvEvictable idle(std::move(parts));
        check(idle.rank() == 3 && table_rank("idle_vram_old") == 3,
              "the idle holder stands at the compiled table's rank 3 (D-002: read, never retyped)");

        FakeArena arena;
        arena.fill(8);
        UnifiedArenaEvictable::Ops aops;
        aops.give = [&arena](size_t want) {
            const size_t got = arena.give(want);
            if (got > 0) give_order().push_back(Owner::experts);
            return got;
        };
        aops.grow = [&arena](size_t room) { arena.grow(room); };
        aops.mapped = [&arena] { return arena.mapped(); };
        UnifiedArenaEvictable evict(std::move(aops));
        check(unified_arena_rank() == 7, "the arena stands at the compiled table's rank 7");

        // 6 + 8 = 14 of the 20 MiB cap, 6 free; the foreign ask is 10 MiB
        check(pool_free() == 6 * M, "the pool holds both holders' bytes");
        Broker broker([](Where w, int) -> uint64_t { return w == Where::unified ? pool_free() : 0; });
        std::vector<std::string> broker_lines;
        broker.set_log_sink([&](std::string_view line) { broker_lines.emplace_back(line); });
        broker.add(&idle);
        broker.add(&evict);

        const size_t given = broker.external_pressure(Where::unified, 0, 10 * M);
        check(given == 10 * M, "the whole ask is answered - never refused (MEM-9, one mechanism)");
        check(idle.releases() == 1 && idle.parts() == 0,
              "the idle conversation's K/V parked first (its parts all freed, MEM-7 (3))");
        check(arena.retired() == 4 && arena.mapped() == 4 * M,
              "and the arena gave only what the park left wanting (rank 7, after rank 3)");
        check(give_order().size() == 2 && give_order()[0] == Owner::kv && give_order()[1] == Owner::experts,
              "the order: the idle conversation parks BEFORE the arena gives (D-045, the table's order unchanged)");
        check(pool_free() == 16 * M, "the parked K/V and the given slots are both back in the one pool");
        int kv_line = -1, experts_line = -1;
        for (size_t i = 0; i < broker_lines.size(); ++i) {
            if (broker_lines[i].rfind("mem.give{from_owner=kv,", 0) == 0 &&
                broker_lines[i].find("rank=3") != std::string::npos)
                kv_line = static_cast<int>(i);
            if (broker_lines[i].rfind("mem.give{from_owner=experts,", 0) == 0 &&
                broker_lines[i].find("rank=7") != std::string::npos)
                experts_line = static_cast<int>(i);
        }
        check(kv_line >= 0 && experts_line > kv_line,
              "the give log carries it too: the rank-3 line before the rank-7 line (MEM-7)");
    }

    // RAM held only to save work later goes before the arena, which gives the rest only
    {
        size_t held_now = 3 * M, asked = 0, arena_asked = 0, arena_has = 100 * M;
        double pct = 12.0;
        UnifiedGiveDrain::Ops dop;
        dop.held = [&](size_t want) { asked = want; const size_t n = held_now; held_now = 0; return n; };
        dop.give = [&](size_t want) { arena_asked = want; const size_t n = std::min(want, arena_has); arena_has -= n; return n; };
        dop.pct = [&] { return pct; };
        UnifiedGiveDrain d(std::move(dop));
        PressureRequest r{};
        r.where = Where::unified;
        r.want = 5 * M;
        check(d.run(r) == 2 * M && asked == 5 * M && arena_asked == 2 * M, "the held RAM first, the arena gives only the rest");
        check(d.held_given() == 3 * M && d.given() == 2 * M, "each counted as its own");
        held_now = 8 * M; arena_asked = 0;
        check(d.run(r) == 0 && arena_asked == 0 && !d.suppressed(), "the held RAM covers the ask: the arena keeps its fill, and is not called dry");
        arena_has = 0;
        check(d.run(r) == 0 && d.suppressed(), "nothing held and an empty arena: dry");
        held_now = 1 * M;
        check(d.run(r) == 0 && d.held_given() == 12 * M, "a dry arena does not keep later held RAM back");
        pct = 60.0; held_now = 1 * M; asked = 0;
        check(d.run(r) == 0 && asked == 0 && held_now == 1 * M, "macOS has plenty: nothing is dropped");
    }

    // a warn at a high share: skipped while an answer runs, answered at once in a pause on a small Mac
    for (const uint64_t phys : {(uint64_t) 34359738368ull, (uint64_t) 137438953472ull}) {
        bool run_now = true;
        size_t gave = 0;
        UnifiedGiveDrain::Ops dop;
        dop.give = [&](size_t want) { gave += want; return want; };
        dop.pct = [] { return 45.0; };
        dop.running = [&] { return run_now; };
        dop.phys = phys;
        UnifiedGiveDrain d(std::move(dop));
        PressureRequest r{};
        r.where = Where::unified;
        r.want = 2 * M;
        check(d.run(r) == 0 && gave == 0 && d.skipped_high() == 1, "an answer runs, the share is high: skipped");
        run_now = false;
        const bool small_mac = phys < 64000000000ull;
        check(d.run(r) == (small_mac ? 2 * M : 0) && gave == (small_mac ? 2 * M : 0), "a pause: the small Mac gives at once, a big one goes by the share");
    }

    std::printf("unified_drain_test: %d checks OK\n", checks);
    return 0;
}