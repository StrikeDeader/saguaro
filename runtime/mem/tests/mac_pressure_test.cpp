// runtime/mem/tests/mac_pressure_test.cpp - the MU-3 Mac pressure path's CPU test (1.4 P3 item 19;
// ref/DESIGN-metal-unify.md 4's "macOS pressure (foreign pressure, MEM-9)" + 6's MU-3 row;
// ref/SPEC-saguaro.md MEM-9, MEM-14).  No Apple API, no Mac, no GPU: the sampler is a script of
// RECORDED Mac-like samples (the plan's "pressure rising, a game starting, pressure falling ->
// regrow"), the monitor's Mac beat decides over them, and the serve loop's drain runs the posted
// asks through Broker::external_pressure / Broker::regrow - the same path the Linux samplers' asks
// take (pressure_test.cpp).  The Apple calls live only in the adapter
// (runtime/mem/platform/mac/mac_pressure.cpp, macOS-only); what the Mac build must check is listed
// in REPORT-mu-3-mac-pressure.md.
//
// What is pinned here:
//   * the pure decisions - mac_pressure_step's table (arena_budget.h:163-178's pressure_step
//     restated: a warn gives 1.5 GB, a critical half the pool in use, at most every 2 s at one
//     level, and a lasting warn gives again only when the share ROSE since the last give - the M2
//     Max lag rule), the 10 s hold, and the hysteresis regrow room ((pct - floor)/100*phys minus
//     the 1.5 GB step - the timer-only grow-back's warn storms excluded), and mac_regrow_fits
//     (arena_budget.h:185-187's pressure_regrow_fits restated: within the round's limit and under
//     the engine's own cap, never the OS's keep);
//   * the monitor's Mac beat over the recorded sequences - the warn posts a 1.5 GB ask on
//     Where::unified, the second same-level beat within 2 s posts nothing, a warn whose give did
//     not take (the share unmoved) gives again, a warn whose give took (the share rose) posts
//     nothing, the critical gives half the pool; pressure falling:
//     nothing inside the 10 s hold, nothing while the share sits within a step of the warn floor,
//     the CLEAR (want 0) once it clears the floor - and the drain's give runs through the table's
//     ranks (K/V rank 3 before experts rank 7) while the CLEAR's regrow offers K/V first then
//     experts (D-008);
//   * nothing in dedicated mode (MEM-11: beat posts nothing whatever the Mac sampler says - the
//     same guard the device and host paths carry, pinned here for the Mac slot), and the null Mac
//     sampler runs the beat without a Mac beat.
//
// The give/regrow order through the table itself is broker_test's / pressure_test's; this test pins
// that the MAC path (macOS pressure level -> monitor -> PressureRequest -> external_pressure /
// regrow) produces it, with the Metal tree's settings as the config.

#include "saguaro/mem/mac_pressure.hpp"
#include "saguaro/mem/pressure.hpp"
#include "saguaro/mem/broker.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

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

constexpr uint64_t G = 1000000000ull;   // the config's 1.5 GB is 1.5e9 (arena_budget.h's kGB = 1e9)

// ---- the fake evictable (pressure_test's, plus the release/offer order logs so the orders are visible) ----

class FakeEvictable : public Evictable {
public:
    FakeEvictable(Owner owner, GiveRank rank) : owner_(owner), rank_(rank) {}

    Owner owner() const override { return owner_; }
    GiveRank rank() const override { return rank_; }
    size_t releasable(Where, int) const override { return releasable_; }
    double cost_per_byte() const override { return 1.0; }

    size_t release(Where, int, size_t want, QuietPoint) override {
        size_t got = want < releasable_ ? want : releasable_;
        releasable_ -= got;
        release_order().push_back(owner_);
        return got;
    }

    void offer(Where, int, size_t room) override {
        ++offers_;
        last_room_ = room;
        offer_order().push_back(owner_);
    }

    void set_releasable(size_t n) { releasable_ = n; }

    static std::vector<Owner>& release_order() {
        static std::vector<Owner> order;
        return order;
    }
    static void release_order_reset() { release_order().clear(); }
    static std::vector<Owner>& offer_order() {
        static std::vector<Owner> order;
        return order;
    }
    static void offer_order_reset() { offer_order().clear(); }

private:
    Owner owner_;
    GiveRank rank_;
    size_t releasable_ = 0;
    size_t offers_ = 0;
    size_t last_room_ = 0;
};

// ---- the recorded Mac-like sample script (the sampler's counterpart to the adapter) ----------------

struct ScriptedMac {
    MacUseFigures next;
    MacUseFigures operator()() const { return next; }
};

// One posted ask, as the test sees it.
struct Posted {
    Where where;
    int dev;
    size_t want;
};

PressureMonitor::Config mac_cfg() {
    PressureMonitor::Config cfg;
    cfg.shared_mode = true;
    cfg.devices = 0;   // the Mac's press is not a card-use press: no device sampling
    return cfg;
}

MacUseFigures sample(int level, double pct, uint64_t pool_used, uint64_t phys = 32 * G) {
    MacUseFigures f;
    f.valid = true;
    f.level = level;
    f.pct = pct;
    f.phys = phys;
    f.pool_used = pool_used;
    f.footprint = 20 * G;
    f.wired_limit = 0;
    f.swap_used = 0;
    return f;
}

// t0 + n milliseconds, as a steady_clock time point (the injected clock's unit)
std::chrono::steady_clock::time_point at(std::chrono::steady_clock::time_point t0, double n) {
    return t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                   std::chrono::duration<double, std::milli>(n));
}

}  // namespace

int main() {
    // ---- the config IS the Metal tree's settings (arena_budget.h:163-164) ------------------------
    {
        MacPressureConfig c;
        check(c.warn_give == 1500000000ull, "a warn gives kPressureStep, 1.5 GB (arena_budget.h:163)");
        check(c.hold_ms == 10000, "the hold is kPressureHold, 10 s (arena_budget.h:164)");
        check(c.same_level_ms == 2000, "one give per 2 s at one level (the M2 Max's lag window)");
    }

    // ---- the pure decisions: the give side ----------------------------------------------------------------
    {
        const MacPressureConfig cfg;
        // a warn, first action: 1.5 GB
        MacPressureStep s = mac_pressure_step(1, 0, 100000, 14 * G, 0, 32 * G, 18, -1, -1, cfg);
        check(s.give == 1500000000ull && s.grow == 0, "a warn gives 1.5 GB");
        // a critical: half the pool in use
        s = mac_pressure_step(2, 0, 100000, 14 * G, 0, 32 * G, 12, -1, -1, cfg);
        check(s.give == 7 * G && s.grow == 0, "a critical gives half the pool in use");
        // the same level within 2 s: nothing (at most every 2 s at one level)
        s = mac_pressure_step(1, 1, 1000, 14 * G, 1500000000ull, 32 * G, 18, 18, 18, cfg);
        check(s.give == 0 && s.grow == 0, "the same level within 2 s gives nothing again");
        // a lasting warn whose give did NOT take effect (the share unmoved): give again - another
        // hand is taking what the pool gives back (the M2 Max lag's other side)
        s = mac_pressure_step(1, 1, 3000, 14 * G, 1500000000ull, 32 * G, 18, 18, 18, cfg);
        check(s.give == 1500000000ull, "a warn that lasts with the share unmoved gives again");
        // a lasting warn whose give DID take effect (the share rose): nothing - the old rule gave a
        // second 1.5 GB for nothing here (window.cpp:3344-3351's measurement)
        s = mac_pressure_step(1, 1, 3000, 14 * G, 1500000000ull, 32 * G, 23, 18, 18, cfg);
        check(s.give == 0, "a warn whose share rose above the last give gives nothing (the counted rule)");
        // a critical after a warn: half, whatever the share did (the level jump acts)
        s = mac_pressure_step(2, 1, 500, 14 * G, 1500000000ull, 32 * G, 18, 18, 18, cfg);
        check(s.give == 7 * G, "a critical acts on its own (half the pool)");
    }

    // ---- the pure decisions: the regrow side (the 1.3.4 hysteresis) ---------------------------------------
    {
        const MacPressureConfig cfg;
        // nothing regrows that gave nothing
        MacPressureStep s = mac_pressure_step(0, 0, 60000, 14 * G, 0, 32 * G, 40, -1, 18, cfg);
        check(s.grow == 0, "no bytes given: no regrow");
        // inside the hold: nothing (the 10 s normal that takes the path back)
        s = mac_pressure_step(0, 0, 5000, 14 * G, 1500000000ull, 32 * G, 40, 18, 18, cfg);
        check(s.grow == 0, "normal for under 10 s: the regrow does not look yet");
        s = mac_pressure_step(0, 0, 10000, 14 * G, 1500000000ull, 32 * G, 40, 18, 18, cfg);
        check(s.grow == 0, "normal for exactly 10 s: still holding (the rule is OVER the hold)");
        // over the hold but the share sits within a step of the warn floor: nothing (the hysteresis -
        // a timer-only grow-back produced warn storms on the M2 Max, window.cpp:3347-3351)
        s = mac_pressure_step(0, 0, 11000, 14 * G, 1500000000ull, 32 * G, 19, 18, 18, cfg);
        check(s.grow == 0, "the share within a 1.5 GB step of the warn floor: no regrow (the hysteresis)");
        // over the hold and the share a step above the floor: the room between
        // (26-18)% of 32 GB = 2.56 GB, minus the 1.5 GB step = 1.06 GB
        s = mac_pressure_step(0, 0, 11000, 14 * G, 1500000000ull, 32 * G, 26, 18, 18, cfg);
        check(s.grow == 1060000000ull && s.give == 0, "the regrow room is the share over the floor minus the step");
        // no warn floor recorded (the level came with an unknown share): no regrow, ever
        s = mac_pressure_step(0, 0, 60000, 14 * G, 1500000000ull, 32 * G, 40, -1, -1, cfg);
        check(s.grow == 0, "no warn floor: no regrow");
        // the share unknown now: no regrow
        s = mac_pressure_step(0, 0, 60000, 14 * G, 1500000000ull, 32 * G, -1, 18, 18, cfg);
        check(s.grow == 0, "an unknown share is not a regrow");
        // still pressed (the level has not returned to normal): it acts, it does not regrow
        s = mac_pressure_step(2, 2, 60000, 14 * G, 1500000000ull, 32 * G, 40, 18, 18, cfg);
        check(s.give == 7 * G && s.grow == 0, "the level still critical: it acts, it does not regrow");
    }

    // ---- the pure decisions: the regrow's bound (pressure_regrow_fits restated) ------------------------------
    {
        check(mac_regrow_fits(20 * G, 5 * G, 6 * G, 40 * G), "within the limit and under the cap: it fits");
        check(!mac_regrow_fits(20 * G, 7 * G, 6 * G, 40 * G), "over the round's limit: it does not fit");
        check(!mac_regrow_fits(36 * G, 5 * G, 6 * G, 40 * G), "over the engine's cap: it does not fit (the OS's keep is not the bound)");
        check(mac_regrow_fits(35 * G, 5 * G, 5 * G, 40 * G), "exactly at the cap: it fits");
    }

    // ---- the monitor over the recorded sequences: rising, a game starting, falling -> regrow --------------------
    {   // -- sequence A: pressure rising, a game starting (the plan's first two cases) ----------------------
        ScriptedMac script;
        script.next = sample(0, 40, 14 * G);
        std::vector<Posted> posted;
        std::vector<std::string> logs;
        PressureMonitor::Samplers samplers;
        samplers.mac = [&script] { return script(); };
        PressureMonitor monitor(mac_cfg(), samplers, [&](const PressureRequest& r) {
            posted.push_back({r.where, r.dev, r.want});
        });
        monitor.set_log_sink([&logs](std::string_view line) { logs.emplace_back(line); });

        const auto t0 = std::chrono::steady_clock::now();

        // calm: nothing posts
        monitor.beat_at(t0);
        check(posted.empty(), "a calm Mac posts nothing");
        check(!monitor.mac_pressed(), "the Mac is not pressed");

        // the game starts: macOS says warn at 18% - the 1.5 GB ask on the unified pool
        script.next = sample(1, 18, 14 * G);
        monitor.beat_at(at(t0, 1000));
        check(posted.size() == 1 && posted[0].where == Where::unified && posted[0].dev == 0 &&
                  posted[0].want == 1500000000ull,
              "the warn posts the 1.5 GB ask on Where::unified (external_pressure's slot)");
        check(monitor.mac_pressed(), "the Mac is pressed");
        check(logs.size() == 2 && logs[0].rfind("mem.pressure_mac_enter{level=warn", 0) == 0 &&
                  logs[0].find("pct=18") != std::string::npos &&
                  logs[0].find("footprint=20000000000") != std::string::npos,
              "the enter line names the level, the share and the footprint");

        // 1 s later, still warn at the same share: the 2 s rule holds the give back
        monitor.beat_at(at(t0, 2000));
        check(posted.size() == 1, "the same level within 2 s posts nothing again");

        // 3 s after the give, still warn, share unmoved: the give did not take - give again
        script.next = sample(1, 18, 14 * G);
        monitor.beat_at(at(t0, 4000));
        check(posted.size() == 2 && posted[1].want == 1500000000ull,
              "the warn that lasts with the share unmoved gives again (the give did not take)");
        check(logs.size() == 2, "the same ask again with the pool unchanged is posted, not logged again");

        // 3 s after THAT, the share rose above the last give: the give took - nothing posts
        // (the M2 Max's second-give-for-nothing case, window.cpp:3344-3351)
        script.next = sample(1, 23, 14 * G);
        monitor.beat_at(at(t0, 7000));
        check(posted.size() == 2, "the share rose above the last give: nothing posts (the counted rule)");

        // the game gets worse: critical - half the pool in use
        script.next = sample(2, 12, 14 * G);
        monitor.beat_at(at(t0, 8000));
        check(posted.size() == 3 && posted[2].want == 7 * G, "the critical gives half the pool in use");
        check(logs.size() == 3 && logs[2].rfind("mem.pressure_mac_ask{level=critical,bytes=7000000000", 0) == 0,
              "the ask line names the level, the bytes and the pool");

        // the drain: the serve loop runs the asks through the table (K/V rank 3 before experts rank 7)
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        FakeEvictable::release_order_reset();
        FakeEvictable kv(Owner::kv, 3);
        FakeEvictable experts(Owner::experts, 7);
        kv.set_releasable(100 * G);
        experts.set_releasable(100 * G);
        broker.add(&kv);
        broker.add(&experts);
        size_t given = 0;
        for (const auto& r : posted)
            if (r.where == Where::unified && r.dev == 0) given += broker.external_pressure(Where::unified, 0, r.want);
        check(given == 10 * G, "the table gave the whole asked 10 GB (1.5 + 1.5 + 7)");
        const std::vector<Owner>& rel = FakeEvictable::release_order();
        check(rel.size() == 3, "every give ran through the table");
        check(rel[0] == Owner::kv, "the table's ranks put K/V (rank 3) first");

        // -- sequence B: pressure falling -> regrow (the plan's third case), same monitor -------------------
        posted.clear();
        // normal, share still low: the hold starts
        script.next = sample(0, 20, 14 * G);
        monitor.beat_at(at(t0, 9000));
        check(posted.empty(), "normal but inside the hold: nothing posts");
        check(monitor.mac_pressed(), "still pressed until the regrow");

        // 11 s of normal, share 20% - within a 1.5 GB step of the 18% floor: the CLEAR still comes (the live speed
        // bisection of 12-20: without it the arena never regrew), with no hysteresis room - the arena's own regrow
        // bound (the cap, macOS's keep) is the guard
        monitor.beat_at(at(t0, 9000 + 11000));
        check(posted.size() == 1 && posted[0].where == Where::unified && posted[0].want == 0,
              "over the hold within a step of the warn floor: the CLEAR, with no room of its own");
        check(!monitor.mac_pressed(), "the press is over");
        check(logs.back().rfind("mem.pressure_mac_clear{", 0) == 0 &&
                  logs.back().find("asked=10000000000") != std::string::npos,
              "the clear line names the seconds and the bytes given");

        // the drain's regrow: K/V first, then experts (D-008)
        free_now = 14 * G;
        FakeEvictable::offer_order_reset();
        broker.regrow();
        const std::vector<Owner>& order = FakeEvictable::offer_order();
        check(order.size() == 2 && order[0] == Owner::kv && order[1] == Owner::experts,
              "the CLEAR's regrow offers K/V first, then experts (D-008)");

        // and nothing posts again until the next warn (the given counter reset)
        posted.clear();
        monitor.beat_at(at(t0, 9000 + 13000));
        check(posted.empty(), "after the CLEAR the calm posts nothing more");
    }

    // ---- REVIEW F1's case: a counted-suppressed warn lasting over the hold, then the return to normal --------
    {
        ScriptedMac script;
        script.next = sample(0, 40, 14 * G);
        std::vector<Posted> posted;
        PressureMonitor::Samplers samplers;
        samplers.mac = [&script] { return script(); };
        PressureMonitor::Config f1cfg = mac_cfg();
        f1cfg.mac.lag_ms = 60000;   // (this case pins the hold's start: no lag expiry inside it)
        PressureMonitor monitor(f1cfg, samplers, [&](const PressureRequest& r) {
            posted.push_back({r.where, r.dev, r.want});
        });
        const auto t0 = std::chrono::steady_clock::now();

        // the warn at 18%: the 1.5 GB give - mac_t_ starts at this give
        script.next = sample(1, 18, 14 * G);
        monitor.beat_at(at(t0, 1000));
        check(posted.size() == 1 && posted[0].where == Where::unified && posted[0].want == 1500000000ull,
              "the warn gives 1.5 GB");

        // the give took (the share rose to 23%): the further warn beats are counted-suppressed and
        // mac_t_ stays frozen at the give - 12 s of them, over the 10 s hold (the common path: a
        // give that works, REVIEW-RESULT F1's trigger)
        script.next = sample(1, 23, 14 * G);
        monitor.beat_at(at(t0, 4000));
        monitor.beat_at(at(t0, 7000));
        monitor.beat_at(at(t0, 10000));
        check(posted.size() == 1, "the counted-suppressed warn posts nothing more");

        // the FIRST normal sample, 12 s after the last give but 0 s after the return: the hold
        // measures from the return (window.cpp:3357's order) - nothing posts
        script.next = sample(0, 26, 14 * G);
        monitor.beat_at(at(t0, 13000));
        check(posted.size() == 1,
              "the first normal sample after a >10 s warn posts nothing (the hold is not skipped)");
        check(monitor.mac_pressed(), "still pressed until the regrow");

        // inside the hold: still nothing
        monitor.beat_at(at(t0, 18000));
        check(posted.size() == 1, "normal for under hold_ms: the regrow does not look yet");

        // 11 s of normal after the return - over the hold, the share a step above the 18% floor:
        // the CLEAR comes now, and only now
        monitor.beat_at(at(t0, 13000 + 11000));
        check(posted.size() == 2 && posted[1].where == Where::unified && posted[1].want == 0,
              "the CLEAR comes only hold_ms of normal after the return to normal");
        check(!monitor.mac_pressed(), "the press is over");
    }

    // ---- a warn that outlasts macOS's lag gives again, marked insist (the live speed bisection of 12-20) ---------
    {
        ScriptedMac script;
        script.next = sample(0, 40, 14 * G);
        std::vector<PressureRequest> posted;
        PressureMonitor::Samplers samplers;
        samplers.mac = [&script] { return script(); };
        PressureMonitor monitor(mac_cfg(), samplers, [&](const PressureRequest& r) { posted.push_back(r); });
        const auto t0 = std::chrono::steady_clock::now();
        script.next = sample(1, 26, 14 * G);
        monitor.beat_at(at(t0, 1000));
        check(posted.size() == 1 && !posted[0].insist, "the warn's first give: a plain ask");
        script.next = sample(1, 31, 14 * G);   // the give took: the share rose
        monitor.beat_at(at(t0, 3500));
        monitor.beat_at(at(t0, 6000));
        check(posted.size() == 1, "within the lag (6 s) the counted rule holds: macOS's level lags its count");
        monitor.beat_at(at(t0, 7100));
        check(posted.size() == 2 && posted[1].want == 1500000000ull && posted[1].insist,
              "the warn outlasted the lag: another 1.5 GB, marked insist");
        monitor.beat_at(at(t0, 8000));
        check(posted.size() == 2, "the same-level pace (2 s) still holds");
        monitor.beat_at(at(t0, 13200));
        check(posted.size() == 3 && posted[2].insist, "and again while macOS keeps its warn");
        // the warn clears: the CLEAR follows the hold as before
        script.next = sample(0, 45, 14 * G);
        monitor.beat_at(at(t0, 14000));
        monitor.beat_at(at(t0, 25000));
        check(posted.size() == 4 && posted[3].want == 0 && !posted[3].insist, "normal for the hold: the CLEAR");
    }

    // ---- nothing in dedicated mode (MEM-11: the Mac slot posts nothing whatever the sampler says) -----------
    {
        ScriptedMac script;
        script.next = sample(2, 5, 14 * G);   // critical
        std::vector<Posted> posted;
        PressureMonitor::Config cfg = mac_cfg();
        cfg.shared_mode = false;
        PressureMonitor::Samplers samplers;
        samplers.mac = [&script] { return script(); };
        PressureMonitor monitor(cfg, samplers, [&](const PressureRequest& r) {
            posted.push_back({r.where, r.dev, r.want});
        });
        monitor.beat_at(std::chrono::steady_clock::now());
        check(posted.empty(), "dedicated mode posts nothing - the Mac's foreign give-back is off");
        check(!monitor.mac_pressed(), "and the Mac's press state never moves");
    }

    // ---- the Mac sampler off: the beat runs the rest and posts nothing (the null slot) ----------------------
    {
        std::vector<Posted> posted;
        PressureMonitor monitor(mac_cfg(), PressureMonitor::Samplers{},
                                [&](const PressureRequest& r) { posted.push_back({r.where, r.dev, r.want}); });
        monitor.beat_at(std::chrono::steady_clock::now());
        check(posted.empty(), "no Mac sampler: no Mac beat, nothing posts");
    }

    std::printf("mac_pressure_test: %d checks passed\n", checks);
    return 0;
}