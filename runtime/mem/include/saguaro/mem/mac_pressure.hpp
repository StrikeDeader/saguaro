// runtime/mem/mac_pressure.hpp - the Mac pressure sampler's vocabulary and decisions for
// PressureMonitor (1.4 P3 item 19 / MU-3; ref/DESIGN-metal-unify.md 4's "macOS pressure (foreign
// pressure, MEM-9)" + 6's MU-3 row; ref/PLAN-migration.md P3 item 19; ref/SPEC-saguaro.md MEM-9,
// MEM-14; D-044..D-047).
//
// Pure and header-only like the rest of runtime/mem (ARCH 0's library rule): this file is the
// SENSING vocabulary (the sampled Mac figures) and the DECIDING (the give/regrow table) - the
// Apple API calls live ONLY in the thin adapter (runtime/mem/platform/mac/mac_pressure.cpp,
// macOS-only), and the pressure thread posts a PressureRequest exactly like the Linux samplers':
// the serve loop's drain runs a give through Broker::external_pressure(Where::unified, 0, want)
// (the MEM-7 table's ranks - idle conversations park before the arena shrinks, Q2) and the CLEAR
// through Broker::regrow() (K/V first, then experts, D-008).
//
// THE DECISION TABLE IS THE METAL TREE'S (DESIGN-metal-unify 4: "that is pressure_step /
// pressure_regrow_fits (arena_budget.h:166-190), which become the Mac sampler's config"), restated
// here in plain integers/bytes so it is Linux-testable:
//   give    a warn gives 1.5 GB, a critical half of the pool in use, at most every 2 s at one
//           level - and a warn that lasts gives again only when the last give-back did NOT raise
//           the share (macOS's level lags its own count by seconds - the M2 Max 32 GB: warn entered
//           at 18%, the give-back took it to 23-24% at once, the warn stayed 2 s more and the old
//           rule gave a second 1.5 GB for nothing; window.cpp:3344-3351's measurement).
//   regrow  normal for 10 s with bytes given: what keeps macOS's available share a 1.5 GB step
//           above the share where it last said warn (the 1.3.4 hysteresis - a timer-only grow-back
//           produced warn storms on the M2 Max, window.cpp:3347-3351's measurement, which stays in
//           the config's comment), bounded by the footprint cap (mac_regrow_fits).
// MU-5's runtime/mem/platform/mac_facts.hpp is NOT merged into this base, so the inputs stay PLAIN
// here (numbers, not an ArenaMem/MetalFacts struct); the Mac build supplies them from its facts.
//
// The sampler interface is PressureMonitor::Samplers::mac (pressure.hpp): one function returning
// MacUseFigures, null meaning Mac sampling off. The runtime's implementation is the adapter above;
// the CPU test's is a script of recorded Mac-like samples. Shared mode only (MEM-11): the thread
// and beat() never post in dedicated mode - the Mac path inherits that guard.
#pragma once

#include "saguaro/mem/types.hpp"

#include <cstdint>

namespace saguaro::mem {

// ---- the sampled Mac figures (the adapter's four readers + what the decision needs) ----------------

// One Mac sample. `valid` false: the pressure sysctl did not answer - unknown is neither pressure
// nor clear (the same rule DeviceUseFigures::valid carries). `level` is macOS's memory pressure
// level (kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical, mapped to 0/1/2);
// `pct` is macOS's own share of the RAM available now (kern.memorystatus_level, %, -1 unknown);
// `phys` is the RAM size (hw.memsize); `pool_used` is the engine's unified-pool bytes in use now
// (the critical give's basis - the Metal side's arena/footprint figure). `footprint`
// (task_vm_info.phys_footprint - the one process figure of a unified platform, MEM-3), `wired_limit`
// (the raised iogpu.wired_limit_mb - the planner's dedicated-mode check, MEM-11) and `swap_used`
// (vm.swapusage) are carried for the log line and the reconcile; the decisions below do not read
// them.
struct MacUseFigures {
    bool valid = false;
    int level = 0;              // 0 normal, 1 warn, 2 critical
    double pct = -1;            // kern.memorystatus_level, % of the RAM available; -1: unknown
    uint64_t phys = 0;          // hw.memsize, bytes of RAM; 0: unknown
    uint64_t pool_used = 0;     // the engine's unified-pool bytes in use now (critical's basis)
    uint64_t footprint = 0;     // task_vm_info.phys_footprint; 0: unknown
    uint64_t wired_limit = 0;   // iogpu.wired_limit_mb raised, bytes; 0: unset
    uint64_t swap_used = 0;     // vm.swapusage's used bytes; 0: unreadable
};

// ---- the config: the Metal tree's pressure_step settings (arena_budget.h:163-164) ------------------

// kPressureStep / kPressureHold / the 2 s same-level window, as config (DESIGN-metal-unify 4:
// "which become the Mac sampler's config"). The measured reason the hysteresis exists stays in
// the mac_pressure_step comment (the M2 Max warn storms) and in pressure.hpp's MacState notes.
inline constexpr uint64_t kMacPressureWarnGiveBytes = 1500000000ull;  // 1.5 GB: a warn gives this
inline constexpr uint64_t kMacPressureHoldMs = 10000;                 // 10 s normal before the regrow looks
inline constexpr uint64_t kMacPressureSameLevelMs = 2000;             // at most one give per 2 s at one level
// How long macOS's level may lag its own count after a give (the M2 Max: the warn stayed ~2 s after the share rose).
// A warn that outlasts it is macOS insisting, not lagging (the live speed bisection of 12-20: after one 1.5 GB give
// the share rose, the counted rule went quiet, and macOS held its warn for minutes - no more gives, no CLEAR, the
// arena 1.5 GB short for good and decode 43 tok/s against 46.7 at the full arena).
inline constexpr uint64_t kMacPressureLagMs = 6000;

struct MacPressureConfig {
    uint64_t warn_give = kMacPressureWarnGiveBytes;
    uint64_t hold_ms = kMacPressureHoldMs;
    uint64_t same_level_ms = kMacPressureSameLevelMs;
    uint64_t lag_ms = kMacPressureLagMs;
};

// ---- the decisions (the table, pure) ------------------------------------------------------------------

// One round's answer: bytes to give back now (a give ask), or the regrow room (the CLEAR's room -
// the grow the hysteresis allows; the serve loop posts it as the CLEAR and Broker::regrow() bounds
// the actual offer by the pool's free bytes). At most one is non-zero.
struct MacPressureStep {
    uint64_t give = 0;
    uint64_t grow = 0;
    bool insist = false;   // a give for a warn that outlasted cfg.lag_ms since the last give: the drain's gate 1 lets it run
    bool clear = false;    // the CLEAR: normal for the hold with bytes given (`grow`: its hysteresis room, 0: none -
                           // the regrow is then bound by the cap and macOS's keep alone, pressure_regrow_fits)
};

// `level` / `was`: 0 normal, 1 warn, 2 critical (was: the level last acted on); `since_ms`: since
// that action or the return to normal; `pool_used`: the engine's unified-pool bytes in use now;
// `given`: bytes given back since the last CLEAR (the grow's gate - nothing regrows that gave
// nothing); `phys` / `pct` / `pct_gave` / `floor_pct`: as MacUseFigures (pct_gave: the share at the
// last give; floor_pct: the share when macOS last said warn, < 0: not yet). The table (the measured
// rules, arena_budget.h:153-178's pressure_step restated):
//   give  a warn gives cfg.warn_give, a critical half of pool_used, at most every cfg.same_level_ms
//         at one level - and a warn that lasts gives again only when the last give-back did NOT
//         raise the share (macOS's level lags its own count by seconds: the M2 Max 32 GB's give-back
//         took the share to 23-24% at once, the warn stayed 2 s more, and a second give was for
//         nothing - window.cpp:3344-3351) - but only within cfg.lag_ms of that give: a warn that
//         lasts longer gives again, marked insist (the drain's gate 1 does not veto it);
//   grow  normal (was back to 0) for over cfg.hold_ms with bytes given and a warn floor recorded:
//         what keeps the share a cfg.warn_give step above the floor - nothing while the load that
//         brought the warn lasts (the timer-only grow-back's warn storms, window.cpp:3347-3351).
inline MacPressureStep mac_pressure_step(int level, int was, double since_ms, uint64_t pool_used,
                                         uint64_t given, double phys, double pct, double pct_gave,
                                         double floor_pct, const MacPressureConfig& cfg) {
    MacPressureStep s;
    if (level > 0) {
        const bool again = was == level && since_ms < static_cast<double>(cfg.same_level_ms);
        const bool lasted = was == level && since_ms >= static_cast<double>(cfg.lag_ms);
        const bool counted = was == 1 && level == 1 && pct > pct_gave && !lasted;
        if (!again && !counted) {
            s.give = level == 2 ? pool_used / 2 : cfg.warn_give;
            s.insist = lasted;
        }
        return s;
    }
    if (was != 0 || given == 0 || floor_pct < 0 || pct < 0) return s;
    if (since_ms <= static_cast<double>(cfg.hold_ms)) return s;
    const double room = (pct - floor_pct) / 100.0 * phys - static_cast<double>(cfg.warn_give);
    // The CLEAR comes whatever the room: the live speed bisection of 12-20 - a warn at load, one or two 1.5 GB gives,
    // macOS back to normal with the share barely above the warn floor (its file cache refilled), room <= 0, and no
    // CLEAR ever: the arena sat 3 GB short at 35 tok/s.  The arena's own regrow bound (pressure_regrow_fits: the
    // footprint cap and macOS's keep of what is available) is the guard then.
    s.clear = true;
    if (room > 0.0) s.grow = static_cast<uint64_t>(room);
    return s;
}

// May a regrow take `bytes` while the process's footprint is `footprint`? The engine's whole
// footprint stays under the cap it planned the pool by (`cap` - the planner's unified capacity /
// footprint cap, plain here because MU-5's mac_facts.hpp is not merged), and the round stays within
// the room mac_pressure_step allowed (`limit`). arena_budget.h:180-187's pressure_regrow_fits,
// restated: the give-back by macOS's keep rule was never taken back and the arena only shrank
// (window.cpp:3341-3343's measurement), so the bound is the engine's own cap, not the OS's.
inline bool mac_regrow_fits(uint64_t footprint, uint64_t bytes, uint64_t limit, uint64_t cap) {
    return bytes <= limit && footprint + bytes <= cap;
}

}  // namespace saguaro::mem