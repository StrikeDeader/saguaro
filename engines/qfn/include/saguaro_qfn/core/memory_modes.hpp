// engines/qfn/include/saguaro_qfn/core/memory_modes.hpp - p3-memory-modes (1.4 P3 item 8; SPEC MEM-11,
// MEM-9 off in dedicated, CTX-7, ERR-12; ARCH 5.7 "Memory modes"; DECISIONS D-008, D-020): the
// shared (default) and dedicated memory modes' glue - the pure half of the mode, unit-testable on
// a CPU (the load_plan.hpp pattern; src/core/memory_modes_test.cpp).
//
// THE MODES (MEM-11).  `memory_mode: dedicated` (the config's settings block - CFG-1/CTX-7: the
// config file only, never env, never the command line) is for hosts that run only the LLM: at load
// the engine backs and locks the guarantee - the guarantee's host share plus the expert RAM tier
// pinned, the guarantee's device share physically allocated into the Ledger's pool - and the load
// CHECK verifies the pin: locked bytes (Linux VmLck AND VmPin, Windows locked working set, Apple
// wired) and VRAM backed must match the plan.  The lock itself and the figures are
// runtime/platform's lock.hpp (the platform lock library); this header holds what the load DECIDES
// from them.  Shared stays the default - and what Paul, mortar and mangonel run (MEM-11: the shared
// machines run shared mode).
//
// THE FAILED PIN (UPDATE, Ken 12-17, D-041 - it supersedes D-020's stop for the pin case).  There
// is NO force_config.  A failed dedicated pin CONTINUES on SHARED, loudly: the load line carries
// the pin's numbers and the fix (ERR-12's line is lock.hpp's pin_failure_line - "VmLck 12.0 of
// 96.4 GiB: LimitMEMLOCK is 8 MiB in saguaro.service; run ./saguaro.sh --setup or set
// LimitMEMLOCK=infinity"), and the INFO line flags pin_failed=1, which rides the server's generic
// key=value ingestion; /metrics' saguaro_pin_failed is p3-force's report (ARCH 5.2a's fields are
// p3-force's).  force_config is not added or read here.
//
// THE OWN GIVE-WAY (step 3; ARCH 5.7's table: "internal give-way - same, by retagging locked
// chunks; nothing unpinned").  Foreign give-back (MEM-9) is OFF in dedicated - the pressure thread
// is not started - and the give-way between OUR OWN owners moves locked chunks by Ledger::retag,
// never by unpinning (retag_give below; the HostArena's sub-allocation retag rides the same rule).
//
// Pure decision and text: no GPU, no I/O, no allocation (the load_plan.hpp pattern).  The probes
// and the lock live at the caller (generate.cpp's dedicated block) and in runtime/platform.
#pragma once

#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/planner.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

// ---- the mode (MEM-11) ---------------------------------------------------------------------------------

enum class MemoryMode : uint8_t {
    shared = 0,     // the default: bookkeeping-only guarantee (CTX-5), foreign give-back on (MEM-9)
    dedicated = 1,  // the guarantee locked and backed at load; foreign give-back off (MEM-11)
};

// The settings string's mode (settings_file.hpp validated the value - CFG-1; anything that is not
// "dedicated" reads as the default, shared).
inline MemoryMode memory_mode_of(std::string_view s) {
    return s == "dedicated" ? MemoryMode::dedicated : MemoryMode::shared;
}

inline const char* memory_mode_name(MemoryMode m) {
    return m == MemoryMode::dedicated ? "dedicated" : "shared";
}

// ---- the dedicated load's byte plan (ARCH 5.7's table) ----------------------------------------------------

// What the dedicated load locks and backs, from the plan result:
//   * host_lock_bytes - the guarantee's host share (the whole K/V against the pinned host capacity,
//     r.kv_pinned) plus the expert RAM tier (r.expert_ram): locked and DMA-registered at load
//     (lock.hpp's LockArena); the HostArena goes all-at-load beside it (ARCH 5.6: dedicated
//     registers every chunk at load and nothing after);
//   * device_share - the guarantee's device share per card (the plan's per-card guarantee lines,
//     its VRAM-resident window split): physically allocated into the Ledger's pool at load (the
//     route's cudaMalloc records it - P2's route records, P3's DeviceArena allocates THROUGH the
//     Ledger);
//   * device_total - the share's total: the VRAM-backed check compares what the pool holds against
//     it (MEM-11: "VRAM backed == plan").
struct DedicatedLoadPlan {
    uint64_t host_lock_bytes = 0;
    std::vector<uint64_t> device_share;   // per card, in the plan's order
    uint64_t device_total = 0;
};

inline DedicatedLoadPlan dedicated_load_plan(const saguaro::mem::PlanResult& r) {
    DedicatedLoadPlan p;
    p.host_lock_bytes = r.kv_pinned + r.expert_ram;
    for (const saguaro::mem::DeviceLine& dl : r.devices) p.device_share.push_back(dl.guarantee);
    for (uint64_t b : p.device_share) p.device_total += b;
    return p;
}

// MEM-11's VRAM-backed check: what the Ledger pool holds against the plan - equal, not "at least"
// (the guarantee's device share is the pool's own; a byte past it is another owner's).
inline bool vram_backed_matches(uint64_t backed_bytes, const DedicatedLoadPlan& p) {
    return backed_bytes == p.device_total;
}

// ---- the pin's verdict: a failed pin continues SHARED (MEM-11; UPDATE D-041) ----------------------------

// What the load does with the pin check (MEM-11; UPDATE D-041 - there is no force_config):
//   pin ok       -> dedicated: the guarantee is locked and backed;
//   pin failed   -> shared, pin_failed: the load GOES ON (the bytes locked and backed so far
//                   stand - nothing is silently given back), the loud line carries the pin's
//                   numbers and the fix (pin_failed_line below), and the INFO line flags
//                   pin_failed=1 - the fact p3-force's /metrics saguaro_pin_failed reports on.
//                   (D-041 supersedes D-020's stop for the pin case: a failed pin never stops
//                   the load, and nothing forces its way past - there is no force_config.)
struct ModeVerdict {
    MemoryMode mode = MemoryMode::shared;
    bool pin_failed = false;
    uint64_t short_by = 0;
    std::string short_where;
};

inline ModeVerdict dedicated_verdict(bool pin_ok, uint64_t short_by, const std::string& short_where) {
    ModeVerdict v;
    if (pin_ok) {
        v.mode = MemoryMode::dedicated;
        return v;
    }
    v.mode = MemoryMode::shared;
    v.pin_failed = true;
    v.short_by = short_by;
    v.short_where = short_where;
    return v;
}

// ---- the lines -------------------------------------------------------------------------------------------

namespace memory_modes_detail {

using saguaro::mem::planner_detail::gib;
using saguaro::mem::planner_detail::num;

}  // namespace memory_modes_detail

// The loud load line on a failed pin (UPDATE D-041): the pin's numbers and the fix (`pin_line` is
// lock.hpp's pin_failure_line), the shortfall, and the fact the load continues SHARED.  There is
// no FORCED label - nothing is forced past anything any more; the INFO line's pin_failed=1 is the
// fact p3-force's /metrics saguaro_pin_failed reports on (ARCH 5.2a's fields are p3-force's).
inline std::string pin_failed_line(const ModeVerdict& v, const std::string& pin_line) {
    using namespace memory_modes_detail;
    return "the dedicated pin failed: " + pin_line + " - short " + gib(v.short_by) + " " +
           v.short_where + "; the load continues SHARED (UPDATE D-041: there is no force_config - "
           "a failed pin never stops the load)";
}

// The dedicated load's success line (OBS-4's shape for the mode): what was locked, what was backed,
// and - on macOS - that the Metal heaps lock at P10 (ARCH 17.1: the wired-limit check is the whole
// of dedicated there today; the load line says so instead of promising heaps it does not lock).
inline std::string dedicated_load_line(const DedicatedLoadPlan& p, uint64_t locked_bytes,
                                       uint64_t vram_backed, const std::string& platform_note) {
    using namespace memory_modes_detail;
    std::string s = "dedicated mode: the guarantee's host share + the expert RAM tier locked (" +
                    gib(locked_bytes) + " of " + gib(p.host_lock_bytes) + " planned), the device share "
                    "backed into the Ledger pool (" + gib(vram_backed) + " of " + gib(p.device_total) +
                    " planned), the pin holds";
    if (!platform_note.empty()) s += " - " + platform_note;
    return s;
}

// ---- the own give-way (step 3; MEM-11, ARCH 5.7's table) ---------------------------------------------------

// The dedicated give-way's one rule (ARCH 5.7: "internal give-way - same, by retagging locked
// chunks; nothing unpinned").  Foreign give-back (MEM-9) is OFF in dedicated - the pressure thread
// is not started (generate.cpp gates the qe4 give-way and the host-pressure stage on the mode;
// p3-foreign-pressure's Broker::external_pressure is "shared mode only") - and the give-way
// between OUR OWN owners moves LOCKED chunks by retag: the Ledger moves a committed chunk's owner
// and conversation without unpinning it (Ledger::retag), and dedicated mode never unpins.  The
// unused guarantee is backed but LENT to evictables by retag (ARCH 5.7: "experts use it until K/V
// needs it") - experts' locked chunks retag to kv when K/V needs the room, and back when it does
// not.  This is the entry point the engine's own give-way calls in dedicated mode; the HostArena's
// sub-allocation retag (host_arena.hpp's retag) rides the same rule for the arena's chunks.
// Returns Ledger::retag's answer: false when the chunk is unknown or the tag's dev/node contradict
// the chunk's (a retag never moves memory between devices or nodes).
inline bool retag_give(saguaro::mem::Ledger& ledger, saguaro::mem::ChunkId chunk,
                       const saguaro::mem::Tag& to) {
    return ledger.retag(chunk, to);
}

}  // namespace strata::core