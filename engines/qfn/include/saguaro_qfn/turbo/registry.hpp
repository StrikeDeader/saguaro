// include/saguaro_qfn/turbo/registry.hpp - the turbo registry that lived in generate.cpp's file scope (P4 item 1's
// second unit: the map's M4, the turbo/ unit's first slice - the region no active P3/P5 branch touches and that
// needs no GPU).
//
// Moved VERBATIM from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-2; ref/ARCH-saguaro.md section 8.1's
// turbo/ unit): the per-request lossy options on the request line (the Turbo struct, the turbo_drop=/turbo_skip=
// parse, the drop and skip a request's reply routes with) and the layout's facts they read (the device residency
// table's presence, the RAM tier's mirror, the skip-bar counters).  generate.cpp includes this and calls through;
// nothing here reads a device, a kernel or a clock - the two env reads, the stdio refusals and the atomics are
// the whole of it - so the unit test runs on the CPU alone.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace strata::turbo {

// PLAN-turbo-live: the per-request lossy options on the request line: `turbo_drop=N` (the reply's decode windows route
// with the top-k minus N experts, renormalised: SessionState::turbo_drop, native_router.hpp) and `turbo_skip=ssd|ram`
// (a pick the row's tier leaves out is its top-1 at weight 0 like a dropped one: ram = anything not resident in VRAM,
// ssd = anything in neither VRAM nor the RAM tier; the row's top-1 always stays).  Absent = off: the request is exact.
struct Turbo {
    int drop = 0;     // 0 = off, else 1..9 (the router's k is 10)
    int skip = 0;     // the wire value: 0 off, 1 ssd, 2 ram (saguaro_qfn/program/turbo_skip.hpp; the kernel bar is turbo_skip_of's)
    bool off() const { return drop == 0 && skip == 0; }
};

/// One `key=value` pair of the request line: turbo_drop / turbo_skip (any other key leaves the Turbo alone).
void turbo_key(Turbo& t, const std::string& key, const char* val);

/// SAGUARO_ROUTE_PRIOR / SAGUARO_ROUTE_RESIDENT re-pick the top-10 after the router, which would undo a Turbo cut.
bool turbo_repick_on();

/// The drop a request's reply routes with (0 with a re-pick on: said once).
int turbo_drop_of(const Turbo& t);

/// Set once the engine runs with the device residency table the skip reads (main, after the cache's table).
extern bool g_turbo_res;

/// What the RAM LAYOUT says about skip=ssd (main, once the expert source is settled): 0 = no reliable RAM-tier
/// fact (plain mmap / page cache: said once, the request runs exact), 1 = the engine holds every expert in RAM
/// (a no-op, said once), 2 = the resident RAM mode: the compact copy is the tier's fact, mirrored on the device.
extern int g_turbo_ssd;

/// Is anything asking the kernels to skip right now, and could their skipped-pick counts still sit in the device
/// usage table?  fold_skip_usage reads them at every adaptive round; with turbo idle there is nothing to read,
/// and a synchronising D2H per round (that waits on the legacy stream) must not touch a skipping-off engine
/// (REVIEW-RESULT finding 5).  g_turbo_skip_live: requests routing with a skip bar (a lost decrement only keeps
/// the fold running as it did before the gate); g_turbo_skip_dirty: set when one starts, cleared by the fold
/// that drains the table once none is live.
extern std::atomic<int64_t> g_turbo_skip_live;
extern std::atomic<bool> g_turbo_skip_dirty;

/// The kernel bar a request's reply routes with (saguaro_qfn/program/turbo_skip.hpp: 1 = the wire's ram, 2 = the wire's
/// ssd - the wire value does NOT ride to the kernels untranslated): off beside a re-pick or without the residency
/// table; ssd only where the layout mirrors the RAM tier.  Each refusal said once, and the request runs exact.
int turbo_skip_of(const Turbo& t);

}  // namespace strata::turbo