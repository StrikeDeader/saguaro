// include/saguaro_qfn/obs/batch_stall.hpp - the batch stall detector, the stall report and the adaptive-tier readers that
// lived in generate.cpp's anonymous namespace (P4 item 1's ninth unit, PLAN-p4-unit-9: the map's R08 + R21's obs
// half - BatchStallWatch / BatchStallPhase, stall_report, adapt_nowait / adapt_lag / adapt_overlap / adapt_evict_sync,
// and the two #2065 globals stall_report prints).
//
// Moved from engines/qfn/src/program/generate.cpp; generate.cpp includes this and calls through.  Host only: no
// model, no GPU, no device call - the clock reads, the env reads and the stdio are the whole of it (the map's
// section 7: "host-only", "GPU owed: none").  This is what makes the stall types visible outside generate.cpp:
// unit-7's struck R62 pipe_drain was "BatchStallWatch/BatchStallPhase are generate.cpp's anonymous-namespace types
// - not visible from sched/"; they are now a header + namespace (strata::obs) any TU can include.
//
// SwapHome stays in generate.cpp: it carries a cudaStream_t (a device type, unavailable in a CPU-only build) and is
// consumed only by generate.cpp's device-side resident_stage_swaps; the map scopes R08 as "obs/ + exec/", the
// device half being exec/'s, and keeping it out keeps this unit host-only (the map's assessment) and the CPU build
// meaningful.  mem_mark / res_check / res_patch_pairs / res_pairs_alloc stay too (the map: device, experts/ later).
//
// The moved items were types / free functions / file-scope globals in generate.cpp's anonymous namespace; here they
// are strata::obs.  Two adaptations the header's external linkage forces (REPORT-p4-unit-9.md lists them): the
// stall_report / adapt_* declarations here carry the definitions' signatures, the bodies are in batch_stall.cpp
// verbatim; g_req_vram_free_mib is an extern declaration here and its {-1} definition in the cpp; kVramSafeMib gains
// `inline` (a header-defined constant).  The bodies, the structs and the comments are the moved ones, verbatim.
#pragma once

#include "saguaro_qfn/core/progress.hpp"         // strata::core::ProgressStage (BatchStallPhase, hang-2111)
#include "saguaro_qfn/core/vram_policy.hpp"      // strata::core::vram::safe_floor_mib (kVramSafeMib)
#include "saguaro_qfn/program/stall_watch.hpp"   // strata::program::stall_warn_ms / stall_due / gap_anchor_after_admit (BatchStallWatch)

#include <atomic>      // std::atomic (g_req_vram_free_mib)
#include <chrono>      // std::chrono::steady_clock (Clock, BatchStallWatch's time_point)
#include <cstdint>     // int64_t, uint64_t
#include <cstdio>      // std::FILE (stall_report), std::fprintf/stderr (BatchStallWatch::check)
#include <cstdlib>     // std::getenv (BatchStallWatch's warn_ms default)
#include <functional>  // std::function (BatchStallWatch::decoding)

namespace strata::obs {

// BatchStallWatch's clock.  generate.cpp keeps its own `using Clock` for the rest of the file (the timer helpers at
// its cpu_ms accumulators); this is the moved type's, so the struct body stays verbatim.
using Clock = std::chrono::steady_clock;

// PLAN-no-hard-stalls step 2: the batch stall detector.  A hard stall is a stretch where NO batch window ran while
// slots were decoding - every slot decoding nothing for seconds because one operation on the serve loop held it.  The
// engine wraps each operation that can hold the loop in a BatchStallPhase (a scope guard naming it); on its way out the
// guard asks the watch whether the gap since the last batch window has passed SAGUARO_STALL_WARN_MS (default 1500 ms)
// while slots were decoding, and if so says one line naming the operation that held the loop:
//     saguaro batch: stall <N> ms: <the step that held the loop>
// so every future stall names its cause in the log instead of leaving a silent gap (mangonel 12-07 11:42:32: a 6.2 s
// all-card-idle gap no line explained).  The first wrapped operation whose exit leaves the gap over the bar is the one
// that held it (the ones before it exited under the bar); one line per stall, quiet until the next window resets it.
// Exact and cheap (a couple of clock reads per operation): it never changes a token.  SAGUARO_STALL_WARN_MS=0: off.
struct BatchStallWatch {
    int64_t warn_ms = strata::program::stall_warn_ms(std::getenv("SAGUARO_STALL_WARN_MS"));
    Clock::time_point last_window{};
    bool armed = false;    ///< a batch window has completed (before the first, the gap is meaningless)
    bool said = false;     ///< this stall was already named (one line per stall)
    std::function<bool()> decoding;   ///< whether slots were decoding; null until the slots exist (nothing to stall)
    /// A batch window completed: the gap and the one-line latch reset.
    void window_done(Clock::time_point t) { last_window = t; armed = true; said = false; }
    /// A new answer is admitted (PLAN gate-read-stall (a)): `was_idle` - no slot decoding and nothing in flight
    /// until it - restarts the gap from the admission: the stretch since the last window was the workload's
    /// pause, which is not a stall (CORRECTION 12-08 13:10: the gate's 55,871 / 113,306 / 10,051 ms gaps were
    /// exactly this, counted against the first wrapped operation to exit after the next admission).  The one-line
    /// latch restarts with it: the pause ended the stall period, so the next one is a new one and gets its line.
    void answer_admitted(Clock::time_point t, bool was_idle) {
        if (warn_ms <= 0) return;   // (the detector is off: nothing to keep)
        last_window = strata::program::gap_anchor_after_admit(last_window, t, was_idle);
        if (was_idle) said = false;
    }
    /// A wrapped operation is on its way out: say the line if a stall is due now.
    void check(const char* phase) {
        if (warn_ms <= 0 || !armed) return;   // (off, or no window has run yet: the gap means nothing)
        const bool dec = decoding ? decoding() : false;
        const double gap = std::chrono::duration<double, std::milli>(Clock::now() - last_window).count();
        if (strata::program::stall_due(gap, dec, said, warn_ms)) {
            said = true;
            std::fprintf(stderr, "saguaro batch: stall %.0f ms: %s\n", gap, phase);
            std::fflush(stderr);
        }
    }
};
struct BatchStallPhase {   // the scope guard: names the operation that holds the loop on its way out
    BatchStallWatch& w;
    const char* phase;
    strata::core::ProgressStage stage;   // hang-2111: and in the watchdog's stall report while it holds it
    explicit BatchStallPhase(BatchStallWatch& watch, const char* name) : w(watch), phase(name), stage(name) {}
    ~BatchStallPhase() { w.check(phase); }
};

/// #2065: the VRAM free when the current request began (-1 before the first); the stall report prints it, because a
/// card this full is the one measured cause of a window that never finishes (the driver pages GPU memory).
extern std::atomic<int64_t> g_req_vram_free_mib;   // definition in batch_stall.cpp

// WDDM pages instead of failing (docs/DETAILS.md, the sysmem fallback): the line #2065 fell below.  P124x: the
// one source of the figure - vram_policy.hpp's floor is what the expert cache now also sizes against.
inline constexpr int64_t kVramSafeMib = strata::core::vram::safe_floor_mib();

void stall_report(std::FILE* f, uint64_t layers_during);

bool adapt_nowait();
int adapt_lag();
bool adapt_overlap();
bool adapt_evict_sync();

}  // namespace strata::obs