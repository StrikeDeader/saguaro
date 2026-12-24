// include/saguaro_qfn/core/load_plan.hpp - p3-plan-at-load (1.4 P3 item 1; SPEC CTX-3, CTX-3a, MEM-4, MEM-10,
// ERR-12; ARCH 5.2): the plan at load - the P2 planner (saguaro::mem, runtime/mem/include/saguaro/mem/
// planner.hpp, the P2-integrated home) behind the engine's load, over the facts the engine probes and the
// demand the loaded pack gives.
//
// THE RULE (Ken 12-16, ref/DECISIONS-ken-p3.md, overriding the "stop on invalid" of the P3 brief's text):
// an over-allocated context is NEVER refused - at load or in setup.  The config loads; the load line warns
// with the numbers, /metrics and /health carry over_allocated (the engine's INFO line, which the server
// reads into the engine's facts), and the Monitor page shows the red unbacked segment and the top notice
// (1.3.11's ctx-bar-unbacked / ctx-overalloc-notice).  Refused at load is ONLY the model that physically
// cannot run - the weights that must stay (plus the vision loan, D-031) do not fit a card's capacity after
// the named overheads and the user's caps (PLAT-5: refuse only what physically cannot run) - and that
// refusal is the one ERR-12 config_invalid line with the numbers, before the weights load (ERR-12, CTX-3).
// force_config is withdrawn (Ken 12-17, p3-force UPDATE 1, D-041): over-allocation is reported, never
// forced - an invalid plan warns and flags (the planner's over-allocation report: guaranteed, configured,
// short_by, pin_failed), it does not stop.
//
// Pure arithmetic and text: no GPU, no I/O, no allocation beyond the result (the kv_ctx_guarantee.hpp
// pattern, unit-testable on a CPU - src/core/load_plan_test.cpp).  The probes that fill saguaro::mem::
// MachineFacts (the cudaMemGetInfo totals, /proc/meminfo, the cgroup limit, the NUMA nodes, the TTM
// pages_limit, the Metal figures) and the demand the pack's manifest and the loaded tensors give live at
// the caller (generate.cpp); this header holds the verdict, the lines and the constants they share, so the
// CPU test pins them without a card.
#pragma once

#include "saguaro/mem/planner.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace strata::core {

// ---- the verdict (the manager's rule, above) -------------------------------------------------

/// What the load does with the plan: print it (valid), warn and flag it and go on (over-allocated), or
/// stop with the ERR-12 line (the model physically cannot run).
enum class LoadVerdict {
    kValid,                 // the guarantee physically exists: the load prints the plan table (OBS-4)
    kOverAllocated,         // the guarantee does not fit: the load WARNS with the numbers, FLAGS it, goes on
    kPhysicallyInfeasible,  // the weights that must stay do not fit: the load stops (ERR-12 config_invalid)
};

/// The physical-fit test - and nothing else refuses.  A card's must (its share of the weights that must
/// stay plus, on card 0, the vision loan, D-031) past its capacity after the named overheads and the
/// user's vram_cap_mib (MEM-10); on Apple's one pool the same test is the pool's.  A plan with no device
/// lines at all (the facts are wrong) is never a refusal: it reads as over-allocated, the warn-and-go
/// side - the load of a box the probe could not read goes on as 1.3.10 did.
inline LoadVerdict load_verdict(const saguaro::mem::PlanResult& r) {
    for (const saguaro::mem::DeviceLine& dl : r.devices)
        if (dl.must > dl.capacity) return LoadVerdict::kPhysicallyInfeasible;
    return r.valid ? LoadVerdict::kValid : LoadVerdict::kOverAllocated;
}

// ---- the named overhead constants (D-007, MEM-3) ----------------------------------------------

/// The engine's activation buffers, per card: 1.4 GiB - qfn_fit.py's ACTIVATIONS_GIB (measured on the
/// 9070 XT box), the figure the production fixtures carry.  load_overheads.hpp's meter measures the real
/// deltas at load (driver context, BLAS workspaces, graph pools, comm, vision, drafter); nothing calls the
/// meter yet (P2 item 4 wires the Ledger into the engine), so the plan charges this constant beside the
/// reserve until the measured rows exist - the same stop the fixtures make (their overhead_device is this
/// plus the 700 MiB reserve, 2237241754 B exactly).
inline constexpr uint64_t kActivationOverheadBytes = 1503238554ull;

/// The named overheads charged per card at load: the activations above plus the reserve the setup keeps
/// free beside the expert cache (--vram-reserve-mib, 700 by default).  The host side stays 0 until P2
/// item 4 measures it (the fixtures carry none).
inline uint64_t named_overhead_device_bytes(uint64_t vram_reserve_mib) {
    return kActivationOverheadBytes + vram_reserve_mib * saguaro::mem::kMiB;
}

// ---- the lines --------------------------------------------------------------------------------

namespace load_plan_detail {

using saguaro::mem::planner_detail::gib;
using saguaro::mem::planner_detail::num;

/// The failing lines, one per device / node / kind that is short: "device 0: need X, have Y".
inline void short_lines(const saguaro::mem::PlanResult& r, std::string& s, bool& first) {
    auto sep = [&first, &s] {
        if (!first) s += "; ";
        first = false;
    };
    if (r.unified) {
        for (const saguaro::mem::DeviceLine& dl : r.devices)
            if (!dl.ok) {
                sep();
                s += "unified pool: need " + gib(dl.need) + ", have " + gib(dl.have);
            }
        return;
    }
    for (const saguaro::mem::DeviceLine& dl : r.devices)
        if (!dl.ok) {
            sep();
            s += "device " + num(static_cast<uint64_t>(dl.id)) + ": need " + gib(dl.need) + ", have " + gib(dl.have);
        }
    for (const saguaro::mem::NodeLine& nl : r.nodes)
        if (!nl.ok) {
            sep();
            s += "node " + num(static_cast<uint64_t>(nl.id)) + ": need " + gib(nl.need) + ", have " + gib(nl.capacity);
        }
    if (r.pinned_need > r.host_pinned_capacity) {
        sep();
        s += "pinned total: need " + gib(r.pinned_need) + ", have " + gib(r.host_pinned_capacity);
    }
}

}  // namespace load_plan_detail

/// The ERR-12 config_invalid line (CTX-3, ERR-12): ONE line with the numbers - need vs have per device,
/// per node and the pinned total, the largest term, and the suggestions (the largest G at this context,
/// the largest context at this G, the nearest pair) when any G or context saves it.  This is the physical
/// stop's line: the weights that must stay do not fit, and when no suggestion exists the line says so
/// (lowering G or the context cannot help - the weights themselves are the shortfall).
inline std::string config_invalid_line(const saguaro::mem::PlanResult& r) {
    using namespace load_plan_detail;
    std::string s = "config_invalid: the plan does not close - ";
    bool first = true;
    short_lines(r, s, first);
    s += "; largest term: " + (r.largest_term.empty() ? std::string("unknown") : r.largest_term);
    if (r.suggestions.max_g || r.suggestions.max_context) {
        s += "; suggestions (CTX-3: lower G, lower context, or both): largest G at this context " +
             (r.suggestions.max_g ? num(r.suggestions.max_g) : std::string("none")) + ", largest context at this G " +
             (r.suggestions.max_context ? num(r.suggestions.max_context) : std::string("none")) + ", nearest pair " +
             (r.suggestions.pair_g ? num(r.suggestions.pair_g) + " x " + num(r.suggestions.pair_context)
                                   : std::string("none"));
    } else {
        s += "; no G or context saves it - the weights that must stay do not fit (lower vram_cap_mib / "
             "ram_cap_mib, or run the model where it fits)";
    }
    return s;
}

/// The over-allocation warning's numbers (the load warns and goes on - Ken 12-16): the guarantee asked
/// for, the room the machine has for it, where the shortfall is largest, and the way out.  The flag
/// (/metrics, /health: overallocated) is the caller's INFO line; this is the log's numbers beside it.
/// p3-force UPDATE 1 (Ken 12-17, D-041): the engine's load prints the planner's table with the one
/// OVER-ALLOCATED: foot line instead of this WARNING - this line stays the header's tested numbers for
/// the callers that want them (its CPU test pins it).
inline std::string over_allocated_line(const saguaro::mem::PlanResult& r) {
    using namespace load_plan_detail;
    std::string s = "the guarantee of " + num(r.g) + " x " + num(r.max_context) + " does not fit the machine - ";
    bool first = true;
    short_lines(r, s, first);
    s += "; largest term: " + (r.largest_term.empty() ? std::string("unknown") : r.largest_term) +
         "; the load goes on (the config loads, flagged over_allocated); lower --max-context, the "
         "conversations at once (full_context_conversations / parallel), or the caps to make it guaranteed";
    return s;
}

/// OBS-4's guaranteed line: what the load proved the machine holds.
inline std::string guaranteed_line(const saguaro::mem::PlanResult& r) {
    using namespace load_plan_detail;
    return "guaranteed " + num(r.g) + " x " + num(r.max_context) +
           " (the plan's guarantee physically exists in the machine's VRAM + RAM: weights must-stay " +
           gib(r.weights_must) + ", K/V " + gib(r.kv_total) + " at full context x conversations, the named overheads charged)";
}

// ---- the fact parsers (pure; the sysfs / driver readers are the caller's) ----------------------

/// The first nonnegative integer in `text`, skipping to its first digit; false when there is none.
/// The shared shape of the four readers below: a sysfs / procfs file's content is one number (sometimes
/// with a label and a unit), and a malformed or absent figure reads as 0 - unknown, never a wrong number.
inline bool first_uint(const std::string& text, uint64_t& out) {
    const char* p = text.c_str();
    while (*p != '\0' && (*p < '0' || *p > '9')) ++p;
    if (*p == '\0') return false;
    uint64_t v = 0;
    while (*p >= '0' && *p <= '9') {
        if (v > (std::numeric_limits<uint64_t>::max)() / 10) return false;  // absurd: not a memory figure
        v = v * 10 + uint64_t(*p - '0');
        ++p;
    }
    out = v;
    return true;
}

/// A meminfo file's "MemTotal:" line (kB) -> bytes; 0 when absent or malformed.  Serves both /proc/
/// meminfo and /sys/devices/system/node/nodeN/meminfo (the node's line carries the same key).
inline uint64_t parse_meminfo_total(const std::string& text) {
    const size_t at = text.find("MemTotal:");
    if (at == std::string::npos) return 0;
    uint64_t kb = 0;
    if (!first_uint(text.substr(at + 9), kb) || kb > (uint64_t(1) << 36)) return 0;  // > 64 PiB: not RAM
    return kb * 1024;
}

/// TTM's pages_limit (the page count; CTX-3a: ROCm's DMA-pinned host memory is at most it) -> the page
/// count, 0 when absent, malformed or zero (unknown - the caller leaves the limit 0 and the planner does
/// not bind on it).  The caller multiplies by the page size.
inline uint64_t parse_ttm_pages_limit(const std::string& text) {
    uint64_t pages = 0;
    if (!first_uint(text, pages)) return 0;
    return pages;
}

}  // namespace strata::core