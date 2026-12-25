// runtime/mem/pressure.hpp - the `pressure` thread (p3-foreign-pressure, PLAN-migration P3 item 11;
// ref/ARCH-saguaro.md 2.1's `pressure` row + 5.3 + 5.7; SPEC MEM-9, MEM-10, SCHED-11; D-008, D-038).
//
// ONE PATH for give-back to other programs (MEM-9: "shared mode, the default. Give-back to another
// process uses the MEM-7 table (one mechanism)"): this file is the SENSING and DECIDING half - the
// foreign-use samples and the asks; the Broker (broker.hpp) is the GIVING half, and the serve loop
// carries the asks from one to the other. The pressure thread NEVER touches the device: it samples
// through the injected readers below (the runtime's are card-use queries, /proc reads and, on the
// Mac, macOS's pressure level - MU-3, mac_pressure.hpp; the CPU test's are fakes), decides, and
// POSTS a PressureRequest to the serve loop's queue - the give runs
// on the serve thread at a quiet point, through Broker::external_pressure (ranks 1..7, never a
// refusal), and the regrow (K/V first, then experts, D-008) through Broker::regrow when the memory
// is back.
//
// THE FOREIGN FIGURE (the plan's "foreign VRAM = card use - our own"): per card, the platform's
// figure for the WHOLE card minus this process's own use. P2 item 3's ProcessUse is the own-use
// source per platform (reconcile.hpp): NVML per-process on Linux NVIDIA (exact), DRM fdinfo
// `drm-memory-vram` on Linux AMD (exact), task_vm_info.phys_footprint once on the Mac (unified,
// approximate), the cudaMemGetInfo/hipMemGetInfo delta on Windows (approximate, warn). The exact
// Linux per-process sources land with the gate wiring (P2 item 5); until then the runtime's own-use
// figure is the Ledger's per-device view (every routed allocation recorded - mem_route.hpp), which
// is this process's device use to the byte the Ledger saw. Whatever fills it, the figure below is
// the same subtraction and the same decisions.
//
// THE HOST FIGURE (the plan's "host from PSI/MemAvailable"): /proc/pressure/memory's "some avg10"
// and MemAvailable under the cgroup limits (the readers are the engine's - park::psi_some10 and
// detail::host_available_memory; the Mac's is the memory guard's available). The FLOOR CHECK counts
// the process's own pinned host bytes (the plan's item A: "Pinned host memory is the real Linux OOM
// risk (it cannot swap) - count it in the floor check"): pinned pages cannot be reclaimed by the
// kernel, so they are NOT credited back the way park_policy's pressure_need credits its own pinned
// tier - a box whose available sits under the floor is under pressure however much of it is pinned,
// and the give order below starts with the pinned bytes (the expert RAM tier).
// rocm-pressure-swap adds the two signals MemAvailable cannot carry (the section "swap-out and TTM"
// below): the kernel's swap-out over a short window, and on ROCm the TTM-backed total near TTM's
// global limit. Either presses the host and runs the same give order.
//
// THE HOST GIVE ORDER (the plan's item A - the same table as VRAM, never refusing and never ending
// a running answer): (1) the expert RAM tier gives way (its bytes are re-read from disk later),
// (2) idle conversations park to disk (the session dir holds them), (3) a growing conversation's
// NEW K/V host copy goes to ordinary swappable memory instead of pinned (slower, alive). Take back
// when the pressure ends - the tier's offer regrows it (ExpertRamEvictable::offer), the parked
// conversations restore through the session path on their next turn, and new K/V host copies pin
// again once the floor is clear.
//
// THE WAIT REASONS (SCHED-11: "Waiting is visible. Stream heartbeats carry queue position and the
// wait reason"): the serve loop's heartbeats carry kWaitReasonGame while a foreign process holds
// the card and the table has given all it can (the plan's "BWAIT game" - BPAUSE cause game arrives
// with p3-pause-engine's call once merged), and kWaitReasonCardInUse while the model is unloaded
// and a foreign process holds the card (D-038: the request waits and the load starts by itself when
// memory frees - the server's CARD_IN_USE clause; no load happens while the foreign process holds
// the memory, the game wins).
//
// SHARED MODE ONLY (MEM-11, ARCH 5.7: "foreign pressure | MEM-9 give-back via the table; game wins
// on mortar | off (`pressure` thread not started)"): dedicated mode never starts this thread -
// start() returns false and nothing is posted. The 600 s idle unload (MEM-10) is the server's and
// stays whatever this thread does.
//
// Header-only and pure like the rest of runtime/mem (ARCH 0's library rule): the decisions are
// functions over the sampled figures (the CPU test drives them with synthetic samples and a
// gpu::fake foreign process - no /proc, no card), and the thread is a 1 Hz wrapper over beat().
#pragma once

#include "saguaro/mem/mac_pressure.hpp"
#include "saguaro/mem/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace saguaro::mem {

// ---- the wait reasons (SCHED-11's heartbeats carry them; D-038's unloaded clause) -----------------

// The heartbeat reason while a foreign process holds the card and the table has given all it can
// (MEM-9: the game wins; the plan's "BWAIT game"). The server's pause accounting keys on it
// (saguaro_pause_seconds_total{cause="game"}).
inline constexpr const char* kWaitReasonGame = "game";
// The heartbeat reason of a request arriving while the model is unloaded and a foreign process
// holds the card (D-038: it waits and the load starts by itself when memory frees).
inline constexpr const char* kWaitReasonCardInUse = "card in use by another program";

// ---- the device figures (MEM-9: foreign VRAM = card use - our own) ---------------------------------

// One card's use, sampled. `card_used` is the platform's figure for the WHOLE card (every process);
// `own_used` is this process's (P2 item 3's ProcessUse per platform - NVML per-process / DRM fdinfo
// exact on Linux, the Ledger's device view until the exact sources land, the mem_get_info delta
// labelled approximate on Windows). `valid` false: the source gave no figure - unknown is not
// pressure (the same rule host_pressure.hpp's nullopt terms carry).
struct DeviceUseFigures {
    int dev = kNoDevice;
    uint64_t card_used = 0;
    uint64_t own_used = 0;
    bool valid = false;
};

// The foreign bytes on one card: card use minus our own, clamped at 0 (a foreign process freeing
// memory, or a figure that moved under us, never goes negative).
inline uint64_t foreign_device_bytes(const DeviceUseFigures& f) {
    if (!f.valid) return 0;
    return f.card_used > f.own_used ? f.card_used - f.own_used : 0;
}

// The bytes the table should give back on one card this round (MEM-9's "give back everything
// evictable", in the bounded rounds QEngine proved on mortar: at most `step_bytes` a round, the
// serve loop's quiet settles carrying the rest). The card keeps `reserve` bytes free - the engine's
// own working slack (its VRAM floor, the driver's paging line; generate.cpp sets it to the qe4
// trigger, SAGUARO_VRAM_GIVEWAY_MIB) - and the ask is how far a foreign process has taken the free
// bytes UNDER that reserve (reserve - free), capped by the step, but ONLY while a foreign process is
// on the card: our own use growing into the reserve is the planner's business, not the give-way's.
// 0 when the card is ours (no foreign bytes) or the reserve stands (free at or above the reserve).
// This is qe4's vram_giveway::shrink_ask restated on the card-use figure (free = total - card_used);
// the give-way tops the card back up toward the reserve, the game winning the bytes it took.
inline uint64_t device_pressure_want(const DeviceUseFigures& f, uint64_t card_total, uint64_t reserve,
                                     uint64_t step_bytes) {
    if (!f.valid || card_total == 0) return 0;
    if (foreign_device_bytes(f) == 0) return 0;   // the card is ours: the planner's business, not the give-way's
    const uint64_t free_bytes = card_total > f.card_used ? card_total - f.card_used : 0;
    if (free_bytes >= reserve) return 0;          // the reserve stands: free is at or above the card's free reserve
    const uint64_t shortfall = reserve - free_bytes;   // how far under the reserve the foreign process has taken it
    return step_bytes > 0 ? std::min(step_bytes, shortfall) : shortfall;
}

// A give's bytes count as answered when the card's use fell by at least a quarter of them since the
// round posted (qe4's give_was_answered rule, on the samples - vram_giveway.hpp's, restated): a
// chunk release really frees, so use NOT falling says another hand took the bytes straight back, and
// asking again only strips the cache in a tug-of-war (the failure P125y c3 paid for on the host
// side). `card_used_before` is the figure of the beat that posted `want`; `card_used_now` the next
// beat's.
inline bool pressure_answered(uint64_t want, uint64_t card_used_before, uint64_t card_used_now) {
    if (want == 0) return true;
    const uint64_t fell = card_used_before > card_used_now ? card_used_before - card_used_now : 0;
    return fell >= want / 4;
}

// How many unanswered rounds in a row stop the asking (qe4's two-round rule: the card is not asked
// again until the pressure clears).
inline constexpr int kUnansweredRoundsToStop = 2;

// ---- the host figures (the plan's item A: PSI / MemAvailable, pinned counted) ----------------------

// The host's memory state, sampled. Every term optional: unreadable is unknown (nullopt), never
// zero - a box without PSI is not a box without pressure (host_pressure.hpp's rule, restated).
// `own_pinned` is this process's pinned host bytes: they cannot swap, so they count IN the floor
// check (never credited back - the plan's item A).
struct HostUseFigures {
    std::optional<uint64_t> available;   // MemAvailable under the cgroup limits (Linux); the memory guard's available (Mac)
    std::optional<double> psi_some10;    // /proc/pressure/memory "some avg10"; nullopt: the kernel has no PSI
    // p40-g1: the same file's "some total=" (stalled microseconds since boot). Given, the monitor's PSI
    // share is this counter's rise over its own beats (PsiWindow) instead of avg10, which still carries the
    // engine's own load for tens of seconds after it. nullopt: avg10 decides, as before.
    std::optional<uint64_t> psi_some_total_us;
    uint64_t own_pinned = 0;             // this process's pinned host bytes (the floor check counts them)
    // rocm-pressure-swap: the kernel's pswpout since boot, in bytes (/proc/vmstat x the page size). A
    // cumulative counter - the monitor turns it into "bytes swapped out in the last window". nullopt: no
    // counter (not Linux, or unreadable) - the swap-out bar then cannot fire.
    std::optional<uint64_t> swap_out_total;
    // rocm-pressure-swap, ROCm: TTM's global page limit (pages_limit x the page size) and the TTM-backed
    // bytes every client holds now (the sum of amdgpu's mem_info_gtt_used over the cards - the desktop's
    // iGPU included: the limit is global). nullopt: not ROCm / unreadable - the TTM bar cannot fire.
    std::optional<uint64_t> ttm_limit;
    std::optional<uint64_t> ttm_used;
};

// The bars (the plan's "drops below a floor"; the numbers are bl31's - kPsiBar / kAvailableFloorBytes
// in saguaro_qfn/core/host_pressure.hpp, the machine's measured storm line - and the floor is the caller's
// to set: PressureMonitor::Config::host_floor defaults to it).
inline constexpr double kHostPsiBar = 10.0;
inline constexpr uint64_t kHostFloorBytes = 2ull << 30;

// The bytes the host table should give back (the bounded round): the shortfall under the floor, or
// 0 when the floor stands. The pinned figure does not enter the subtraction - MemAvailable already
// excludes the process's own pinned bytes (they are in use); it enters the CHECK's meaning: they
// cannot be reclaimed by the kernel, so the shortfall is real and the order below starts with them.
inline uint64_t host_short_by(const HostUseFigures& f, uint64_t floor = kHostFloorBytes) {
    if (f.available && *f.available < floor) return floor - *f.available;
    return 0;
}

// True when any READABLE signal says the host is short of RAM now (the same rule pressure_now
// carries: nullopt drops out of the OR; all unreadable is false - unknown is not pressure).
inline bool host_under_pressure(const HostUseFigures& f, uint64_t floor = kHostFloorBytes) {
    if (f.psi_some10 && *f.psi_some10 > kHostPsiBar) return true;
    return host_short_by(f, floor) > 0;
}

// ---- swap-out and TTM: the signals MemAvailable cannot carry (rocm-pressure-swap) ------------------
//
// mortar's CB2 run (12-18): swap rose 12 -> 25.9 GB in one 200 s window while MemAvailable ROSE 38.7 ->
// 52.3 GB, PSI stayed under its bar, and 24 GB stayed swapped after the engine exited - the kernel was
// moving OTHER programs (the desktop, Steam) out to disk while the box still "had" RAM, and neither bar
// above can see that: a page swapped out IS available memory a moment later. Ken's rule for shared mode
// (other programs come first, the box never swaps for us) needs the movement itself as a signal:
//   * swap-out: pswpout bytes inside a short window over a bar is pressure on its own (pswpin is left
//     out: our own registered pages faulting back in say nothing about who is being pushed out);
//   * TTM (ROCm): hipHostMalloc pages and every GTT buffer of every amdgpu client count against ONE
//     global page limit (half the RAM by default); past it the kernel swaps buffer objects out - the
//     desktop's first. The TTM-backed total within a margin of the limit is pressure, and a NEW
//     TTM-counted allocation that would cross the margin is not admitted (ttm_admit).
// Both drop out when unreadable (nullopt): unknown is not pressure, the same rule as the bars above.

// The swap-out bar: 64 MiB pushed out within the window. A calm box swaps nothing out; mortar's storm
// moved 5.8 GB in 30 s and 13 GB in 90 s - two orders above it. (Config::swap_out_bar_bytes; 0 = off.)
inline constexpr uint64_t kHostSwapOutBarBytes = 64ull << 20;
inline constexpr double kHostSwapOutWindowS = 10.0;

// The bytes swapped out inside the last `window_s` seconds, from a cumulative counter sampled once a
// beat. The first sample and a counter that went backwards (a reset) count nothing. Pure: the caller
// feeds (seconds, counter) pairs; the test feeds synthetic ones.
class SwapOutWindow {
public:
    explicit SwapOutWindow(double window_s = kHostSwapOutWindowS) : window_s_(window_s) {}

    // Add a sample; returns the bytes swapped out within the window ending at `t_s`.
    uint64_t push(double t_s, uint64_t total) {
        if (!samples_.empty() && total < samples_.back().second) samples_.clear();   // counter reset
        delta_ = samples_.empty() ? 0 : total - samples_.back().second;
        samples_.emplace_back(t_s, total);
        // keep exactly one sample at or before the window's start: the difference is then the window's bytes
        while (samples_.size() > 2 && samples_[1].first <= t_s - window_s_) samples_.erase(samples_.begin());
        return recent();
    }
    uint64_t recent() const {
        if (samples_.size() < 2) return 0;
        return samples_.back().second - samples_.front().second;
    }
    // The bytes swapped out since the previous sample (what is NEW this beat; the window repeats it).
    uint64_t last_delta() const { return delta_; }
    void clear() {
        samples_.clear();
        delta_ = 0;
    }

private:
    double window_s_;
    uint64_t delta_ = 0;
    std::vector<std::pair<double, uint64_t>> samples_;
};

// p40-g1: the PSI share ("some", percent of wall time) over the last `window_s` seconds of the monitor's
// OWN beats, from the cumulative "total=" counter. avg10 is a decaying average with no start: on Paul's
// 32 GB P40 box the first beat after the load read it over the bar from the load's own reclaim stalls
// (available 16 GB, nothing foreign running), the host give order emptied the expert RAM tier and took it
// back seconds later - 2 of 5 fresh loads, each answering greedy prompts differently (G1, beta.10).
// The first sample, and a counter that went backwards, give nullopt (unknown: no PSI term this beat).
inline constexpr double kHostPsiWindowS = 10.0;

class PsiWindow {
public:
    explicit PsiWindow(double window_s = kHostPsiWindowS) : window_s_(window_s) {}

    std::optional<double> push(double t_s, uint64_t total_us) {
        if (!samples_.empty() && (total_us < samples_.back().second || t_s <= samples_.back().first))
            samples_.clear();
        samples_.emplace_back(t_s, total_us);
        while (samples_.size() > 2 && samples_[1].first <= t_s - window_s_) samples_.erase(samples_.begin());
        if (samples_.size() < 2) return std::nullopt;
        const double span_us = (samples_.back().first - samples_.front().first) * 1e6;
        const double stalled = static_cast<double>(samples_.back().second - samples_.front().second);
        return std::min(100.0, 100.0 * stalled / span_us);
    }

private:
    double window_s_;
    std::vector<std::pair<double, uint64_t>> samples_;
};

// The TTM margin kept free under the limit: a sixteenth of it, at least 2 GiB (mortar: 45.9 GiB limit
// -> 2.9 GiB). The desktop's GTT growth (a game starting, a browser tab) lands in it without a swap.
inline uint64_t ttm_margin_bytes(uint64_t limit) {
    const uint64_t floor = 2ull << 30;
    return std::max<uint64_t>(floor, limit / 16);
}

// How far the TTM-backed total stands past (limit - margin); 0 when the margin stands or unknown.
inline uint64_t ttm_short_by(const HostUseFigures& f, uint64_t margin) {
    if (!f.ttm_limit || !f.ttm_used || *f.ttm_limit == 0) return 0;
    const uint64_t line = *f.ttm_limit > margin ? *f.ttm_limit - margin : 0;
    return *f.ttm_used > line ? *f.ttm_used - line : 0;
}

// A NEW TTM-counted allocation of `bytes` (hipHostMalloc) fits: the total after it stays at or under
// (limit - margin). Unknown figures admit (nothing to judge by - the driver's own limit still binds).
inline bool ttm_admit(std::optional<uint64_t> limit, std::optional<uint64_t> used, uint64_t bytes,
                      uint64_t margin) {
    if (!limit || !used || *limit == 0) return true;
    const uint64_t line = *limit > margin ? *limit - margin : 0;
    return *used <= line && bytes <= line - *used;
}

// Why the host is pressed, in the order the log names it (the first that holds).
enum class HostCause : uint8_t { none = 0, floor, ttm, swap_out, psi };

inline const char* host_cause_name(HostCause c) {
    switch (c) {
        case HostCause::floor: return "floor";
        case HostCause::ttm: return "ttm";
        case HostCause::swap_out: return "swap_out";
        case HostCause::psi: return "psi";
        default: return "none";
    }
}

struct HostBars {
    uint64_t floor = kHostFloorBytes;
    uint64_t swap_out_bar = kHostSwapOutBarBytes;   // 0: the swap-out signal off
    uint64_t ttm_margin = 0;                        // 0: ttm_margin_bytes(limit)
};

// The cause, given the figures and the bytes swapped out in the window (SwapOutWindow::push).
inline HostCause host_pressure_cause(const HostUseFigures& f, const HostBars& bars, uint64_t swapped_out) {
    if (host_short_by(f, bars.floor) > 0) return HostCause::floor;
    if (f.ttm_limit && ttm_short_by(f, bars.ttm_margin ? bars.ttm_margin : ttm_margin_bytes(*f.ttm_limit)) > 0)
        return HostCause::ttm;
    if (bars.swap_out_bar > 0 && f.swap_out_total && swapped_out >= bars.swap_out_bar) return HostCause::swap_out;
    if (f.psi_some10 && *f.psi_some10 > kHostPsiBar) return HostCause::psi;
    return HostCause::none;
}

// One round's ask for `cause`: under the floor, the shortfall; past the TTM line, how far past it (both
// levels, re-asked each beat until they close); a swap-out round asks what the kernel pushed out SINCE
// THE LAST BEAT (`swapped_new`; the window only decides that the host is pressed - asking the window's
// total every beat would give the same bytes ten times), so a beat with no new swap-out asks nothing;
// PSI alone asks the step (REVIEW N1's rule). Capped by the bounded step.
inline uint64_t host_pressure_want(const HostUseFigures& f, const HostBars& bars, HostCause cause,
                                   uint64_t swapped_new, uint64_t step) {
    uint64_t want = 0;
    switch (cause) {
        case HostCause::floor: want = host_short_by(f, bars.floor); break;
        case HostCause::ttm:
            want = f.ttm_limit ? ttm_short_by(f, bars.ttm_margin ? bars.ttm_margin : ttm_margin_bytes(*f.ttm_limit)) : 0;
            break;
        case HostCause::swap_out:
            if (swapped_new == 0) return 0;
            want = swapped_new;
            break;
        case HostCause::psi: want = step; break;
        default: return 0;
    }
    if (want == 0) want = step;
    return step > 0 ? std::min(step, want) : want;
}

// ---- the host give order (the plan's item A - the same table as VRAM, one mechanism) ---------------

// The three host steps, cheapest and safest first; never refusing and never ending a running
// answer. The table walk covers step 1 through the Broker (the expert RAM tier is an Evictable -
// MEM-7 rank 5, expert_ram_tier); steps 2 and 3 are the serve loop's (the park path and the K/V
// host allocation's pin decision), in this order.
enum class HostGiveStep : uint8_t {
    expert_ram_tier = 1,        // the expert RAM tier gives way (its bytes are re-read from disk later)
    park_idle_conversations = 2, // idle conversations park to disk (the session dir holds them)
    kv_host_unpinned = 3,       // a growing conversation's NEW K/V host copy: ordinary swappable memory, not pinned
};

struct HostGiveStepInfo {
    HostGiveStep step = HostGiveStep::expert_ram_tier;
    const char* id = "";
    const char* where = "";   // the Where the step's bytes live on (the Broker's slot)
};

// The compiled order - read, never retyped (the kGiveWayOrder pattern, D-002's discipline applied to
// item A's order): the host give walks it in this order and the take-back reverses it.
inline constexpr HostGiveStepInfo kHostGiveOrder[] = {
    {HostGiveStep::expert_ram_tier, "expert_ram_tier", "host_pinned"},
    {HostGiveStep::park_idle_conversations, "park_idle_conversations", "host_pinned"},
    {HostGiveStep::kv_host_unpinned, "kv_host_unpinned", "host_pinned"},
};
inline constexpr size_t kHostGiveSteps = sizeof(kHostGiveOrder) / sizeof(kHostGiveOrder[0]);

// The plan of one host round: how much each step gives to cover `want`, given what each can release
// right now (`releasable` per kHostGiveOrder index). `covered` is what the plan lands on; the rest
// is what the serve loop's pause path carries (MEM-9: the game wins - a running answer is never
// ended for it, it waits).
struct HostGivePlan {
    uint64_t per[kHostGiveSteps] = {0, 0, 0};
    uint64_t covered = 0;
    uint64_t short_by = 0;
};

inline HostGivePlan host_give_plan(uint64_t want, const uint64_t releasable[kHostGiveSteps]) {
    HostGivePlan p;
    uint64_t remaining = want;
    for (size_t i = 0; i < kHostGiveSteps && remaining > 0; ++i) {
        uint64_t got = std::min(remaining, releasable[i]);
        p.per[i] = got;
        remaining -= got;
        p.covered += got;
    }
    p.short_by = remaining;
    return p;
}

// ---- the posted request (the pressure thread -> the serve loop) --------------------------------------

// One ask the pressure thread posts. `host` false: a device ask - the serve loop runs it through
// Broker::external_pressure(where, dev, want) at a quiet point (the table's ranks 1..7). `host`
// true: an item A ask - the serve loop walks kHostGiveOrder (step 1 through the same Broker call on
// the host slots, steps 2/3 through the park path and the K/V pin decision). want == 0 is the
// CLEAR: the pressure ended - Broker::regrow() (K/V first, then experts, D-008) on the device, the
// take-back (the tier's offer, the re-pin) on the host.
struct PressureRequest {
    Where where = Where::device;
    int dev = kNoDevice;
    size_t want = 0;
    bool host = false;
    HostCause cause = HostCause::none;   // a host ask's cause (rocm-pressure-swap: the serve loop keys on swap_out)
    // The unified CLEAR's regrow room (the Mac's hysteresis: what keeps macOS's available share a step above
    // the share where it last said warn - mac_pressure_step's grow).  0 on every other request.  The unified
    // drain arms its regrow with it and retries within it until the arena is back (MU-2, the P3 exit's fix:
    // the CLEAR used to be one regrow attempt, and an attempt that found no room was never made again).
    size_t room = 0;
    // A unified give for a warn that outlasted macOS's lag (mac_pressure_step's insist): the drain's gate 1 (the
    // share stands high: the level lags) does not apply - macOS has said warn past its lag.
    bool insist = false;
    // The pool in use the monitor saw when it posted a unified give (0: not known).  Asks posted against the same
    // figure are repeats of ONE need (nothing ran between them - the drain waits for a quiet point); the drain's
    // coalesce takes the largest of them, and sums only across different figures (distinct needs).
    uint64_t seen = 0;
};

// ---- the monitor (ARCH 2.1's `pressure` row: shared mode only; posts to sched) ----------------------

class PressureMonitor {
public:
    struct Config {
        bool shared_mode = true;             // MEM-11: dedicated -> the thread is not started, nothing is posted
        int devices = 0;                     // the cards to sample (dev 0 .. devices-1); 0: device sampling off
        uint64_t device_reserve = 0;         // the card's free reserve (the engine's VRAM floor / safe floor)
        uint64_t step_bytes = 256ull << 20;  // the bounded round (QEngine's per-step bound, vram_giveway's)
        uint64_t host_floor = kHostFloorBytes;
        uint64_t host_step_bytes = 256ull << 20;
        double host_clear_after_s = 30.0;    // the calm that takes the host back (bl31's kCalmStageSeconds)
        double interval_s = 1.0;             // the beat (the 1 Hz monitor's pattern)
        // The Mac's pressure settings (MU-3, MEM-14): the Metal tree's pressure_step settings
        // (arena_budget.h's kPressureStep / kPressureHold / the 2 s same-level window), which
        // became this config (DESIGN-metal-unify 4). The measured reason the hysteresis exists
        // (M2 Max: timer-only grow-back produced warn storms, window.cpp:3347-3351) stays in
        // mac_pressure.hpp's mac_pressure_step comment.
        MacPressureConfig mac;
        // rocm-pressure-swap: the kernel pushing pages out is pressure on its own (0: off), and on ROCm
        // the TTM-backed total within `ttm_margin` of the limit (0: ttm_margin_bytes(limit)).
        uint64_t swap_out_bar_bytes = kHostSwapOutBarBytes;
        double swap_out_window_s = kHostSwapOutWindowS;
        uint64_t ttm_margin_bytes = 0;
        double psi_window_s = kHostPsiWindowS;   // p40-g1: the PSI share's window over the monitor's beats
    };

    // The injected samplers - the monitor never touches the device itself (the plan's rule): the
    // runtime's device sampler is a card-use QUERY (cudaMemGetInfo's total-free and the Ledger's
    // device view); the host sampler is /proc reads and the engine's MemAvailable reader; the
    // Mac's is the memory guard's available plus macOS's pressure level (MU-3: the thin adapter
    // runtime/mem/platform/mac/mac_pressure.cpp - the Apple API calls live ONLY there); the CPU
    // test's are fakes (gpu::fake's foreign process is the game-pressure case).
    struct Samplers {
        std::function<DeviceUseFigures(int)> device;    // per card; null: that card is not sampled
        std::function<uint64_t(int)> card_total;        // per card; null: the card's total is unknown (no device ask)
        std::function<HostUseFigures()> host;           // null: host sampling off
        std::function<MacUseFigures()> mac;             // null: Mac sampling off (MU-3)
    };

    PressureMonitor(Config cfg, Samplers samplers, std::function<void(const PressureRequest&)> post)
        : cfg_(cfg), samplers_(std::move(samplers)), post_(std::move(post)), swap_out_(cfg.swap_out_window_s),
          psi_(cfg.psi_window_s) {}

    PressureMonitor(const PressureMonitor&) = delete;
    PressureMonitor& operator=(const PressureMonitor&) = delete;

    ~PressureMonitor() { stop(); }

    // Start the beat thread. FALSE when the mode is not shared (MEM-11 / ARCH 5.7: dedicated never
    // starts the `pressure` thread) or the thread was already running - the caller logs the
    // dedicated case once ("foreign give-back off: dedicated mode").
    bool start() {
        if (!cfg_.shared_mode || thread_.joinable()) return false;
        stop_flag_ = false;
        thread_ = std::thread([this] {
            while (!stop_flag_.load(std::memory_order_relaxed)) {
                beat();
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, std::chrono::duration<double>(cfg_.interval_s),
                             [this] { return stop_flag_.load(std::memory_order_relaxed); });
            }
        });
        return true;
    }

    void stop() {
        if (!thread_.joinable()) return;
        stop_flag_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
        thread_.join();
    }

    bool running() const { return thread_.joinable(); }

    // One beat: sample, decide, post. The thread body and the test's driver (the pure decisions
    // above are functions over the figures; this is the sampling + state machine around them).
    // MEM-11: the shared-mode guard lives HERE as well as in start() - a beat in dedicated mode posts
    // nothing whatever the samplers say, so the dedicated silence is an invariant of beat(), not only
    // of the thread that never runs (REVIEW N2: the dedicated test's "beat posts nothing" then pins
    // the mode, not a vacuous sampler).
    void beat() { beat_at(std::chrono::steady_clock::now()); }

    // The beat at an injected time - the CPU test's clock (the recorded Mac-like sequences run the
    // 10 s hold and the 2 s same-level window without waiting for them); the thread's beat() is
    // this at steady_clock::now().
    void beat_at(const std::chrono::steady_clock::time_point& now) {
        if (!cfg_.shared_mode) return;
        for (int dev = 0; dev < cfg_.devices; ++dev) {
            if (!samplers_.device) break;
            const DeviceUseFigures f = samplers_.device(dev);
            const uint64_t total = samplers_.card_total ? samplers_.card_total(dev) : 0;
            beat_device(dev, f, total, now);
        }
        if (samplers_.host) beat_host(samplers_.host(), now);
        if (samplers_.mac) beat_mac(samplers_.mac(), now);
    }

    // ---- the state the log and /metrics name --------------------------------------------------------

    bool device_pressed(int dev) const {
        auto it = dev_state_.find(dev);
        return it != dev_state_.end() && it->second.pressed;
    }
    bool host_pressed() const { return host_pressed_; }
    // What pressed the host last (none while calm) and the bytes swapped out in the last window.
    HostCause host_cause() const { return host_cause_; }
    uint64_t host_swapped_out() const { return swapped_out_; }
    uint64_t last_foreign(int dev) const {
        auto it = dev_state_.find(dev);
        return it != dev_state_.end() ? it->second.foreign : 0;
    }
    // Seconds the device pressure has stood (0 when it does not): the pause length the log names
    // (MEM-9: "Pause cause, bytes and length go to logs and /metrics").
    double pressure_seconds(int dev) const {
        auto it = dev_state_.find(dev);
        if (it == dev_state_.end() || !it->second.pressed || it->second.since.time_since_epoch().count() == 0)
            return 0.0;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - it->second.since).count();
    }
    double host_pressure_seconds() const {
        if (!host_pressed_ || host_since_.time_since_epoch().count() == 0) return 0.0;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - host_since_).count();
    }
    // The Mac's press state (MU-3): pressed while bytes have been given back and the CLEAR has not
    // posted (the log and /metrics name it like the device and host presses).
    bool mac_pressed() const { return mac_pressed_; }

    // One structured log line per event, the house logger's shape (MEM-7's one-line-per-give rule's
    // sibling): the test swaps the sink to capture.
    void set_log_sink(std::function<void(std::string_view)> sink) { log_sink_ = std::move(sink); }

private:
    struct DevState {
        bool pressed = false;
        uint64_t foreign = 0;
        uint64_t last_want = 0;          // the last round's ask (the answered rule's figure)
        uint64_t last_card_used = 0;     // the card's use at that beat
        int unanswered = 0;
        bool suppressed = false;         // two unanswered rounds: not asked again until the pressure clears
        std::chrono::steady_clock::time_point since{};
    };

    void beat_device(int dev, const DeviceUseFigures& f, uint64_t card_total,
                     const std::chrono::steady_clock::time_point& now) {
        if (!f.valid) return;   // unknown is not pressure and not clear: the state stands
        DevState& st = dev_state_[dev];
        st.foreign = foreign_device_bytes(f);
        if (st.foreign == 0) {
            // the card is ours again: clear, reset the tug-of-war state, log the exit with its seconds
            if (st.pressed) {
                log("mem.pressure_exit{where=device,dev=" + std::to_string(dev) + ",seconds=" +
                    fmt_secs(std::chrono::duration<double>(now - st.since).count()) + "}");
                if (post_) post_(PressureRequest{Where::device, dev, 0, false});
            }
            st.pressed = false;
            st.last_want = 0;
            st.unanswered = 0;
            st.suppressed = false;
            st.since = {};
            st.last_card_used = f.card_used;
            return;
        }
        // the answered rule (qe4's, on the samples): the last round's bytes did not free the card
        if (st.last_want > 0 && !pressure_answered(st.last_want, st.last_card_used, f.card_used)) {
            if (++st.unanswered == kUnansweredRoundsToStop) {
                st.suppressed = true;
                log("mem.pressure_unanswered{where=device,dev=" + std::to_string(dev) + ",want=" +
                    std::to_string(st.last_want) + ",note=another process takes what the card gives; not asked "
                                                  "again until it clears}");
            }
        } else {
            st.unanswered = 0;
        }
        st.last_want = 0;
        st.last_card_used = f.card_used;
        if (st.suppressed) return;
        const uint64_t want = device_pressure_want(f, card_total, cfg_.device_reserve, cfg_.step_bytes);
        if (want == 0) return;
        if (!st.pressed) {
            st.pressed = true;
            st.since = now;
            log("mem.pressure_enter{where=device,dev=" + std::to_string(dev) + ",foreign=" +
                std::to_string(st.foreign) + ",want=" + std::to_string(want) + "}");
        }
        st.last_want = want;
        if (post_) post_(PressureRequest{Where::device, dev, static_cast<size_t>(want), false});
    }

    void beat_host(const HostUseFigures& sample, const std::chrono::steady_clock::time_point& now) {
        const double t_s = std::chrono::duration<double>(now.time_since_epoch()).count();
        HostUseFigures f = sample;
        if (f.psi_some_total_us) f.psi_some10 = psi_.push(t_s, *f.psi_some_total_us);   // p40-g1: our beats only
        if (f.swap_out_total) {
            swapped_out_ = swap_out_.push(t_s, *f.swap_out_total);
        } else {
            // (rocm-pressure-swap N1: a failed /proc/vmstat read leaves the window's last sample standing, and
            //  the next successful push would then count the whole gap - restart the window so it does not)
            swap_out_.clear();
            swapped_out_ = 0;
        }
        HostBars bars;
        bars.floor = cfg_.host_floor;
        bars.swap_out_bar = cfg_.swap_out_bar_bytes;
        bars.ttm_margin = cfg_.ttm_margin_bytes;
        const HostCause cause = host_pressure_cause(f, bars, swapped_out_);
        if (cause != HostCause::none) {
            host_calm_since_ = {};
            // The posted round is floor-INDEPENDENT (REVIEW N1): PSI can say pressure on its own - a
            // stalled-but-roomy host, available over the floor - and the predicate, the state and the
            // enter line all say pressure, so the round posts too: the bounded round (the give order
            // is the gentle end - the tier's coldest experts first, then the parks, then the unpin).
            // rocm-pressure-swap: a swap-out round asks what the kernel pushed out in the window, a
            // TTM round how far past the line the TTM total stands (both capped by the step).
            const uint64_t want = host_pressure_want(f, bars, cause, f.swap_out_total ? swap_out_.last_delta() : 0,
                                                     cfg_.host_step_bytes);
            if (!host_pressed_ || cause != host_cause_) {
                if (!host_pressed_) host_since_ = now;
                host_pressed_ = true;
                log("mem.pressure_host_enter{cause=" + std::string(host_cause_name(cause)) + ",available=" +
                    (f.available ? std::to_string(*f.available) : std::string("unknown")) + ",pinned=" +
                    std::to_string(f.own_pinned) + ",swapped_out=" + std::to_string(swapped_out_) + ",ttm_used=" +
                    (f.ttm_used ? std::to_string(*f.ttm_used) : std::string("unknown")) + ",ttm_limit=" +
                    (f.ttm_limit ? std::to_string(*f.ttm_limit) : std::string("unknown")) + ",want=" +
                    std::to_string(want) + "}");
            }
            host_cause_ = cause;
            if (want > 0 && post_)
                post_(PressureRequest{Where::host_pinned, kNoDevice, static_cast<size_t>(want), true, cause});
            return;
        }
        host_cause_ = HostCause::none;
        // calm: the take-back runs once the calm stands its seconds (the PSI average oscillates
        // around the bar; bl31's 30 s rule, restated)
        if (!host_pressed_) return;
        if (host_calm_since_.time_since_epoch().count() == 0) host_calm_since_ = now;
        if (std::chrono::duration<double>(now - host_calm_since_).count() < cfg_.host_clear_after_s) return;
        log("mem.pressure_host_exit{seconds=" + fmt_secs(std::chrono::duration<double>(now - host_since_).count()) +
            "}");
        if (post_) post_(PressureRequest{Where::host_pinned, kNoDevice, 0, true});
        host_pressed_ = false;
        host_since_ = {};
        host_calm_since_ = {};
    }

    static std::string fmt_secs(double s) {
        char b[32];
        std::snprintf(b, sizeof b, "%.1f", s);
        return b;
    }

    // The Mac beat (MU-3, MEM-14): macOS's pressure level is the foreign-pressure signal on unified
    // memory (a game starting IS a warn/critical - there is no second process's card use to read).
    // The state is window.cpp's pressure_tick's, restated (W:3352-3380, the code this replaces on
    // the Mac): was / since (the level last acted on and the time of that action or the return to
    // normal), the warn floor (the share when warn first came) and pct_gave (the share at the last
    // give - the counted rule's figure). `given` is what the monitor has POSTED since the last
    // CLEAR (its own decision figure; the serve loop's actual give runs through
    // Broker::external_pressure(Where::unified, 0, want) at a quiet point). The CLEAR (want 0) is
    // the regrow: Broker::regrow() - K/V first, then experts (D-008) - and the regrow's bound
    // (mac_regrow_fits against the planner's cap) is the offer side's, like today's grow_back's
    // fits lambda (W:3368-3370).
    void beat_mac(const MacUseFigures& f, const std::chrono::steady_clock::time_point& now) {
        if (!f.valid) return;   // unknown is neither pressure nor clear: the state stands
        if (f.level == 0 && mac_was_ != 0) {
            mac_was_ = 0;
            mac_t_ = now;   // back to normal: the regrow's wait starts now
        }
        if (f.level > 0 && mac_was_ == 0 && f.pct >= 0) mac_floor_ = f.pct;
        // since_ms AFTER the return-to-normal reset (window.cpp:3357-3359's order): on the transition
        // beat the hold measures from the RETURN, not from the last give - a warn lasting over the
        // hold with counted-suppressed beats (mac_t_ frozen at the give, the give's share having
        // risen) must not post the CLEAR on its first normal sample (REVIEW-RESULT F1).
        const double since_ms = std::chrono::duration<double, std::milli>(now - mac_t_).count();
        const MacPressureStep st = mac_pressure_step(f.level, mac_was_, since_ms, f.pool_used, mac_given_,
                                                      static_cast<double>(f.phys), f.pct, mac_pct_, mac_floor_,
                                                      cfg_.mac);
        if (st.give > 0) {
            mac_given_ += st.give;
            mac_pct_ = f.pct;
            mac_was_ = f.level;
            mac_t_ = now;
            if (!mac_pressed_) {
                mac_pressed_ = true;
                mac_since_ = now;
                log("mem.pressure_mac_enter{level=" + std::string(f.level == 2 ? "critical" : "warn") +
                    ",pct=" + (f.pct >= 0 ? std::to_string(static_cast<long long>(f.pct)) : std::string("unknown")) +
                    ",footprint=" + std::to_string(f.footprint) + ",wired_limit=" + std::to_string(f.wired_limit) +
                    ",want=" + std::to_string(st.give) + "}");
            }
            // one line per change: a warn that stays asks every 2 s, also when the arena has nothing left to give
            ++mac_asks_;
            const bool said = mac_said_level_ == f.level && mac_said_pool_ == f.pool_used && mac_said_insist_ == st.insist;
            mac_said_level_ = f.level;
            mac_said_pool_ = f.pool_used;
            mac_said_insist_ = st.insist;
            if (!said) log("mem.pressure_mac_ask{level=" + std::string(f.level == 2 ? "critical" : "warn") +
                ",bytes=" + std::to_string(st.give) + ",pool_used=" + std::to_string(f.pool_used) +
                ",asked_total=" + std::to_string(mac_given_) + (st.insist ? ",insist=1" : "") + "}");
            if (post_) post_(PressureRequest{Where::unified, 0, static_cast<size_t>(st.give), false, HostCause::none, 0,
                                             st.insist, f.pool_used});
            return;
        }
        if (st.clear) {
            log("mem.pressure_mac_clear{seconds=" +
                fmt_secs(std::chrono::duration<double>(now - mac_since_).count()) + ",asked=" +
                std::to_string(mac_given_) + ",room=" + std::to_string(st.grow) + ",asks=" + std::to_string(mac_asks_) + "}");
            mac_asks_ = 0;
            mac_said_level_ = 0;
            mac_t_ = now;   // the next look cfg_.mac.hold_ms later (window.cpp:3372's pattern)
            mac_given_ = 0;
            mac_pressed_ = false;
            if (post_) post_(PressureRequest{Where::unified, 0, 0, false, HostCause::none,
                                             static_cast<size_t>(st.grow)});   // the CLEAR: the drain's regrow, armed with the room
        }
    }

    void log(std::string_view line) const {
        if (log_sink_) {
            log_sink_(line);
        } else {
            const std::string s(line);
            std::fprintf(stderr, "%s\n", s.c_str());
        }
    }

    Config cfg_;
    Samplers samplers_;
    std::function<void(const PressureRequest&)> post_;
    std::function<void(std::string_view)> log_sink_;
    std::map<int, DevState> dev_state_;
    bool host_pressed_ = false;
    HostCause host_cause_ = HostCause::none;
    SwapOutWindow swap_out_;
    PsiWindow psi_;
    uint64_t swapped_out_ = 0;
    std::chrono::steady_clock::time_point host_since_{};
    std::chrono::steady_clock::time_point host_calm_since_{};
    // The Mac's state (beat_mac's; the pressure_tick figures, W:236-239's press_was_ / press_t_ /
    // press_pct_ / press_floor_ and the stream's given_bytes, restated as the monitor's own)
    bool mac_pressed_ = false;
    int mac_was_ = 0;
    uint64_t mac_given_ = 0;
    uint64_t mac_asks_ = 0;        // the asks since the last CLEAR, and what the last give line said
    int mac_said_level_ = 0;
    uint64_t mac_said_pool_ = 0;
    bool mac_said_insist_ = false;
    double mac_pct_ = -1;
    double mac_floor_ = -1;
    std::chrono::steady_clock::time_point mac_t_{};
    std::chrono::steady_clock::time_point mac_since_{};
    std::thread thread_;
    std::atomic<bool> stop_flag_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace saguaro::mem