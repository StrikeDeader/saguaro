// runtime/mem/platform/mac_facts.hpp - how big the SSD-streaming expert arena may be, and how much the engine may
// hold resident in all, as plain arithmetic so it can be tested without a Mac (runtime/mem/tests/mac_facts_test.cpp,
// in the Linux ctest suite).  Moved here from the Metal tree's engine/arena_budget.h by 1.4 P3 item 17 (MU-5):
// the rule is the engine's memory policy, not Metal's - the Metal tree (window.cpp, stream.cpp, generate.cpp's
// Metal facts read) calls it, and the pressure path's config (MU-3) will take pressure_step / pressure_regrow_fits
// from here.  Pure functions over plain inputs (RAM, working set, footprint, pressure level): no Metal, no Apple
// APIs, no env reads - the callers read their SAGUARO_METAL_* knobs into the struct's fields and pass them in.
//
// The arena is anonymous memory the GPU needs resident while a command buffer runs.  It must leave room for macOS and the
// desktop, and for the other big memory the engine itself uses while it runs:
//   keep      macOS and the desktop: max(7 GB, 15% of the RAM) - SAGUARO_METAL_KEEP_FREE_GB sets it.  The M5 Max
//             (128 GB) froze with an 89 GB arena and 7 GB kept beside a 50 GB n-gram table; with 15% it keeps 20.6 GB.
//             The 32 GB M4 (IQ3_XXS after a 6K prompt, 5 interleaved runs, memory_pressure every 3 s, vm_stat
//             swapouts): 7 GB kept + 2 GB reserve 5.93 tok/s (arena ~8.5 GB, least free 50%), 7 + 0.5 6.59 (~10 GB,
//             49%), 5 + 0.5 7.47 (~12 GB, 43%); no swap-out in any run.  But a 34-minute server soak with 5 GB kept
//             swapped out 93 MB while its 11.7 GB arena filled (none after): 7 GB again.
//   ple       the n-gram table: mapped whole in RAM (--ple-io ram) it is all of it; read row by row (the default,
//             F_NOCACHE: no file cache) only its bounded row cache, 1M rows of at most 192 bytes: 0.5 GB reserved.
//   GPU       the Metal working set less what is already allocated, less 1 GB.
//   footprint the engine's WHOLE anonymous footprint - arena + every Metal buffer + what the process holds beside them
//             (host memory) - stays under footprint_cap() (below): on a big Mac 60% of the RAM.  The 67% rule it replaces
//             counted only the Metal buffers (cx.allocated(), 7.5 GB) while the process held 11-15 GB, and 67% was too
//             much anyway (see kLeaveShare).
// SAGUARO_METAL_ARENA_GB sets the arena outright (the engine says when that goes over the cap; it is the user's choice).
// The arena is placed just before it is filled, and the memory macOS can give is asked again then: when it has dropped
// (another program), the arena shrinks (arena_shrink).
// "Available" (arena_avail) counts free and purgeable pages and the file cache macOS drops without writing anything:
// inactive pages, but no more of them than there are file-backed pages.  Inactive anonymous memory (other programs')
// is left out: macOS frees it only by compressing or swapping it (the soak's 93 MB swapped out while an arena planned
// with every inactive page filled).  Free + purgeable alone is too little: at the engine's start the model file's own
// pages fill the cache (6.4 GB free + purgeable on the 32 GB M4 against 15 GB a minute later).  The arena is filled in
// steps (SAGUARO_METAL_ARENA_STEP_GB, default 1.5): before each step the free memory is asked again, and the fill stops -
// the rest of the arena's slots unused - when a step would take macOS below what it keeps (arena_grow).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace saguaro::mem {

struct ArenaMem {
    double phys = 0;          // bytes of RAM
    double working_set = 0;   // the Metal device's recommended working set
    double allocated = 0;     // already allocated by the engine (Metal buffers)
    double available = 0;     // what macOS can give now without paging anything out (arena_avail)
    double ple_mapped = 0;    // the n-gram table's bytes when it is mapped whole in RAM, else 0
    double proc_footprint = 0;   // what the process holds right now, whatever it is (task_info phys_footprint); 0: unknown
    double filecache_min = 0;    // sysctl vm.vm_page_filecache_min in bytes: the file cache macOS keeps before it compresses (0: unknown)
    double keep_gb = -1;      // SAGUARO_METAL_KEEP_FREE_GB (< 0: unset)
    double arena_gb = -1;     // SAGUARO_METAL_ARENA_GB (< 0: unset)
    double leave_share = -1;  // SAGUARO_METAL_LEAVE_SHARE: the share of the RAM a big Mac leaves to macOS (< 0: kLeaveShare)
    double gpu_allocated = 0;   // the Metal device's own count before the arena (currentAllocatedSize: every buffer of the process); 0: unknown
};

constexpr double kGB = 1e9;

// Why a cap at all.  macOS keeps a floor of file cache (vm.vm_page_filecache_min: 37.2 GB, 27% of the 128 GB M5 Max) and,
// when anonymous memory wants more than the rest, compresses the anonymous pages (then swaps) instead of dropping file
// cache below it.  The arena is anonymous and the GPU wires it only while a command buffer runs: while it is being filled,
// or idle, it is ordinary pageable memory.  Measured on the M5 Max (UD-Q6_K_XL streaming, memwatch every second):
//   the old build, a 100 GB arena (what it planned after a fresh boot): 19 GB of the arena compressed in 7 s, 29,000 pages
//     swapped out, pressure "warn" - the signature of the two panics (compressor at 3.9M pages, free memory 13 MB, the
//     engine 95.3 and 89.9 GiB resident, watchdogd starved for 92 s);
//   the old build, auto arena 69 GB, a 40 GB file write and a 16 GB program beside it: compressor 21k -> 4.07M pages in
//     10 s, swapouts +29,000, pressure warn (stopped by the watchdog);
//   footprint cap at 70% of the RAM (wired 94.5 GB), 40 GB file write: compressor 1.8M pages, swapouts +12,000, stopped;
//   35% left (89 GB): clear with the write alone (compressor 0.28M pages, 316 pages swapped), not with more beside it;
//   40% left (cap 82.5 GB, footprint 77 GB): 40 GB write + 16 GB program, swapouts 0, compressor 0.3M pages, decode and
//     prompt speed equal to the 80 GB arena's (51 tok/s story, 1,020 tok/s for 15K).
// And the arena is wired (mlock, stream.cpp) once it is filled: unwired it is pageable whenever the GPU is idle (the GPU's own wiring
// ends seconds after its last command buffer; a Metal residency set did not hold it either), and a 20 GB file written beside the
// idle engine took tens of GB of the arena into the compressor and froze the Mac (a third watchdog panic, in a control run of this
// work: wired 2.4 GB, file cache 50 GB, compressor 1.9M pages, 45M compressions).  Wired, the same write (full speed, 20 GB in 2.5 s)
// raised the compressor by 0.7M pages (the ~11 GB of the engine that is not arena), swapped out 408 pages and changed nothing else.
// A pack that stays RESIDENT is different: its bytes are clean file pages (macOS drops them, never compresses them) and they
// count as file cache, not against the floor.  UD-Q4_K_XL resident on the M5 Max (wired 91.7 GB, 67%), 40 GB write + 16 GB
// program beside it: swapouts 0, compressor 5,500 pages, 63 tok/s.  So two caps:
//   footprint_cap    anonymous memory (the streaming arena, Metal buffers, host memory): kLeaveShare = 40% of the RAM left
//                    on a big Mac (at least the file-cache floor + 12 GB)
//   resident_cap     a resident pack's mapped bytes: kResidentLeaveShare = 30% left (the old rule, measured as above)
constexpr double kLeaveShare = 0.40;
constexpr double kResidentLeaveShare = 0.30;
constexpr double kBigMac = 64.0 * kGB;
constexpr double kFileCacheHeadroom = 12.0 * kGB;   // beside the file-cache floor: macOS itself (~6 GB) and one more program

inline double arena_keep(const ArenaMem& m) {
    return m.keep_gb >= 0 ? m.keep_gb * kGB : std::max(7.0 * kGB, 0.15 * m.phys);
}

/// The most the engine may hold as anonymous memory, all counted (arena + Metal buffers + host memory).
inline double footprint_cap(const ArenaMem& m) {
    const double share = m.leave_share >= 0 ? m.leave_share : kLeaveShare;
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max({leave, share * m.phys, m.filecache_min > 0 ? m.filecache_min + kFileCacheHeadroom : 0.0});
    return std::min(m.working_set, m.phys - leave);
}

/// The most a resident pack (its mapped bytes + the engine's buffers) may hold.
inline double resident_cap(const ArenaMem& m) {
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max(leave, kResidentLeaveShare * m.phys);
    return std::min(m.working_set, m.phys - leave);
}

/// What the engine holds before the arena: the Metal buffers (alloc + wrap) or, when the process holds more, all of it
/// (host memory, mapped tables).
inline double footprint_base(const ArenaMem& m) { return std::max(m.allocated, m.proc_footprint); }

/// Bytes macOS can give without compressing or swapping: free + purgeable + the clean file cache (inactive and
/// speculative pages, at most the file-backed ones).
inline double arena_avail(double free_b, double purgeable_b, double inactive_b, double speculative_b, double file_b) {
    return free_b + purgeable_b + std::min(inactive_b + speculative_b, file_b);
}

inline double arena_ple_reserve(const ArenaMem& m) { return m.ple_mapped > 0 ? m.ple_mapped : 0.5 * kGB; }

/// What stays free of the GPU working set once the arena is filled.  Too close to it, macOS does not keep all of the engine's
/// memory wired for the GPU, on some starts and not on others, and every command buffer pays for it.  Measured on the M2 Max
/// 32 GB (working set 26.8 GB, Qwen4-35B-A3B, two answers at once, fresh starts, 1.4.0-beta.16): 25.3 GB allocated: ~840 ms a
/// window instead of ~70 in half the starts, 20.4-21.3 GB wired instead of 22.7+; 24.6 GB: slow too; 23.8 GB: 0 slow of 15.
/// kGpuRoom is that 3 GB; kGpuAfterArena is what the engine still allocates after the arena (the prompt chain's buffers, the
/// drafter: 1.8 GB there).
constexpr double kGpuRoom = 3.0 * kGB;
constexpr double kGpuAfterArena = 1.9 * kGB;
inline double arena_gpu_max(const ArenaMem& m) {
    if (m.gpu_allocated <= 0) return m.working_set;
    return std::max(1.0 * kGB, m.working_set - m.gpu_allocated - kGpuAfterArena - kGpuRoom);
}

/// The arena's bytes (at least 1 GB: a smaller arena still runs, at a low hit rate).  SAGUARO_METAL_ARENA_GB sets it, up to
/// what the GPU can keep wired (arena_gpu_max): installed configs carry sizes from before that was known.
inline double arena_budget(const ArenaMem& m) {
    if (m.arena_gb >= 0) return m.gpu_allocated > 0 ? std::min(m.arena_gb * kGB, arena_gpu_max(m)) : m.arena_gb * kGB;
    const double gpu = m.working_set - footprint_base(m) - 1.0 * kGB;
    const double ram = m.available - arena_keep(m) - arena_ple_reserve(m);
    const double foot = footprint_cap(m) - footprint_base(m) - arena_ple_reserve(m);   // the whole footprint under the cap
    return std::max(1.0 * kGB, std::min({gpu, ram, foot, arena_gpu_max(m)}));
}

/// The plan as numbers, for the log line and the tests: what the engine will hold with `arena` bytes of arena.
struct FootprintPlan {
    double arena = 0, base = 0, ple = 0, total = 0, cap = 0;
    bool over() const { return total > cap + 1e6; }
};
inline FootprintPlan footprint_plan(const ArenaMem& m, double arena) {
    FootprintPlan p;
    p.arena = arena;
    p.base = footprint_base(m);
    p.ple = arena_ple_reserve(m);
    p.total = p.arena + p.base + p.ple;
    p.cap = footprint_cap(m);
    return p;
}

/// A pack that stays resident (no SSD streaming) holds its mapped bytes plus `overhead` (the prompt buffers, KV, the draft
/// layer, ...): does that fit under the resident cap?  (stream.cpp: ExpertStream::wanted)
inline bool resident_fits(double phys, double working_set, double model_bytes, double overhead) {
    ArenaMem m;
    m.phys = phys;
    m.working_set = working_set;
    return model_bytes + overhead <= resident_cap(m);
}

/// Just before the arena is filled: the bytes it may still have when macOS can now give `available_now` (it shrinks,
/// never grows; the explicit SAGUARO_METAL_ARENA_GB is kept as it is).
inline double arena_shrink(const ArenaMem& m, double planned, double available_now) {
    if (m.arena_gb >= 0) return planned;
    ArenaMem now = m;
    now.available = available_now;
    return std::min(planned, arena_budget(now));
}

/// Shared-machine mode (1.3.4): what macOS's memory pressure asks of the streamed arena (PressureMonitor's Mac sampler
/// acts on it - runtime/mem's mac_pressure.hpp restates this table; Window::pressure_tick is gone, item 19).
/// level / was: 0 normal, 1 warn, 2 critical (was: the level last acted on); since_ms: since that action or the return
/// to normal; pct: macOS's own share of the RAM available now (kern.memorystatus_level, %), pct_gave: it at the last
/// give-back; floor: it when macOS last said warn (< 0: not yet).
///   give  a warn gives kPressureStep, a critical half the arena, at most every 2 s at one level - and a warn that lasts
///         gives again only when the last give-back did not raise pct: macOS's level lags its own count by seconds
///         (the M2 Max 32 GB: warn entered at 18%, the give-back took it to 23-24% at once, the warn stayed 2 s more and
///         the old rule gave a second 1.5 GB for nothing)
///   grow  normal for kPressureHold with slots given: what keeps pct a step (kPressureStep) above the floor after it -
///         nothing while the load that brought the warn lasts, the rest once it eases (pressure_regrow_fits bounds it)
constexpr double kPressureStep = 1.5 * kGB;
constexpr double kPressureHold = 10000;   // ms
struct PressureStep { double give = 0, grow = 0; };
inline PressureStep pressure_step(int level, int was, double since_ms, double arena_used, double given, double phys,
                                  double pct, double pct_gave, double floor) {
    PressureStep s;
    if (level > 0) {
        const bool again = was == level && since_ms < 2000;
        const bool counted = was == 1 && level == 1 && pct > pct_gave;
        if (!again && !counted) s.give = level == 2 ? arena_used / 2 : kPressureStep;
        return s;
    }
    if (was == 0 && given > 0 && since_ms > kPressureHold && floor >= 0)
        s.grow = std::max(0.0, (pct - floor) / 100 * phys - kPressureStep);
    return s;
}

/// May a grow-back after the pressure take `bytes` (this grow-back's so far) of the `limit` pressure_step allows while
/// the process holds `footprint`?  The engine's whole footprint stays under the cap it planned the arena by
/// (footprint_cap, with the n-gram table's reserve) - not arena_grow's rule: macOS's keep beside the arena is more than a
/// 32 GB Mac has with the configured arena (the Qwen4 configs' SAGUARO_METAL_ARENA_GB 14.4 leaves 2-5 GB available), so
/// a give-back by that rule was never taken back and the arena only shrank.
inline bool pressure_regrow_fits(const ArenaMem& m, double footprint, double bytes, double limit) {
    return bytes <= limit && footprint + bytes + arena_ple_reserve(m) <= footprint_cap(m);
}

/// 1.3.11 (Ken 12-13: "the engine should give way for KV when needed, speeds can reduce from more offloading to ram or
/// ssd, but things shouldn't stop working when resources get scarce"): may the K/V of an IDLE conversation be asked to
/// give its cells back now (the host saves the conversation first; it resumes from the RAM conversation cache or the
/// session folder)?  Yes when the engine's footprint plus `grow` (the K/V about to grow; 0 when nothing grows) passes the
/// cap it plans by (footprint_cap: where Window::kv_room lets the K/V grow anyway), or when macOS's memory pressure is
/// critical (`level` 2).  A warn (1) alone is the streamed arena's to answer (pressure_step gives it back a step at a
/// time); a critical is what is left when that was not enough.  The 1.3.10 long-ctx step on the M2 Max 32 GB: 28.7 GB of
/// the 26.8 GB cap, 4.0 GB of it an idle slot's K/V still holding an earlier 204K-token conversation.
inline bool kv_idle_give(const ArenaMem& m, double footprint, double grow, int level) {
    return level >= 2 || footprint + grow > footprint_cap(m);
}

/// What the expert arena gives BEFORE a prompt is read, for a K/V about to take `grow` new bytes: what macOS lacks for
/// them above its keep and the n-gram table's reserve, never more than `grow` itself.  A batch slot's read made no room
/// (kv_room is the solo request's): on the M2 Max 32 GB two ~100K prompts then ran 3 minutes under macOS's warn, 1.2 to
/// 4.1 GB swapped out.  1.3.13 made room by what macOS lacked in all and gave 8 GB for a K/V of 2.3 GB.
///
/// `idle_ms`: how long the GPU has done nothing.  macOS holds the arena for the GPU only while it works; from 1 to 2 s
/// after its last work the arena is ordinary idle memory and the available figure may count it as free, just before the
/// read takes it back into use.  Then the figure is not used and the K/V's whole growth is given.  A big Mac (kBigMac)
/// keeps a share of its RAM free as it is: there the figure decides always.
inline constexpr double kReadPauseMs = 1000.0;
inline bool kv_read_after_pause(const ArenaMem& m, double idle_ms) { return m.phys < kBigMac && idle_ms >= kReadPauseMs; }
inline double kv_read_give(const ArenaMem& m, double available_now, double grow, double idle_ms) {
    if (grow <= 0) return 0.0;
    if (kv_read_after_pause(m, idle_ms)) return grow;
    const double lacks = grow - (available_now - arena_keep(m) - arena_ple_reserve(m));
    return std::min(grow, std::max(0.0, lacks));
}

/// A slot taking another conversation of `want` cells (the copy-in rewrites its K/V from cell 0): the capacity its K/V
/// keeps - the one it has unless that is two growth steps more than the conversation needs, then the conversation's
/// rounded up to a step (never under `first`): kv_room's trim of the solo window, for the batch slots
///
/// `arena_short`: the expert arena gave memory back and is not at its size again.  Then nothing is kept in reserve: the
/// conversation's own size and `kKvTakeLead` cells to answer in, the first capacity when that holds them (M2 Max 32 GB,
/// 12-25: a 446-token chat kept the 131072 cells of the 100K chat before it, 2.3 GB, for 10 minutes beside an arena 4 GB short).
inline constexpr int64_t kKvTakeLead = 4096;
inline int64_t kv_take_cap(int64_t cap, int64_t want, int64_t first, int64_t step, int64_t max_cells, bool arena_short = false) {
    if (cap <= first) return cap;
    if (arena_short) {
        const int64_t need = want + kKvTakeLead;
        return std::min(cap, need <= first ? first : std::min(max_cells, (need + step - 1) / step * step));
    }
    if (cap <= want + 2 * step) return cap;
    return std::min(max_cells, std::max(first, (want + step - 1) / step * step));
}

/// The stepped fill: may the next `step` bytes of the arena be filled while macOS has `available_now` free + purgeable?
/// (the explicit SAGUARO_METAL_ARENA_GB always fills)
inline bool arena_grow(const ArenaMem& m, double available_now, double step) {
    if (m.arena_gb >= 0) return true;
    return available_now - step >= arena_keep(m) + arena_ple_reserve(m);
}

/// The fill as a plan, for the test: the pairs' bytes in rank order, steps of `step` bytes, `avail(filled)` the free
/// memory once `filled` bytes are in.  Returns how many pairs are filled.
template <class Avail>
inline size_t arena_fill_plan(const ArenaMem& m, const double* cost, size_t n, double step, Avail avail) {
    size_t i = 0;
    double filled = 0;
    while (i < n) {
        double s = 0;
        size_t j = i;
        while (j < n && (s < step || j == i)) s += cost[j++];
        if (!arena_grow(m, avail(filled), s)) break;
        filled += s;
        i = j;
    }
    return i;
}

}  // namespace saguaro::mem