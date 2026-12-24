// include/saguaro_qfn/core/host_pressure.hpp - PLAN-bl31 (QEngine survey idea 2, part 2): the sensing and the
// decision half of the staged host-RAM pressure response.  A 1 Hz host-only monitor thread (generate.cpp, on
// VramLive::beat's pattern) samples the three signals below and publishes a stage 0..4; the serve loop's
// park_tick acts on the stage - 1 holds the conversation cache's growth, 2 drops its oldest on-disk park,
// 3 shrinks the PLE row cache, 4 returns the expert RAM tier's lent slots.  SAGUARO_RAM_PRESSURE=0 turns the
// whole thing off (the default is on).
//
// p3-foreign-pressure (PLAN-migration P3 item 11): the ENGINE no longer runs this stage machine - the staged
// response is replaced by the one foreign-pressure path (MEM-9: runtime/mem's pressure.hpp senses, the Broker's
// table gives, the serve loop acts; the host give order is the plan's item A).  This header stays as the pure
// library its test pins (src/core/host_pressure_test.cpp): the stage decision and the readers are unchanged, and
// the new path's host floor reuses its bars (kPsiBar / kAvailableFloorBytes, restated in pressure.hpp).
//
// THE SIGNALS, restated from QEngine's host_pressure.h (scratch/qengine/src/host_pressure.h:1-25 in the k5
// survey's citation; MIT on both sides - no QEngine code copied, the readers here are this tree's own):
//   * /proc/pressure/memory's "some avg10" - the kernel's own memory-stall measure, read by the same parser
//     the park tick uses (park::psi_some10).  Missing on WSL1 and old kernels: the term drops out and the
//     other two decide (the plan's "MemAvailable only" case is the one where /proc/vmstat is unreadable too).
//   * MemAvailable under the cgroup limits - detail::host_available_memory, the reader the resident tier
//     itself is sized by (expert_source.cpp's MemAvailable read).
//   * /proc/vmstat's pswpin - pages swapped in since boot.  RISING BY AT LEAST kSwapinBarPages per 1 Hz sample
//     is the storm signal; a lone page is the box breathing (PLAN-ple-disk-stalls item 3, the 12-07 11:56:24
//     incident: one swapped-in page entered the ladder on a 146 GB box and halved the PLE row cache), and a
//     level that only sits there is a past storm's residue (P125y c3's lesson, park_policy.hpp's swap_high).
// An unreadable signal is unknown (nullopt), never zero: a box without PSI is not a box without pressure.
//
// THE DECISION is pure - the unit test (src/core/host_pressure_test.cpp) drives it with synthetic samples:
// a pressure sample enters one stage (0 -> 1 -> ... -> 4, one per sample; the monitor runs at 1 Hz), calm
// backs off one stage per 30 s.  The stages are cheapest-first (the plan's order), and stage 4 never trims
// the experts the setup ranked resident: its floor is the RAM copy's base bytes (FileExpertSource's
// resident_base_bytes), and the GPU-registered prefix is never unpinned by it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>

namespace strata::core::host_pressure {

/// One sample of the host's memory state.  Every term is optional: unreadable is unknown (nullopt), not zero.
struct PressureSample {
    std::optional<double> psi_some10;     ///< /proc/pressure/memory "some avg10="; nullopt: the kernel has no PSI
    std::optional<uint64_t> available;    ///< MemAvailable under the cgroup limits, bytes
    std::optional<uint64_t> pswpin;       ///< /proc/vmstat pswpin: pages swapped in since boot
    std::optional<uint64_t> pswpin_prev;  ///< the previous sample's pswpin (nullopt: first sample, or unreadable)
};

/// The bars (PLAN-bl31): PSI "some avg10" above this, MemAvailable under this, or pswpin rising by at least
/// kSwapinBarPages per sample = pressure.
inline constexpr double kPsiBar = 10.0;
inline constexpr uint64_t kAvailableFloorBytes = 2ull << 30;
/// PLAN-ple-disk-stalls item 3: the swap-in bar.  The monitor samples at 1 Hz (VramLive::beat), so this is
/// pages per sample: a lone swapped-in page is the box breathing - background reclaim, one process's page read
/// back - not pressure.  The 12-07 11:56:24 incident: ONE pswpin page entered the ladder on a box with 146 GB
/// available and stage 3 halved the PLE row cache.  256 pages (1 MiB) of swap-in per second is a storm; below
/// it is noise.
inline constexpr uint64_t kSwapinBarPages = 256;
/// The calm it takes to back off one stage (QEngine's host_pressure.h rule, restated).
inline constexpr double kCalmStageSeconds = 30.0;
/// The stages: 0 calm; 1 hold growth; 2 drop the oldest on-disk park; 3 shrink the PLE row cache;
/// 4 return the lent RAM-tier slots.  Acting on a stage is the serve loop's (generate.cpp's park_tick).
inline constexpr int kMaxStage = 4;

/// True when any READABLE signal says the host is short of RAM now.  A signal that cannot be read says
/// nothing (nullopt drops out of the OR); with all three unreadable this is false - unknown is not pressure.
inline bool pressure_now(const PressureSample& s) {
    if (s.psi_some10 && *s.psi_some10 > kPsiBar) return true;
    if (s.available && *s.available < kAvailableFloorBytes) return true;
    // (the bar, not the rise: one swapped-in page is noise - PLAN-ple-disk-stalls item 3)
    if (s.pswpin && s.pswpin_prev && *s.pswpin > *s.pswpin_prev &&
        *s.pswpin - *s.pswpin_prev >= kSwapinBarPages)
        return true;
    return false;
}

/// The stage ladder.  `prev_stage`: the stage as of the last sample (the monitor's own).  `calm_s`: the
/// seconds since the last pressure sample or the last stage change - the caller restarts its calm clock on
/// both, so "recover one stage per 30 s of calm" holds exactly.  A pressure sample enters one stage (capped
/// at kMaxStage); calm backs off one every kCalmStageSeconds; anything else holds the stage.
inline int pressure_stage(const PressureSample& s, int prev_stage, double calm_s) {
    const int prev = std::clamp(prev_stage, 0, kMaxStage);
    if (pressure_now(s)) return std::min(kMaxStage, prev + 1);
    if (calm_s >= kCalmStageSeconds) return std::max(0, prev - 1);
    return prev;
}

/// /proc/vmstat's pswpin (pages swapped in since boot); nullopt when the file or the key is not there (a
/// kernel that does not export the counters, WSL1, macOS, Windows).  The caller keeps the previous sample:
/// the RISING of this one - by at least kSwapinBarPages (pressure_now) - is the signal, a level that only
/// sits there is not.
inline std::optional<uint64_t> read_pswpin(const std::string& path = "/proc/vmstat") {
    std::ifstream in(path);
    if (!in) return std::nullopt;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("pswpin ", 0) != 0) continue;
        const char* p = line.c_str() + 7;
        uint64_t v = 0;
        // the counter's own digits and nothing after them (a truncated line is unknown, not zero)
        if (*p < '0' || *p > '9') return std::nullopt;
        for (; *p >= '0' && *p <= '9'; ++p) {
            if (v > (std::numeric_limits<uint64_t>::max() - 9) / 10) return std::nullopt;
            v = v * 10 + (uint64_t)(*p - '0');
        }
        return v;
    }
    return std::nullopt;
}

}  // namespace strata::core::host_pressure