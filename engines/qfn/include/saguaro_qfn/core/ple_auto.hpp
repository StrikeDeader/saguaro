// include/saguaro_qfn/core/ple_auto.hpp - PLAN-ple-disk-stalls item 1: --ple-io auto's decision, pure.
//
// The PLE table (the n-gram embedding: 320,001,536 rows on Qwen3.8-Flash-Next, 160,003,584 on Qwen4 - 10.7 to
// 95.4 GiB by the model and the table's format) is read row by row from the SSD under --ple-io direct, and when
// the session folder's writes and pre-reads share the drive, decode's row reads wait behind them (the 12-07 gdb
// captures: the reader threads in D (__iomap_dio_rw) behind 2-3 GB session writes and a 5 GB conversation
// pre-read on the same NVMe).  --ple-io ram locks the whole table in RAM at start, so no SSD read ever sits on
// the prompt or token path - when the RAM is there.
//
// The choice, from the facts the engine reads at start (generate.cpp, after the K/V is pinned and after the
// expert tier's budget is capped, before the tier pins itself):
//   * the table fits the ROOM - MemAvailable less the expert tier, the committed K/V and the 4 GiB the host-RAM
//     plan keeps beside every consumer (host_ram_plan.hpp) - then ram;
//   * else direct, with the row cache sized from the room: an eighth of it (the park free floor's share,
//     park_policy.hpp), in [65536, 1<<26] rows - the floor is the pressure stage 3's, the ceiling where a
//     cache's hit rate has saturated and the bytes are better left to the file tier's page cache.  The old
//     fixed 1,048,576 rows (~90 MB) ignored the machine; --ple-row-cache still sets the cache by hand, and a
//     hand-set value is never resized by this rule.
// Unknown is never ram: the table's size, a row's size or MemAvailable unreadable keeps direct with the cache
// the options carry.  The same rows come back either way - the mode moves where the bytes are read from, never
// what they are (the exactness the plan asks of it).
#pragma once

#include "saguaro_qfn/core/host_ram_plan.hpp"   // kReserveBytes, detail::gib, detail::sat_add

#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::core::pleauto {

/// The engine's default --ple-row-cache: what an unreadable fact keeps (the options carry it already).
inline constexpr uint64_t kDefaultRowCacheRows = 1ull << 20;
/// The row cache's bounds, in rows: the floor is the pressure stage 3's (the cache keeps serving, small), the
/// ceiling ~5.6 GiB at 90 B rows (~10 GiB at 160 B): past it the hit rate has saturated and the RAM is better
/// left to the file tier's page cache and the conversation cache.
inline constexpr uint64_t kRowCacheFloorRows = 65536;
inline constexpr uint64_t kRowCacheCeilRows = 1ull << 26;
/// The room's share the direct arm's row cache takes: an eighth (park_policy.hpp's free floor is "at most an
/// eighth of the host's RAM" too).
inline constexpr uint64_t kCacheRoomDivisor = 8;

/// What the decision reads: every figure in bytes, 0 where the engine could not read it (unknown).
struct Facts {
    uint64_t table_bytes = 0;   ///< the table's bytes: rows x the format's row bytes (PleTable::rows x row_bytes)
    uint64_t row_bytes = 0;     ///< one row's bytes in the table's format (IQ4_NL 90, FP8 160, ...)
    uint64_t available = 0;     ///< MemAvailable under the cgroup limits, the engine's own reader
    uint64_t tier = 0;          ///< the expert RAM tier's effective bytes: --resident-budget-gib after its cap (0: none)
    uint64_t kv = 0;            ///< the K/V the host has committed: resident::committed_kv_bytes (0: none pinned yet)
};

/// The choice: `ram` (lock the whole table at start) or direct with `row_cache` rows, and the one line's reason.
struct Choice {
    bool ram = false;
    uint64_t row_cache = kDefaultRowCacheRows;   ///< the direct arm's row cache, in rows (ram ignores it)
    std::string why;                             ///< the reason, for the engine's one log line
};

inline Choice decide(const Facts& f) {
    Choice c;
    const uint64_t margin = hostram::kReserveBytes;
    if (f.table_bytes == 0 || f.row_bytes == 0 || f.available == 0) {
        c.why = "the free RAM or the table's size could not be read - keeping direct (the row cache as "
                "--ple-row-cache says; --ple-io ram or --ple-io direct sets the mode)";
        return c;
    }
    // The room: what is left of the free RAM after the expert tier, the committed K/V and the plan's margin.
    // Saturating throughout: the figures are bytes of a real machine, but an unreadable-large one must read as
    // "no room" (direct), never wrap into "all of it" (ram).
    const uint64_t taken = hostram::detail::sat_add(f.tier, f.kv);
    const uint64_t need = hostram::detail::sat_add(taken, margin);
    const uint64_t room = f.available > need ? f.available - need : 0;
    const std::string figures =
        hostram::detail::gib(f.available) + " GiB available, less the " + hostram::detail::gib(f.tier) +
        " GiB expert tier, " + hostram::detail::gib(f.kv) + " GiB of committed K/V and the " +
        hostram::detail::gib(margin) + " GiB the plan keeps beside every consumer";
    if (f.table_bytes <= room) {
        c.ram = true;
        c.why = "the PLE table is " + hostram::detail::gib(f.table_bytes) + " GiB and " +
                hostram::detail::gib(room) + " GiB of room are left (" + figures +
                "): ram - the table is locked in RAM at start, so no SSD read sits on the prompt or token path";
        return c;
    }
    uint64_t rows = room / kCacheRoomDivisor / f.row_bytes;
    rows = std::clamp(rows, kRowCacheFloorRows, kRowCacheCeilRows);
    c.row_cache = rows;
    c.why = "the PLE table is " + hostram::detail::gib(f.table_bytes) + " GiB and only " +
            hostram::detail::gib(room) + " GiB of room are left (" + figures + "): direct, with a " +
            std::to_string(rows) + "-row cache (" + hostram::detail::gib(rows * f.row_bytes) +
            " GiB, the room's eighth within [65536, 67108864] rows; --ple-row-cache sets it)";
    return c;
}

}  // namespace strata::core::pleauto
