// runtime/mem/platform_use.hpp - the MEM-3 source per platform (ARCH 5.1's table; p2-reconcile).
//
// The parsers are pure functions over the file text - the CPU test feeds them fixtures, no /proc
// access, no GPU (the host_ram.hpp pattern: the readers take the paths, the parsers take the text).
// The Windows / Apple paths are #ifdef-guarded (ARCH 14: the platform layer gives each Linux-only
// call an equivalent or an explicit not-on-this-OS path, logged once).
//
// The exact Linux sources of ARCH 5.1's table - NVML per-process on Linux NVIDIA, DRM fdinfo
// `drm-memory-vram` on Linux AMD - are the gate's hard figures and land with the gate wiring (P2
// item 5 / the release gate); this file carries the sources the plan names for the observe-only
// reconcile: /proc/self/status + smaps_rollup on Linux, task_info on the Mac, the
// cudaMemGetInfo/hipMemGetInfo delta on Windows (approximate, warn only). A ProcessUse filled from
// any of them flows through Reconciler::reconcile the same way; the exact sources will fill the same
// struct when they land.
#pragma once

#include "saguaro/mem/backend.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace saguaro::mem {

// /proc/self/status (the Linux host figure; the lines are kB):
//   VmRSS - the resident set; VmPin + VmLck - the pinned / locked pages (RSS already counts them).
struct ProcStatusFigures {
    uint64_t rss = 0;
    uint64_t pinned = 0;
    bool valid = false;   // VmRSS was present
};
ProcStatusFigures parse_proc_status(std::string_view text);

// /proc/self/smaps_rollup (the Linux host detail; the lines are kB): Rss, Private_Dirty. The
// comparison figure stays the RSS (ARCH 5.1's host line); the private-dirty figure rides along as
// the detail the log line and the gate can quote.
struct SmapsRollupFigures {
    uint64_t rss = 0;
    uint64_t private_dirty = 0;
    bool valid = false;   // Rss was present
};
SmapsRollupFigures parse_smaps_rollup(std::string_view text);

// The readers: the defaults are the real paths (the CPU test uses the parsers, not these).
ProcStatusFigures read_proc_status(const std::string& path = "/proc/self/status");
SmapsRollupFigures read_smaps_rollup(const std::string& path = "/proc/self/smaps_rollup");

// The host figure of this platform (ARCH 5.1: "Host: RSS + pinned ... never added to the Apple
// figure"):
//   Linux:   VmRSS (+ VmPin/VmLck as the pinned figure) from /proc/self/status, Private_Dirty from
//            smaps_rollup when present;
//   Windows: the process working set (the pinned figure is unknown there: 0);
//   Apple:   task_vm_info.phys_footprint - the ONE process figure (footprint / footprint_valid);
//            never RSS + Metal (MEM-3).
struct HostUse {
    uint64_t rss = 0;
    uint64_t pinned = 0;
    uint64_t private_dirty = 0;
    bool private_dirty_valid = false;
    uint64_t footprint = 0;
    bool footprint_valid = false;
    bool valid = false;        // the platform gave a figure
    const char* source = "";   // "proc-status" / "working-set" / "task_info"
};
HostUse read_host_use();

// The approximate device figure (MEM-3): the cudaMemGetInfo/hipMemGetInfo delta around our own
// allocations - the source of the platforms with no per-process figure (WDDM, HIP on Windows), and
// the fallback everywhere. used = total - free per card; baseline() at load (after context creation
// and the named-overhead allocations, before the tracked allocations begin); the figure is
// used - baseline, clamped at 0 (a foreign process freeing memory can shrink the used figure).
// Foreign use is unknown: the figure is approximate (the gate warns instead of failing there).
class ApproxDeviceUse {
public:
    explicit ApproxDeviceUse(Backend& backend) : backend_(backend) {}

    ApproxDeviceUse(const ApproxDeviceUse&) = delete;
    ApproxDeviceUse& operator=(const ApproxDeviceUse&) = delete;

    bool baseline(int dev);               // record used now; false when the card gives no figure
    bool baselined(int dev) const;
    bool used(int dev, uint64_t* bytes) const;      // the absolute used now
    bool figure(int dev, uint64_t* bytes) const;    // used - baseline (false: never baselined, or no figure)

private:
    Backend& backend_;
    std::map<int, uint64_t> baseline_;
};

}  // namespace saguaro::mem