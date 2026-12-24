// runtime/mem/platform/mac/mac_pressure.cpp - MU-3's Mac sampler (1.4 P3 item 19;
// ref/DESIGN-metal-unify.md 4's "macOS pressure (foreign pressure, MEM-9)" + 6's MU-3 row;
// ref/SPEC-saguaro.md MEM-9, MEM-14): the adapter from macOS's figures to MacUseFigures.
//
// DESIGN-metal-unify 4 names the four readers: kern.memorystatus_vm_pressure_level (warn/critical),
// kern.memorystatus_level, phys_footprint (reconcile.hpp:58's one process figure) and vm.swapusage;
// hw.memsize and the raised iogpu.wired_limit_mb (MEM-11's dedicated-mode figure) ride along so the
// sample is one read per beat and the log line carries them.  MU-5: every one of them is read by
// mac_memory.hpp's one sampler for that fact (the same readers the Metal window and the engine use);
// this file only maps them - no state, no decisions (all in saguaro/mem/mac_pressure.hpp,
// Linux-tested), no caching beyond the RAM size (the thread beats at 1 Hz).
//
// The window's SAGUARO_METAL_PRESSURE=0 off-switch is NOT ported: the pressure thread runs in
// shared mode only (MEM-11), and a Mac that wants it off runs dedicated - an env read here would
// need an env_reads_allow entry for a switch the mode already carries.
//
// macOS-only (the CMake target is APPLE-gated); the Mac build is what verifies this compiles and
// the six reads answer - REPORT-mu-3-mac-pressure.md lists the checks.
#if defined(__APPLE__)

#include "saguaro/mem/mac_pressure.hpp"

#include "platform/mac/mac_memory.hpp"

#include <cstdint>

namespace saguaro::mem {

MacUseFigures mac_sample_pressure(uint64_t pool_used) {
    MacUseFigures f;
    f.pool_used = pool_used;

    // The level (DESIGN 4's first reader): 1 normal, 2 warn, 4 critical -> 0/1/2. Unreadable (the
    // sampler's 0): the sample is invalid - unknown is neither pressure nor clear (the monitor's rule).
    // The share of the RAM available now (%), -1 when unknown (the hysteresis's figures).
    const MacPressureState s = mac_pressure_state();
    if (s.level == 0) return f;
    f.valid = true;
    f.level = s.level >= 4 ? 2 : s.level >= 2 ? 1 : 0;
    f.pct = static_cast<double>(s.pct);

    // The RAM size (the hysteresis's room is a share OF phys); 0 unknown.
    f.phys = mac_phys_bytes();

    // The process's one figure (MEM-3: never RSS + Metal) - logged, reconciled by the reconcile path.
    MacProcessMemory pm;
    if (mac_task_memory(pm)) f.footprint = pm.footprint;

    // The raised wired limit (MEM-11's dedicated check; 0 when unset - the log line says so).
    f.wired_limit = mac_wired_limit_bytes();

    // The swap in use (DESIGN 4's fourth reader) - logged only; the decisions never read it.
    uint64_t swap = 0;
    if (mac_swap_used(swap)) f.swap_used = swap;

    return f;
}

}  // namespace saguaro::mem

#endif  // defined(__APPLE__)
