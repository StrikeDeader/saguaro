// saguaro_qfn/platform/io_prio.hpp - the calling thread's block I/O priority (PLAN-ple-disk-stalls item 2).
//
// Linux: ioprio_set(2) on the calling thread.  The session folder's writer, preloader and reader pool
// (saguaro_qfn/core/session_dir.hpp) move conversation files over the same NVMe decode's PLE row reads live on: at
// IOPRIO_CLASS_IDLE their requests go only when no other class has one pending (IOPRIO_CLASS_BE level 7, the
// lowest best-effort, goes after the normal class), so a 2-3 GB session save or a 5 GB conversation pre-read
// cannot hold a decoding slot's row reads in D (__iomap_dio_rw) behind it - the 12-07 captures' stall
// (finding E).  PLE reads themselves stay at the thread's own priority: the session I/O gives way, decode
// does not.
// Elsewhere (Windows, macOS) there is no per-thread block-I/O knob: the call changes nothing and returns
// false for the classes that need it.  Never fails loudly - a thread that cannot be deprioritized simply
// keeps its priority.
#pragma once

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>

#include <linux/fs.h>   // the IOPRIO_* constants; the fallbacks below keep a stripped header from breaking it
#endif

namespace strata::platform {

/// A thread's block-I/O priority class (Linux; the other platforms have no such knob).
enum class IoPrio {
    Normal,   ///< leave the thread's I/O priority as it is (the PLE reader's own reads run here)
    BeLow,    ///< IOPRIO_CLASS_BE, level 7 - the lowest best-effort: after the normal class, never idle-only
    Idle,     ///< IOPRIO_CLASS_IDLE - only when no other class has I/O pending (the session folder's threads)
};

#if defined(__linux__)
// (the constants, when the system's <linux/fs.h> does not carry them - the values are the kernel uapi's; the
//  probe scratch/ioprio_probe.c confirmed which=IOPRIO_WHO_PROCESS with who=0: the calling thread)
#ifndef IOPRIO_WHO_PROCESS
#define IOPRIO_WHO_PROCESS 1
#endif
#ifndef IOPRIO_CLASS_BE
#define IOPRIO_CLASS_BE 2
#define IOPRIO_CLASS_IDLE 3
#define IOPRIO_PRIO_VALUE(class, data) ((((class) & 0x7) << 13) | ((data) & 0x1fff))
#endif
#endif

/// Sets the CALLING thread's block-I/O priority.  True when the thread's priority is now what was asked
/// (Normal is always so; on Linux the classes are applied by ioprio_set); false where the platform has no
/// such knob and a class was asked for.
inline bool set_thread_io_prio(IoPrio p) {
#if defined(__linux__)
    if (p == IoPrio::Normal) return true;   // (nothing to set: the thread keeps its priority)
    const int prio = p == IoPrio::Idle ? IOPRIO_PRIO_VALUE(IOPRIO_CLASS_IDLE, 0)
                                       : IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 7);
    return syscall(SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0, prio) == 0;
#else
    (void) p;
    return p == IoPrio::Normal;
#endif
}

/// True where the platform has the per-thread block-I/O knob at all (Linux: ioprio_set(2)).  Elsewhere the call
/// above is a no-op for any class but Normal, so a start line claiming the class would not be true - callers
/// that log the class ask this first (docs/SETTINGS.md's SAGUARO_SESSION_IO_PRIO row: "No knob on
/// Windows/macOS").
inline constexpr bool thread_io_prio_available() {
#if defined(__linux__)
    return true;
#else
    return false;
#endif
}

}  // namespace strata::platform
