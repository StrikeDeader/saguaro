// runtime/platform/include/saguaro/platform/lock.hpp - the platform lock library (p3-memory-modes,
// 1.4 P3 item 8; ref/ARCH-saguaro.md 5.7 "Memory modes" + "Host locking per OS"; ref/SPEC-saguaro.md
// MEM-11, CTX-7, ERR-12; ref/DECISIONS.md D-008, D-020).
//
// MEM-11: on a dedicated host ("memory_mode: dedicated", for hosts that run only the LLM) the
// engine backs and locks the guarantee at load - the guarantee's host share plus the expert RAM
// tier pinned, the guarantee's device share physically allocated into the Ledger's pool - and the
// LOAD CHECK verifies the pin: locked bytes (Linux VmLck AND VmPin, Windows locked working set,
// Apple wired) and VRAM backed must match the plan.  A failed pin does NOT stop the load
// (UPDATE D-041, Ken 12-17: there is no force_config): it continues on SHARED, loudly - the
// numbers and the fix ride the load line, and /metrics' saguaro_pin_failed is p3-force's report.
// Shared stays the default: Paul, mortar and mangonel are shared machines (MEM-11).
//
// This library is the OS half of that (ARCH 5.7, one shape per platform):
//   * Linux:   mlock of 2 MiB-aligned arenas (THP; hugetlbfs when configured), then DMA
//              registration via the Ledger backend (register_host - MEM-1: the raw calls live in
//              the backend / the route, the library only injects them);
//   * ROCm:    the arena arrives pinned - hipHostMalloc within the TTM limit (the backend's
//              pinned host alloc); hipHostRegister does NOT pin, so a lock is counted only when
//              VmPin shows it (pin_check's rocm arm, D-039 / Ken 12-15 S-1);
//   * Windows: SetProcessWorkingSetSizeEx + VirtualLock (COMPILE-ONLY off Windows: the Windows
//              engine build is where it compiles and runs; the pin figure is the locked working
//              set);
//   * macOS:   the wired-limit check only - iogpu.wired_limit_mb, raised by setup's offer and
//              confirmed by the load check (ARCH 17.1: "Metal heaps + wired-limit check only;
//              no mlock path").  The Metal heaps themselves lock at P10; the load line says so
//              (kMetalHeapLoadNote).
//
// The pin check reads the process's own figures: /proc/self/status's VmLck / VmPin (kB) and
// RLIMIT_MEMLOCK - the limit the fix line names ("LimitMEMLOCK is 8 MiB in saguaro.service; run
// ./saguaro.sh --setup or set LimitMEMLOCK=infinity").  Every reader takes an injected seam (the
// status file's path, the rlimit's reader), so the whole check runs on a CPU unit test against a
// fake /proc/self/status and a fake rlimit - no GPU, no root, no real lock needed to test it.
//
// MEM-1: this file makes no raw device or host allocation call of its own beyond the platform's
// own mmap/mlock (the arena's memory is the OS's, not the device's); the DMA registration and
// the pinned alloc are injected (LockOps / the Backend), and the engine's own wiring goes through
// the route (strata::mem_route's routed_cudaHostRegister records what it registers - the Ledger's
// recording path, P2 observe-only).  Header-light: the declarations live here, the platform calls
// in runtime/platform/src/lock.cpp.  The LockArena itself is header-only logic over the injected
// ops (the HostArenaOps pattern of runtime/mem/host_arena.hpp).
#pragma once

#include "saguaro/mem/backend.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::platform {

// The OS the lock runs on (ARCH 5.7's three shapes; the platform is detected, never asked).
enum class LockOs : uint8_t {
    linux_mlock,        // mlock + DMA registration (CUDA and HIP alike; ROCm's pin arm differs)
    windows_workingset, // SetProcessWorkingSetSizeEx + VirtualLock; the locked working set is the figure
    macos_wired,        // the wired-limit check only (the Metal heaps are P10)
};

LockOs detect_lock_os();

// ARCH 5.7: the arenas are 2 MiB-aligned (THP-sized; hugetlbfs when configured).  mlock itself
// takes any page-aligned range - the alignment is the arena allocator's contract, not the check's.
inline constexpr uint64_t kArenaAlignBytes = 2ull << 20;

// ---- the figures the pin check reads (MEM-11's load check) ---------------------------------------

// The process's own memory figures, one arm per platform.  `known` is false when the platform's
// figures could not be read (an unreadable /proc/self/status, a platform with no reader): the
// check then reports the shortfall it cannot vouch for, never a wrong number (the first_uint
// rule of load_plan.hpp: unknown reads as 0, and the pin check fails safe - a guarantee the
// process cannot show is a guarantee not locked).
struct PinFigures {
    uint64_t vmlck_bytes = 0;         // Linux: /proc/self/status VmLck (kB -> bytes): mlock'd bytes
    uint64_t vmpin_bytes = 0;         // Linux: /proc/self/status VmPin (kB -> bytes): pinned bytes
    uint64_t locked_working_set = 0;  // Windows: the process's working set after the locks (approximate)
    uint64_t wired_limit_bytes = 0;   // macOS: iogpu.wired_limit_mb (0 = not raised: the term does not bind)
    bool known = false;
};

// One "VmLck:" / "VmPin:" line of /proc/self/status (kB -> bytes).  Pure: the unit test feeds
// fake status text (the plan's "fake /proc/self/status").  False when the key is absent, the
// value malformed or past a sane bound (> 64 PiB: not a memory figure).
bool parse_status_field_kb(std::string_view text, std::string_view key, uint64_t& out_bytes);

// The process's figures.  Linux reads `status_path` (the default /proc/self/status; the test
// points it at a fake); Windows reads the working set; macOS reads the wired limit by sysctl.
PinFigures read_pin_figures(const std::string& status_path = "/proc/self/status");

// ---- the rlimit (the fix line's number) ------------------------------------------------------------

struct LockLimits {
    uint64_t memlock_bytes = 0;  // RLIMIT_MEMLOCK's soft limit, bytes; ~0 = unlimited (RLIM_INFINITY)
    bool known = false;          // false: the platform has no rlimit (Windows' privilege is setup's check, P11)
};

// The rlimit reader's seam: the unit test fakes it (the plan's "fake rlimits"); the empty reader
// is the real getrlimit(RLIMIT_MEMLOCK).
using LimitReader = std::function<LockLimits()>;

LockLimits real_lock_limits();  // getrlimit(RLIMIT_MEMLOCK).rlim_cur; ~0 = RLIM_INFINITY; known off Linux
LockLimits read_lock_limits(const LimitReader& reader = LimitReader{});

// ---- the pin check (MEM-11: "locked bytes ... and VRAM backed must match the plan") ---------------

// The verdict.  `failing` names the figure that fell short ("VmLck" / "VmPin" / "working set" /
// "wired limit"; empty when ok) - the line the ERR-12 stop prints leads with it.  `os` is the
// platform the check ran on (pin_failure_line reads it, so a fake-platform test gets its own fix).
struct PinVerdict {
    bool ok = false;
    uint64_t want = 0;
    uint64_t have = 0;      // the figure that decided (the failing one, or the smallest when ok)
    std::string failing;
    LockOs os = LockOs::linux_mlock;
};

// The check itself.  Linux CUDA: VmLck AND VmPin >= want (ARCH 5.7: "Linux VmLck and VmPin >=
// plan").  ROCm: VmPin only - hipHostRegister does not pin, so a lock is counted only when VmPin
// shows it (MEM-11, D-039).  Windows: the locked working set >= want.  macOS: the wired limit >=
// want (setup offered raising iogpu.wired_limit_mb; the load check confirms it took effect).
PinVerdict pin_check(uint64_t want_bytes, const PinFigures& figures, bool rocm, LockOs os);

// The ERR-12 line on a failed pin (D-020: "the load stops with the numbers and the fix"), in the
// shape of the plan's example:
//   VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB in saguaro.service; run ./saguaro.sh --setup
//   or set LimitMEMLOCK=infinity
// `memlock_limit` is the reader's answer (the fix names it); `unit` names the systemd unit the
// limit lives in.  A VmPin short points at the DMA registration's refusal / the driver's
// pinned-memory ceiling, not at the limit (the review's F4: RLIMIT_MEMLOCK gates the mlock, so it
// is not the culprit for that arm).  A limit that is already unlimited points at what else can
// stop an mlock (the cgroup's memory cap, the box's RAM); the other platforms get their own fix
// (the privilege grant, the wired-limit sysctl).
std::string pin_failure_line(const PinVerdict& v, uint64_t memlock_limit,
                             const char* unit = "saguaro.service");

// macOS (ARCH 5.7 + 17.1): the wired-limit fix line, and the load line's note that the Metal
// heaps themselves lock at P10 - today's dedicated check on macOS is the wired limit and nothing
// else, and the load line says so instead of promising heaps it does not lock.
std::string macos_wired_fix_line(uint64_t want_bytes);
inline constexpr const char* kMetalHeapLoadNote =
    "the Metal heaps lock at P10: today's dedicated check on macOS is the wired limit "
    "(iogpu.wired_limit_mb) and nothing else";

// ---- the lock arena (the OS's locking shapes, injected) -------------------------------------------

// The operations the arena needs, injected so the SAME arena runs against fakes in the CPU unit
// test and against mmap/mlock/cudaHostRegister (or the Ledger backend) in the engine (the
// HostArenaOps pattern).  `reg` is the DMA pin (the Ledger backend's register_host, or the
// engine's routed_cudaHostRegister - the route's record stays balanced, MEM-1); the arena calls
// it only from lock()/lock_range(), at load - never on the step path (ARCH 2.4's rule the
// HostArena keeps for K/V growth, the lock arena keeps for the guarantee).
struct LockOps {
    // Allocate `bytes` of host memory for the arena (the 2 MiB alignment is the default
    // allocator's contract; an injected allocator - the engine's numa_map - answers with what it
    // has).  nullptr on refusal.
    std::function<void* (size_t bytes)> alloc;
    // Free a range `alloc` handed out (the matching free; the default allocator's side map keeps
    // the raw mapping's head so an aligned interior range frees whole).
    std::function<void (void* p, size_t bytes)> free;
    // Lock [p, p + bytes) (mlock / VirtualLock).  True on success; false on refusal (the range
    // stays as it was - the check reports the shortfall).
    std::function<bool (void*, size_t)> lock;
    // Unlock [p, p + bytes) (munlock / VirtualUnlock).  True on success.
    std::function<bool (void*, size_t)> unlock;
    // DMA-register [p, p + bytes) (the Ledger backend's register_host / the route's
    // routed_cudaHostRegister).  True on success.
    std::function<bool (void*, size_t)> reg;
    // Unregister [p, p + bytes).  True on success.
    std::function<bool (void*)> unreg;
    // The one-shot log (the house logger's shape).
    std::function<void (const std::string& msg)> log;
};

// Fill `ops` with the platform's default arena shapes (ARCH 5.7 "Host locking per OS"):
//   Linux:   a 2 MiB-aligned anonymous mapping, mlock / munlock;
//   Windows: VirtualAlloc + VirtualLock / VirtualUnlock, the working-set ceiling raised beside
//            the lock (SetProcessWorkingSetSizeEx) - COMPILE-ONLY off Windows;
//   macOS:   nothing (returns false: the wired-limit check is the whole of dedicated there,
//            ARCH 17.1 - no mlock path).
// When `backend` is given, reg/unreg DMA-register through the Ledger backend (the plan's "DMA
// registration via the Ledger backend"); left empty otherwise (the engine wires the route's
// registration itself, so its Ledger record stays balanced).
bool platform_lock_ops(LockOps& ops, saguaro::mem::Backend* backend = nullptr);

// The ROCm shape (ARCH 5.6 + 5.7): the arena arrives pinned - the backend's pinned host alloc
// (hipHostMalloc) within the TTM limit (CTX-3a: DMA-pinned host memory is at most pages_limit;
// `ttm_limit_bytes` caps the arena, 0 = the backend's own limit binds).  No mlock and no
// registration (hipHostRegister does not pin), and a lock is counted only when VmPin shows it -
// pin_check's rocm arm.  False when the backend refuses pinned host memory.
bool rocm_lock_ops(LockOps& ops, saguaro::mem::Backend& backend, size_t ttm_limit_bytes);

// The lock arena: the guarantee's host share + the expert RAM tier, locked and registered at
// load (MEM-11).  lock() allocates, locks and registers one range; lock_range() does the same
// for a range the caller already owns (the engine's own pools' memory).  A refusal leaves the
// ranges locked so far standing - the pin check reports the shortfall and the load continues
// shared on the loud line (UPDATE D-041); nothing is silently given back or retried.
// release_all() unlocks, unregisters and frees
// everything held (the teardown; the engine holds the guarantee for the process's lifetime - its
// arena outlives every block, like the process Ledger).  The arena has NO internal locking: the
// load is single-threaded by contract (the review's F3) - a multi-threaded caller must serialise
// lock()/lock_range()/release_all() around it.
class LockArena {
public:
    explicit LockArena(LockOps ops) : ops_(std::move(ops)) {}
    ~LockArena() { release_all(); }

    LockArena(const LockArena&) = delete;
    LockArena& operator=(const LockArena&) = delete;

    // Allocate + lock + register `bytes`.  False on the first refusal (the bytes locked so far
    // stay locked; see the class note).  True when the whole ask stands.
    bool lock(size_t bytes);

    // mlock + register a range the caller owns.  False on refusal (the range's earlier state
    // stands; the check reports it).
    bool lock_range(void* p, size_t bytes);

    // The views (the load line and the pin check read them).
    uint64_t locked_bytes() const { return locked_; }
    uint64_t registered_bytes() const { return registered_; }
    size_t range_count() const { return ranges_.size(); }

    // Unlock + unregister + free everything held, in that order (a range that fails to unlock
    // stays counted as locked - the conservative side: the check then reports what stands).
    void release_all();

private:
    struct Range {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool locked = false;
        bool registered = false;
        bool owned = false;   // lock()'s range (the arena frees it); lock_range()'s it does not
    };

    // Lock + register one tabled range (the caller pushed it): the lock first (a refusal leaves
    // the range unlocked but tabled - release_all() still frees what lock() allocated), then the
    // registration (a refusal keeps the pages locked, reports once, and fails the range - the
    // check then reports what stands).
    bool lock_range_entry(Range& held);

    LockOps ops_;
    uint64_t locked_ = 0;
    uint64_t registered_ = 0;
    std::vector<Range> ranges_;
};

}  // namespace saguaro::platform