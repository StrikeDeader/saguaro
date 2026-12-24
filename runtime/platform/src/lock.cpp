// runtime/platform/src/lock.cpp - the platform lock library's platform calls (p3-memory-modes,
// 1.4 P3 item 8; ref/ARCH-saguaro.md 5.7 "Host locking per OS"; ref/SPEC-saguaro.md MEM-11,
// ERR-12; ref/DECISIONS.md D-008, D-020).  One source, three shapes, each behind its own guard -
// the Linux arm (mlock of 2 MiB-aligned arenas, /proc/self/status's VmLck / VmPin,
// RLIMIT_MEMLOCK) is the one this tree's CPU builds compile and the CPU unit test runs against
// fake seams; the Windows arm (SetProcessWorkingSetSizeEx + VirtualLock) is COMPILE-ONLY off
// Windows (the Windows engine build is where it compiles and runs); the macOS arm is the
// wired-limit check (iogpu.wired_limit_mb) - the Metal heaps themselves are P10 (ARCH 17.1).
//
// MEM-1: no raw device allocation here - the DMA registration and the pinned alloc are injected
// (LockOps / the Backend); the only raw calls are the OS's own (mmap/mlock/munmap/munlock,
// getrlimit, sysctl), which is what a platform library is.  The engine wires its own ops through
// the route (strata::mem_route's routed_cudaHostRegister records what it registers) and the
// runtime's own wiring goes through the Ledger backend's register_host.
#include "saguaro/platform/lock.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include "platform/mac/mac_memory.hpp"   // MU-5: the one iogpu.wired_limit_mb reader (runtime/mem's Mac platform layer)
#endif

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>   // PROCESS_MEMORY_COUNTERS, K32GetProcessMemoryInfo
#endif

namespace saguaro::platform {

LockOs detect_lock_os() {
#if defined(_WIN32)
    return LockOs::windows_workingset;
#elif defined(__APPLE__)
    return LockOs::macos_wired;
#else
    return LockOs::linux_mlock;
#endif
}

// ---- the figures (MEM-11's load check) ----------------------------------------------------------------

bool parse_status_field_kb(std::string_view text, std::string_view key, uint64_t& out_bytes) {
    // One "Key:  NNN kB" line (the /proc/self/status shape); kB -> bytes.  The first occurrence
    // with a usable value decides (the file carries each key once); a malformed or absurd value
    // reads as absent - unknown, never a wrong number (load_plan.hpp's first_uint rule).
    const std::string prefix = std::string(key) + ":";
    size_t at = 0;
    while ((at = text.find(prefix, at)) != std::string_view::npos) {
        size_t p = at + prefix.size();
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
        uint64_t kb = 0;
        bool any = false;
        bool absurd = false;
        while (p < text.size() && text[p] >= '0' && text[p] <= '9') {
            if (kb > (std::numeric_limits<uint64_t>::max)() / 10) { absurd = true; break; }
            kb = kb * 10 + uint64_t(text[p] - '0');
            any = true;
            ++p;
        }
        if (!any || absurd || kb > (uint64_t(1) << 36)) return false;  // > 64 PiB in kB: not RAM
        out_bytes = kb * 1024;
        return true;
    }
    return false;
}

PinFigures read_pin_figures(const std::string& status_path) {
    PinFigures f;
#if defined(__linux__)
    std::FILE* in = std::fopen(status_path.c_str(), "rb");
    if (in == nullptr) return f;   // unreadable: known stays false (the check fails safe)
    std::string text;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, in)) > 0) text.append(buf, n);
    std::fclose(in);
    f.known = true;
    (void) parse_status_field_kb(text, "VmLck", f.vmlck_bytes);
    (void) parse_status_field_kb(text, "VmPin", f.vmpin_bytes);
#elif defined(_WIN32)
    // The working set after the locks, as engines/qfn's host_telemetry.cpp reads it
    // (approximate - WDDM has no per-process locked-bytes figure, MEM-3's own rule's shape).
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        f.known = true;
        f.locked_working_set = (uint64_t) pmc.WorkingSetSize;
    }
#elif defined(__APPLE__)
    // iogpu.wired_limit_mb (CTX-3a): the raised wired limit, 0 = not raised (the term does not
    // bind) - the same reader the plan's Metal facts use (generate.cpp's probe_metal_facts).
    if (const uint64_t wired = saguaro::mem::mac_wired_limit_bytes(); wired > 0) {
        f.known = true;
        f.wired_limit_bytes = wired;
    }
#else
    f.known = false;   // a platform with no reader: the check fails safe (unknown is 0, never a vouch)
#endif
    return f;
}

// ---- the rlimit (the fix line's number) ------------------------------------------------------------------

LockLimits real_lock_limits() {
    LockLimits l;
#if defined(__linux__)
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        l.known = true;
        l.memlock_bytes = rl.rlim_cur == RLIM_INFINITY ? ~(uint64_t) 0 : (uint64_t) rl.rlim_cur;
    }
#endif
    // Windows has no rlimit: the lock-pages privilege (SeLockMemoryPrivilege) is setup's check
    // and grant (P11 - this job does not touch it); macOS has neither (the wired limit is the
    // figure, read_pin_figures' arm).
    return l;
}

LockLimits read_lock_limits(const LimitReader& reader) {
    return reader ? reader() : real_lock_limits();
}

// ---- the pin check ----------------------------------------------------------------------------------------

namespace {

std::string gib1(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.1f", (double) bytes / (double) (1024ull * 1024ull * 1024ull));
    return buf;
}

std::string limit_figure(uint64_t bytes) {
    // The fix line's limit figure: MiB under a GiB, GiB at or past it (the example's "8 MiB");
    // ~0 is the unlimited the reader maps RLIM_INFINITY to.
    char buf[48];
    if (bytes == ~(uint64_t) 0) return "unlimited";
    if (bytes < 1024ull * 1024ull * 1024ull)
        std::snprintf(buf, sizeof buf, "%.0f MiB", (double) bytes / (double) (1024ull * 1024ull));
    else
        std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) (1024ull * 1024ull * 1024ull));
    return buf;
}

}  // namespace

PinVerdict pin_check(uint64_t want_bytes, const PinFigures& figures, bool rocm, LockOs os) {
    PinVerdict v;
    v.want = want_bytes;
    v.os = os;
    switch (os) {
        case LockOs::linux_mlock:
            if (rocm) {
                // ROCm (MEM-11, D-039): hipHostRegister does not pin - a lock is counted only
                // when VmPin shows it (hipHostMalloc within TTM does).  VmLck alone never passes.
                v.ok = figures.vmpin_bytes >= want_bytes;
                v.have = figures.vmpin_bytes;
                if (!v.ok) v.failing = "VmPin";
            } else {
                // CUDA on Linux (ARCH 5.7): VmLck AND VmPin >= plan.  The failing figure is the
                // one the line leads with - VmLck first (the mlock the rlimit fix names).
                v.ok = figures.vmlck_bytes >= want_bytes && figures.vmpin_bytes >= want_bytes;
                v.have = figures.vmlck_bytes < figures.vmpin_bytes ? figures.vmlck_bytes : figures.vmpin_bytes;
                if (figures.vmlck_bytes < want_bytes) v.failing = "VmLck";
                else if (figures.vmpin_bytes < want_bytes) v.failing = "VmPin";
            }
            break;
        case LockOs::windows_workingset:
            v.ok = figures.locked_working_set >= want_bytes;
            v.have = figures.locked_working_set;
            if (!v.ok) v.failing = "working set";
            break;
        case LockOs::macos_wired:
            // Apple (MEM-11): the wired limit - setup offered raising iogpu.wired_limit_mb and
            // the load check confirms it took effect.  0 (not raised) fails any real want.
            v.ok = figures.wired_limit_bytes >= want_bytes;
            v.have = figures.wired_limit_bytes;
            if (!v.ok) v.failing = "wired limit";
            break;
    }
    return v;
}

std::string pin_failure_line(const PinVerdict& v, uint64_t memlock_limit, const char* unit) {
    const std::string have = gib1(v.have);
    const std::string want = gib1(v.want);
    switch (v.os) {
        case LockOs::linux_mlock: {
            std::string s = v.failing + " " + have + " of " + want + " GiB: ";
            if (v.failing == "VmPin") {
                // Review F4: the pages locked but never became pinned bytes - the DMA registration
                // (cudaHostRegister) refused them, or the driver's pinned-memory ceiling bound
                // (ROCm: the TTM limit).  RLIMIT_MEMLOCK gates the mlock, so it is NOT the culprit
                // here - the line must not point at the RAM or the memory cap for this arm.
                s += "the locked pages never became pinned bytes - the DMA registration refused "
                     "them (cudaHostRegister, or the driver's pinned-memory ceiling: ROCm's TTM "
                     "limit); LimitMEMLOCK is not the binding figure - check the driver and "
                     "dmesg, or run ./saguaro.sh --setup";
            } else if (memlock_limit == ~(uint64_t) 0) {
                s += "the lock was refused with LimitMEMLOCK unlimited - what stopped it is the "
                     "cgroup's memory cap or the box's RAM; check the cgroup (memory.max) and the "
                     "free RAM, or run ./saguaro.sh --setup";
            } else if (memlock_limit < v.want) {
                s += "LimitMEMLOCK is " + limit_figure(memlock_limit) + " in " + unit +
                     "; run ./saguaro.sh --setup or set LimitMEMLOCK=infinity";
            } else {
                // the limit allows the ask and the lock still fell short: the RAM itself is the
                // ceiling - say so with the numbers rather than sending the user at a limit that
                // is not binding.
                s += "LimitMEMLOCK is " + limit_figure(memlock_limit) + " (enough for the ask) - "
                     "the box's RAM or the cgroup's memory cap stopped the lock; check the free "
                     "RAM and memory.max, or run ./saguaro.sh --setup";
            }
            return s;
        }
        case LockOs::windows_workingset:
            return v.failing + " " + have + " of " + want + " GiB: the lock-pages privilege "
                   "(SeLockMemoryPrivilege) is not granted to this account - run ./saguaro.sh "
                   "--setup, which checks the privilege and prints the grant";
        case LockOs::macos_wired:
            return macos_wired_fix_line(v.want);
    }
    return v.failing + " " + have + " of " + want + " GiB";
}

std::string macos_wired_fix_line(uint64_t want_bytes) {
    const uint64_t mib = (want_bytes + (1024ull * 1024ull - 1)) / (1024ull * 1024ull);
    return "wired limit short of " + gib1(want_bytes) + " GiB: raise it - sysctl "
           "iogpu.wired_limit_mb=" + std::to_string(mib) + " (the persistent form in "
           "/Library/LaunchDaemons); run ./saguaro.sh --setup, which offers the raise";
}

// ---- the lock ops (ARCH 5.7's per-OS shapes) ---------------------------------------------------------------

#if defined(__linux__)
namespace {

// The 2 MiB-aligned anonymous mapping (ARCH 5.7: THP-sized arenas).  The raw mapping's head is
// kept in a side map so the aligned interior range frees whole (munlock + munmap on the RAW
// pointer).  hugetlbfs (MAP_HUGETLB) is the configured-box decision, not this library's.
struct AlignedMap {
    void* raw = nullptr;
    size_t raw_bytes = 0;
    void* aligned = nullptr;
};

// The side map is NOT synchronised: the library's contract is load-time, single-threaded use
// (the LockArena is a load-time object - ARCH 2.4's rule); a future multi-threaded caller must
// serialise alloc/free/lock around it (the review's F3).
std::vector<AlignedMap>& aligned_maps() {
    static std::vector<AlignedMap> m;
    return m;
}

void* linux_arena_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    const size_t align = kArenaAlignBytes;
    void* raw = mmap(nullptr, bytes + align - 1, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t addr = (uintptr_t) raw;
    const uintptr_t aligned_addr = (addr + align - 1) / align * align;
    aligned_maps().push_back(AlignedMap{raw, bytes + align - 1, (void*) aligned_addr});
    return (void*) aligned_addr;
}

void linux_arena_free(void* p, size_t bytes) {
    (void) bytes;
    auto& m = aligned_maps();
    for (size_t i = m.size(); i-- > 0;) {
        if (m[i].aligned != p) continue;
        munmap(m[i].raw, m[i].raw_bytes);
        m.erase(m.begin() + (long) i);
        return;
    }
    // Not one of ours (an injected allocator's range): the caller's own free answers it.
}

bool linux_mlock_range(void* p, size_t bytes) { return mlock(p, bytes) == 0; }
bool linux_munlock_range(void* p, size_t bytes) { return munlock(p, bytes) == 0; }

}  // namespace
#endif  // __linux__

#if defined(_WIN32)
namespace {

// ARCH 5.7's Windows shape: SetProcessWorkingSetSizeEx + VirtualLock.  The lock-pages privilege
// (SeLockMemoryPrivilege) is setup's check and grant (P11); without it VirtualLock fails and the
// pin check (the locked working set) reports the shortfall.  The working-set ceiling grows with
// the locks: the min working set is what stays resident, the max stays unbounded so the trimmer
// never takes the locked pages out from under VirtualLock.
// NOT synchronised, like aligned_maps()' side map: load-time, single-threaded use by contract;
// a future multi-threaded caller must serialise (the review's F3).
uint64_t& windows_locked_total() {
    static uint64_t total = 0;
    return total;
}

bool windows_lock_range(void* p, size_t bytes) {
    windows_locked_total() += bytes;
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T) windows_locked_total(), (SIZE_T) -1, 0);
    return VirtualLock(p, bytes) != 0;
}

bool windows_unlock_range(void* p, size_t bytes) {
    const bool ok = VirtualUnlock(p, bytes) != 0;
    if (ok && windows_locked_total() >= bytes) windows_locked_total() -= bytes;
    return ok;
}

}  // namespace
#endif  // _WIN32

bool platform_lock_ops(LockOps& ops, saguaro::mem::Backend* backend) {
#if defined(__linux__)
    ops.alloc = linux_arena_alloc;
    ops.free = linux_arena_free;
    ops.lock = linux_mlock_range;
    ops.unlock = linux_munlock_range;
#elif defined(_WIN32)
    ops.alloc = [](size_t bytes) -> void* {
        return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    };
    ops.free = [](void* p, size_t) { VirtualFree(p, 0, MEM_RELEASE); };
    ops.lock = windows_lock_range;
    ops.unlock = windows_unlock_range;
    // No reg/unreg: WDDM has no DMA registration path (the pin figure is the locked working
    // set, and the privilege is setup's check - P11).
#else
    // macOS (ARCH 17.1): no mlock path - the wired-limit check is the whole of dedicated there.
    (void) ops;
    (void) backend;
    return false;
#endif
    if (backend != nullptr) {
        saguaro::mem::Backend* b = backend;
        ops.reg = [b](void* p, size_t bytes) {
            return b->register_host(p, bytes) == saguaro::mem::BackendError::ok;
        };
        ops.unreg = [b](void* p) { return b->unregister_host(p) == saguaro::mem::BackendError::ok; };
    }
    return true;
}

bool rocm_lock_ops(LockOps& ops, saguaro::mem::Backend& backend, size_t ttm_limit_bytes) {
    // ARCH 5.6 + 5.7: the arena arrives pinned - the backend's pinned host alloc (hipHostMalloc)
    // within the TTM limit (CTX-3a).  No mlock, no registration (hipHostRegister does not pin);
    // a lock is counted only when VmPin shows it (pin_check's rocm arm).  An ask past the limit is
    // REFUSED, never truncated (the ops' alloc contract is whole-or-nothing - the pin check then
    // reports the shortfall; the driver's own TTM refusal is the second guard).
    ops.alloc = [&backend, ttm_limit_bytes](size_t bytes) -> void* {
        if (bytes == 0) return nullptr;
        if (ttm_limit_bytes != 0 && bytes > ttm_limit_bytes) return nullptr;
        void* p = nullptr;
        if (backend.alloc_host(bytes, true, &p) != saguaro::mem::BackendError::ok) return nullptr;
        return p;
    };
    ops.free = [&backend](void* p, size_t) { (void) backend.free_host(p); };
    ops.lock = [](void*, size_t) { return true; };   // the memory arrives pinned (hipHostMalloc)
    ops.unlock = [](void*, size_t) { return true; };
    ops.reg = [](void*, size_t) { return true; };
    ops.unreg = [](void*) { return true; };
    return true;
}

// ---- the lock arena ----------------------------------------------------------------------------------------

bool LockArena::lock(size_t bytes) {
    if (bytes == 0) return true;
    if (!ops_.alloc) return false;
    void* p = ops_.alloc(bytes);
    if (p == nullptr) return false;
    Range r;
    r.ptr = p;
    r.bytes = bytes;
    r.owned = true;
    ranges_.push_back(r);
    // The refusal stands: the range stays in the table (locked = false) so release_all() still
    // frees the memory - the check reports the shortfall, D-020 stops the load, and nothing is
    // silently given back or retried.
    return lock_range_entry(ranges_.back());
}

bool LockArena::lock_range(void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return false;
    Range r;
    r.ptr = p;
    r.bytes = bytes;
    ranges_.push_back(r);
    return lock_range_entry(ranges_.back());
}

bool LockArena::lock_range_entry(Range& held) {
    if (ops_.lock && !ops_.lock(held.ptr, held.bytes)) return false;
    held.locked = true;
    locked_ += held.bytes;
    if (ops_.reg && !ops_.reg(held.ptr, held.bytes)) {
        // The registration was refused: the pages stay locked (nothing is silently given back),
        // but the range is not registered - the pin check then reports what stands (the ROCm arm
        // counts VmPin only, so a refusal there fails the check by design, D-039).
        if (ops_.log)
            ops_.log("saguaro: lock: the DMA registration was refused for " +
                     std::to_string(held.bytes) + " bytes (the pages stay locked; the check reports "
                     "what stands)");
        return false;
    }
    if (ops_.reg) {
        held.registered = true;
        registered_ += held.bytes;
    }
    return true;
}

void LockArena::release_all() {
    for (auto it = ranges_.rbegin(); it != ranges_.rend(); ++it) {
        Range& r = *it;
        if (r.registered && ops_.unreg) (void) ops_.unreg(r.ptr);
        if (r.locked && ops_.unlock) (void) ops_.unlock(r.ptr, r.bytes);
        if (r.owned && ops_.free) ops_.free(r.ptr, r.bytes);
    }
    ranges_.clear();
    locked_ = 0;
    registered_ = 0;
}

}  // namespace saguaro::platform