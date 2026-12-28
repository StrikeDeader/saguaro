// @rule MEM-11
// @rule ERR-12
// runtime/platform/tests/lock_test.cpp - the p3-memory-modes CPU unit test (1.4 P3 item 8;
// MEM-11, ARCH 5.7 "Host locking per OS", D-020; ref/PLAN-p3-memory-modes.md step 4: "lock success,
// partial lock -> stop with numbers, ROCm VmPin rule").  The whole lock library runs on a CPU
// against the plan's fake seams - a fake /proc/self/status (the status file's path), fake rlimits
// (the LimitReader) and fake LockOps - no GPU, no CUDA, no root, no real lock needed (the
// ledger_test / settings_file_test pattern).  The engine's dedicated load (generate.cpp's dedicated
// step) and the glue's stop/forced decision are memory_modes_test's (engines/qfn); this test pins
// the library: the arena's lock/refusal/release, the figures' parsers, the pin check's three
// platform arms (Linux CUDA's VmLck AND VmPin, ROCm's VmPin-only rule, Windows' working set,
// macOS' wired limit) and the ERR-12 fix line's numbers.
#include "saguaro/platform/lock.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace saguaro::platform;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

const uint64_t GI = 1024ull * 1024ull * 1024ull;
const uint64_t MI = 1024ull * 1024ull;

// The fake ops (the plan's seams): every call counted, the lock and the registration answerable
// per call (the refusal arms).  The allocator hands out page-aligned blocks (the arena's 2 MiB
// alignment is the DEFAULT allocator's contract - the fake stands in for any injected allocator).
struct FakeOps {
    LockOps ops;
    int alloc_calls = 0, free_calls = 0, lock_calls = 0, unlock_calls = 0, reg_calls = 0, unreg_calls = 0;
    int log_calls = 0;
    bool lock_ok = true;
    bool reg_ok = true;
    std::vector<std::string> order;   // release_all's per-range order, one entry per call
    std::vector<void*> live;

    FakeOps() {
        ops.alloc = [this](size_t bytes) -> void* {
            ++alloc_calls;
            void* p = std::malloc(bytes == 0 ? 1 : bytes);
            if (p != nullptr) live.push_back(p);
            return p;
        };
        ops.free = [this](void* p, size_t) {
            ++free_calls;
            order.push_back("free");
            for (auto it = live.begin(); it != live.end(); ++it)
                if (*it == p) { live.erase(it); break; }
            std::free(p);
        };
        ops.lock = [this](void*, size_t) {
            ++lock_calls;
            order.push_back(lock_ok ? "lock" : "lock-refused");
            return lock_ok;
        };
        ops.unlock = [this](void*, size_t) { ++unlock_calls; order.push_back("unlock"); return true; };
        ops.reg = [this](void*, size_t) {
            ++reg_calls;
            order.push_back(reg_ok ? "reg" : "reg-refused");
            return reg_ok;
        };
        ops.unreg = [this](void*) { ++unreg_calls; order.push_back("unreg"); return true; };
        ops.log = [this](const std::string&) { ++log_calls; };
    }
};

// The fake Ledger backend (ledger_test's shape): the registration calls counted, the pinned host
// alloc's size and flag recorded (the ROCm arm's TTM cap reads them).
class FakeBackend : public saguaro::mem::Backend {
public:
    saguaro::mem::BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void) dev; (void) bytes;
        *ptr = nullptr;
        return saguaro::mem::BackendError::unsupported;
    }
    saguaro::mem::BackendError free_device(void* ptr) override { (void) ptr; return saguaro::mem::BackendError::unsupported; }
    saguaro::mem::BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        ++host_alloc_calls;
        last_host_bytes = bytes;
        last_host_pinned = pinned;
        *ptr = std::malloc(bytes == 0 ? 1 : bytes);
        return *ptr != nullptr ? saguaro::mem::BackendError::ok : saguaro::mem::BackendError::out_of_memory;
    }
    saguaro::mem::BackendError free_host(void* ptr) override { std::free(ptr); return saguaro::mem::BackendError::ok; }
    saguaro::mem::BackendError register_host(void* ptr, size_t bytes) override {
        ++reg_calls;
        last_reg_bytes = bytes;
        (void) ptr;
        return saguaro::mem::BackendError::ok;
    }
    saguaro::mem::BackendError unregister_host(void* ptr) override {
        ++unreg_calls;
        (void) ptr;
        return saguaro::mem::BackendError::ok;
    }
    saguaro::mem::BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void) dev; (void) free_bytes; (void) total_bytes;
        return saguaro::mem::BackendError::unsupported;
    }
    const char* name() const override { return "fake"; }

    int host_alloc_calls = 0, reg_calls = 0, unreg_calls = 0;
    size_t last_host_bytes = 0, last_reg_bytes = 0;
    bool last_host_pinned = false;
};

// A fake /proc/self/status file (the plan's seam): written once, read by path.
std::string write_fake_status(const std::string& name, const std::string& body) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (f == nullptr) { std::fprintf(stderr, "FAIL: cannot write %s\n", p.c_str()); std::exit(1); }
    std::fwrite(body.data(), 1, body.size(), f);
    std::fclose(f);
    return p.string();
}

}  // namespace

int main() {
    // ---- the platform and the status parser (fake /proc/self/status) --------------------------------
    {
#if defined(__linux__)
        check(detect_lock_os() == LockOs::linux_mlock, "detect_lock_os on Linux");
#endif
        uint64_t v = 0;
        check(parse_status_field_kb("VmLck:\t   12345 kB\nVmPin:\t678 kB\n", "VmLck", v) &&
                  v == 12345ull * 1024,
              "parse_status_field_kb: VmLck's kB -> bytes");
        check(!parse_status_field_kb("VmLck:\t   12345 kB\n", "VmPin", v), "absent key reads as absent");
        check(!parse_status_field_kb("VmLck:  abc kB\n", "VmLck", v), "malformed value reads as absent");
        check(!parse_status_field_kb("VmLck: 99999999999999999999999 kB\n", "VmLck", v),
              "absurd value reads as absent");
        check(parse_status_field_kb("VmPin:    96 kB\n", "VmPin", v) && v == 96ull * 1024,
              "parse_status_field_kb: VmPin");
        // the reader on a fake status file (the plan's "fake /proc/self/status")
        const std::string path = write_fake_status(
            "saguaro_lock_test_status",
            "Name:\tstrata\nState:\tR (running)\nVmLck:\t   12345 kB\nVmPin:\t   6789 kB\n");
        const PinFigures fig = read_pin_figures(path);
#if defined(__linux__)   // (the reader is Linux's)
        check(fig.known, "read_pin_figures: the fake status is known");
        check(fig.vmlck_bytes == 12345ull * 1024 && fig.vmpin_bytes == 6789ull * 1024,
              "read_pin_figures: VmLck + VmPin parsed");
#else
        (void) fig;
#endif
        std::remove(path.c_str());
        const PinFigures missing = read_pin_figures("/proc/self/status/absent/no/such/file");
        check(!missing.known, "an unreadable status reads as unknown (never a wrong number)");
    }

    // ---- the rlimit's seam (the plan's "fake rlimits") ------------------------------------------------
    {
        LockLimits fake;
        fake.known = true;
        fake.memlock_bytes = 8 * MI;
        const LockLimits got = read_lock_limits([&fake] { return fake; });
        check(got.known && got.memlock_bytes == 8 * MI, "read_lock_limits: the fake reader's answer");
        const LockLimits real = read_lock_limits();
#if defined(__linux__)
        check(real.known, "read_lock_limits: the real reader knows on Linux");
#else
        (void) real;
#endif
    }

    // ---- the pin check: Linux CUDA's VmLck AND VmPin --------------------------------------------------
    {
        const uint64_t want = 96 * GI + 400 * MI;   // the example's 96.4 GiB
        PinFigures both;
        both.known = true;
        both.vmlck_bytes = want;
        both.vmpin_bytes = want;
        const PinVerdict ok = pin_check(want, both, false, LockOs::linux_mlock);
        check(ok.ok && ok.failing.empty(), "CUDA arm: VmLck AND VmPin at the plan pass");

        PinFigures lck_short = both;
        lck_short.vmlck_bytes = 12 * GI;   // the example's 12.0
        const PinVerdict v1 = pin_check(want, lck_short, false, LockOs::linux_mlock);
        check(!v1.ok && v1.failing == "VmLck" && v1.have == 12 * GI,
              "CUDA arm: VmLck short fails on VmLck with the numbers");

        PinFigures pin_short = both;
        pin_short.vmpin_bytes = 64 * MI;   // the registration refused (the mlock stands)
        const PinVerdict v2 = pin_check(want, pin_short, false, LockOs::linux_mlock);
        check(!v2.ok && v2.failing == "VmPin" && v2.have == 64 * MI,
              "CUDA arm: VmPin short fails on VmPin (the mlock alone never passes)");

        const PinVerdict unknown = pin_check(want, PinFigures{}, false, LockOs::linux_mlock);
        check(!unknown.ok, "unknown figures fail safe (a guarantee the process cannot show is not locked)");
    }

    // ---- the ROCm VmPin rule (MEM-11, D-039: a lock counts only when VmPin shows it) -------------------
    {
        const uint64_t want = 49 * GI;   // mortar's TTM figure
        PinFigures reg_only;   // hipHostRegister's memory: VmLck shows it, VmPin does not
        reg_only.known = true;
        reg_only.vmlck_bytes = 100 * GI;
        reg_only.vmpin_bytes = 0;
        const PinVerdict v1 = pin_check(want, reg_only, true, LockOs::linux_mlock);
        check(!v1.ok && v1.failing == "VmPin", "ROCm arm: VmLck alone never passes (hipHostRegister does not pin)");

        PinFigures pinned;   // hipHostMalloc within TTM: VmPin shows it
        pinned.known = true;
        pinned.vmlck_bytes = 0;
        pinned.vmpin_bytes = 49 * GI;
        const PinVerdict v2 = pin_check(want, pinned, true, LockOs::linux_mlock);
        check(v2.ok, "ROCm arm: VmPin at the plan passes (hipHostMalloc within TTM)");

        // the same figures on the CUDA arm need BOTH - the ROCm relaxation is ROCm's only
        const PinVerdict v3 = pin_check(want, pinned, false, LockOs::linux_mlock);
        check(!v3.ok && v3.failing == "VmLck", "the VmPin-only pass is the ROCm arm's; CUDA needs both");
    }

    // ---- the Windows and macOS arms (compile-only here; the checks and lines are platform-free) --------
    {
        const uint64_t want = 8 * GI;
        PinFigures ws;
        ws.known = true;
        ws.locked_working_set = want;
        check(pin_check(want, ws, false, LockOs::windows_workingset).ok, "Windows arm: the working set at the plan");
        ws.locked_working_set = want - 1;
        const PinVerdict v = pin_check(want, ws, false, LockOs::windows_workingset);
        check(!v.ok && v.failing == "working set", "Windows arm: a byte short fails on the working set");

        PinFigures wired;
        wired.known = true;
        wired.wired_limit_bytes = want;
        check(pin_check(want, wired, false, LockOs::macos_wired).ok, "macOS arm: the wired limit at the plan");
        check(!pin_check(want, PinFigures{}, false, LockOs::macos_wired).ok,
              "macOS arm: an unraised wired limit (0) fails any real want");
    }

    // ---- the ERR-12 fix line (D-020: the numbers and the fix) ------------------------------------------
    {
        const uint64_t want = 96 * GI + 400 * MI;
        PinFigures fig;
        fig.known = true;
        fig.vmlck_bytes = 12 * GI;
        fig.vmpin_bytes = 12 * GI;
        const PinVerdict v = pin_check(want, fig, false, LockOs::linux_mlock);
        // the plan's example's shape, to the digit: "VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB
        // in saguaro.service; run ./saguaro.sh --setup or set LimitMEMLOCK=infinity"
        const std::string line = pin_failure_line(v, 8 * MI);
        check(line.rfind("VmLck 12.0 of 96.4 GiB: LimitMEMLOCK is 8 MiB in saguaro.service; "
                         "run ./saguaro.sh --setup or set LimitMEMLOCK=infinity", 0) == 0,
              "the fix line is the plan's example's shape");
        const std::string unlimited = pin_failure_line(v, ~(uint64_t) 0);
        check(unlimited.find("LimitMEMLOCK unlimited") != std::string::npos &&
                  unlimited.find("cgroup") != std::string::npos,
              "an unlimited limit points at the cgroup / the RAM, not at itself");
        const std::string enough = pin_failure_line(v, 100 * GI);
        check(enough.find("enough for the ask") != std::string::npos,
              "a limit over the ask says the RAM stopped it, not the limit");
        // the review's F4: a VmPin short with a sufficient rlimit is the DMA registration's
        // refusal, not the RAM's - the line must not point at the memory cap for that arm.
        PinFigures reg_refused = fig;
        reg_refused.vmlck_bytes = want;   // the mlock holds (VmLck at the ask)
        reg_refused.vmpin_bytes = 0;      // the registration refused every page (VmPin empty)
        const PinVerdict vr2 = pin_check(want, reg_refused, false, LockOs::linux_mlock);
        check(vr2.failing == "VmPin", "the registration refusal fails on VmPin");
        const std::string reg_line = pin_failure_line(vr2, 100 * GI);
        check(reg_line.find("registration") != std::string::npos &&
                  reg_line.find("memory.max") == std::string::npos,
              "a VmPin short under a sufficient limit names the registration, not the RAM / the cgroup");
        PinFigures pin_short = fig;
        pin_short.vmpin_bytes = 0;
        const PinVerdict vr = pin_check(want, pin_short, true, LockOs::linux_mlock);
        check(pin_failure_line(vr, 8 * MI).rfind("VmPin 0.0 of 96.4 GiB:", 0) == 0,
              "the ROCm arm's line leads with VmPin");
        const std::string wline = pin_failure_line(
            pin_check(8 * GI, PinFigures{}, false, LockOs::windows_workingset), 0);
        check(wline.find("SeLockMemoryPrivilege") != std::string::npos,
              "the Windows line names the privilege grant");
        const std::string mline = macos_wired_fix_line(2 * GI);
        check(mline.find("iogpu.wired_limit_mb=2048") != std::string::npos,
              "the macOS line names the sysctl and the MiB figure");
        check(std::string(kMetalHeapLoadNote).find("P10") != std::string::npos,
              "the load line's note says the Metal heaps lock at P10");
    }

    // ---- the lock arena: success, refusal, release order ------------------------------------------------
    {
        FakeOps f;
        LockArena arena(f.ops);
        check(arena.lock(3 * MI), "lock success: the whole ask stands");
        check(arena.locked_bytes() == 3 * MI && arena.registered_bytes() == 3 * MI,
              "lock success: locked and registered counted");
        check(f.alloc_calls == 1 && f.lock_calls == 1 && f.reg_calls == 1,
              "lock success: alloc + lock + reg, one each (the registration at load, never the step)");
        check(arena.lock(2 * MI) && arena.locked_bytes() == 5 * MI, "a second range stacks");
        f.order.clear();   // (the release order alone: the lock/reg calls above are not it)
        arena.release_all();
        check(arena.locked_bytes() == 0 && arena.registered_bytes() == 0 && arena.range_count() == 0,
              "release_all: nothing stands");
        check(f.free_calls == 2 && f.unreg_calls == 2 && f.unlock_calls == 2,
              "release_all: every range unregistered, unlocked and freed");
        // the order: unreg before unlock before free, per range
        bool ordered = f.order.size() == 6;
        for (size_t i = 0; ordered && i < 6; i += 3)
            ordered = f.order[i] == "unreg" && f.order[i + 1] == "unlock" && f.order[i + 2] == "free";
        check(ordered, "release_all's order: unreg, unlock, free");
    }
    {   // the partial lock: the second range refused - the first stands, the refusal is reported
        FakeOps f;
        LockArena arena(f.ops);
        check(arena.lock(1 * MI), "the first range locks");
        f.lock_ok = false;
        check(!arena.lock(2 * MI), "the refused range fails the call");
        check(arena.locked_bytes() == 1 * MI, "the refusal leaves what stands (nothing silently given back)");
        check(f.lock_calls == 2 && f.reg_calls == 1, "the refused range never registers");
        arena.release_all();
        check(f.free_calls == 2, "the refused range's memory is still freed (it was allocated)");
    }
    {   // the registration refused: the pages stay locked, the log says once, the call fails
        FakeOps f;
        f.reg_ok = false;
        LockArena arena(f.ops);
        check(!arena.lock(1 * MI), "a refused registration fails the range");
        check(arena.locked_bytes() == 1 * MI && arena.registered_bytes() == 0,
              "the pages stay locked; nothing registered is counted");
        check(f.log_calls == 1, "the refusal is logged once");
        arena.release_all();
        check(f.unlock_calls == 1 && f.unreg_calls == 0, "release: unlocked, nothing to unregister");
    }
    {   // lock_range: a range the caller owns - released, never freed
        FakeOps f;
        LockArena arena(f.ops);
        char block[4096];
        check(arena.lock_range(block, sizeof block), "lock_range: the caller's range locks");
        check(arena.locked_bytes() == sizeof block, "lock_range: counted");
        arena.release_all();
        check(f.unlock_calls == 1 && f.free_calls == 0, "lock_range's range is unlocked, never freed");
    }

    // ---- the platform's default ops (the real allocator, the fake lock: deterministic) -------------------
    {
        LockOps ops;
#if defined(__linux__) || defined(_WIN32)
        check(platform_lock_ops(ops), "platform_lock_ops fills the platform's shapes");
        check(ops.alloc && ops.free && ops.lock && ops.unlock, "the allocator and the locker are there");
        check(!ops.reg, "no registration without a backend (the engine wires the route's)");
        // the default allocator's 2 MiB alignment (ARCH 5.7's THP-sized arenas) - checked without
        // touching mlock: the fake lock stands in for the platform's (the real one needs the rlimit)
        LockOps probe = ops;
        probe.lock = [](void*, size_t) { return true; };
        probe.unlock = [](void*, size_t) { return true; };
        LockArena arena(probe);
        check(arena.lock(5 * MI), "the default allocator's arena locks");
        arena.release_all();
#if defined(__linux__)
        // the real mlock path, when this box's rlimit allows it (the CI boxes' 8 MiB does; a
        // smaller one skips the arm rather than fail it - the seams above are the plan's test)
        const LockLimits lim = real_lock_limits();
        if (lim.known && lim.memlock_bytes >= 2 * MI) {
            LockOps real_ops;
            platform_lock_ops(real_ops);
            LockArena real_arena(real_ops);
            check(real_arena.lock(1 * MI), "the real mlock path locks under this box's rlimit");
            real_arena.release_all();
        } else {
            std::printf("lock_test: the real-mlock arm skipped (RLIMIT_MEMLOCK under 2 MiB)\n");
        }
#endif
        LockOps with_backend;
        FakeBackend backend;
        check(platform_lock_ops(with_backend, &backend), "platform_lock_ops wires the backend's registration");
        check(with_backend.reg && with_backend.unreg, "reg/unreg come from the Ledger backend");
        LockOps arena_ops = with_backend;
        arena_ops.lock = [](void*, size_t) { return true; };   // (the fake lock: the deterministic arm)
        arena_ops.unlock = [](void*, size_t) { return true; };
        LockArena via_backend(arena_ops);
        check(via_backend.lock(1 * MI) && backend.reg_calls == 1 && backend.last_reg_bytes == 1 * MI,
              "the DMA registration goes through the Ledger backend (the plan's shape)");
        via_backend.release_all();
        check(backend.unreg_calls == 1, "the unregistration goes through the Ledger backend");
#else
        (void) ops;
        check(!platform_lock_ops(ops), "macOS has no mlock path (ARCH 17.1: the wired-limit check is the whole)");
#endif
    }

    // ---- the ROCm shape: hipHostMalloc within TTM, no mlock, no registration ------------------------------
    {
        FakeBackend backend;
        LockOps ops;
        check(rocm_lock_ops(ops, backend, 1 * GI), "rocm_lock_ops wires the pinned host alloc");
        LockArena arena(ops);
        check(!arena.lock(2 * GI), "an ask past the TTM limit is refused, never truncated (CTX-3a)");
        check(backend.host_alloc_calls == 0, "the refused ask never reaches the backend");
        check(arena.lock(1 * GI), "the ROCm arena locks (the memory arrives pinned)");
        check(backend.host_alloc_calls == 1 && backend.last_host_pinned,
              "the arena comes from the backend's PINNED host alloc (hipHostMalloc)");
        check(backend.last_host_bytes == 1 * GI, "the whole ask goes to the backend (the driver's TTM is the second guard)");
        check(arena.locked_bytes() == 1 * GI && arena.registered_bytes() == 1 * GI,
              "the bytes stand (the lock and the registration are no-ops that report what the backend gave)");
        arena.release_all();
        check(backend.reg_calls == 0, "nothing is registered (hipHostRegister does not pin - D-039)");
    }

    std::printf("lock_test: %d checks OK\n", checks);
    return 0;
}