// include/saguaro/platform/host_ram.hpp: MemAvailable under the cgroup limits - v2 memory.max - memory.current (with
// the file-cache credit when asked), v1 memory.limit_in_bytes - memory.usage_in_bytes, the tightest ancestor
// winning - on fixture directories standing in for /proc/meminfo, /proc/self/cgroup and /sys/fs/cgroup.
// CPU only, no GPU.  The engines/qfn tree has its own copy of this rule (tests/core/memory_guard_test.cpp);
// this is the src/ engines' helper's.
#include "saguaro/platform/host_ram.hpp"

#if !defined(__linux__)

#include <cstdio>
int main() {
    using namespace maya::platform;
    RamProbePaths nothing;
    nothing.meminfo = "/nonexistent/meminfo";
    const HostRamFigure u = host_ram_to_size_from(nothing);
    bool ok = !u.known && u.bytes == kUnknownHostRam;
#if defined(__APPLE__)
    const HostRamFigure m = host_ram_to_size_from();
    ok = ok && m.known && m.bytes > 0 && m.bytes < saguaro::mem::mac_phys_bytes();
    std::printf("macOS can give %.2f GiB of %.0f\n", m.bytes / 1073741824.0, saguaro::mem::mac_phys_bytes() / 1073741824.0);
#endif
    std::printf("host_ram_test: %s (the cgroup reader is Linux-only)\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
}

#else

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace fs = std::filesystem;
using namespace maya::platform;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;

struct Fixture {
    fs::path dir;
    Fixture() {
        static int n = 0;
        dir = fs::temp_directory_path() / ("maya_host_ram_" + std::to_string((long) ::getpid()) + "_" +
                                           std::to_string(n++));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir / "cgroup");
    }
    ~Fixture() { std::error_code ec; fs::remove_all(dir, ec); }
    void put(const std::string& rel, const std::string& text) {
        const fs::path p = dir / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p, std::ios::binary) << text;
    }
    void put(const std::string& rel, uint64_t n) { put(rel, std::to_string(n) + "\n"); }
    void meminfo(uint64_t total, uint64_t available) {
        put("meminfo", "MemTotal:       " + std::to_string(total / 1024) + " kB\nMemFree: 1 kB\nMemAvailable:   " +
                           std::to_string(available / 1024) + " kB\n");
    }
    void self(const std::string& text) { put("self_cgroup", text + "\n"); }
    RamProbePaths paths() const {
        return {(dir / "meminfo").string(), (dir / "self_cgroup").string(), (dir / "cgroup").string()};
    }
};

}  // namespace

int main() {
    // meminfo: the two keys, in bytes; absent or unreadable is unknown, not zero
    {
        Fixture f;
        f.meminfo(120 * GiB, 25 * GiB);
        const auto p = f.paths();
        check(meminfo_available_bytes(p.meminfo) == 25 * GiB, "MemAvailable in bytes");
        check(meminfo_total_bytes(p.meminfo) == 120 * GiB, "MemTotal in bytes");
        f.put("meminfo", "MemTotal: 1048576 kB\n");
        check(!meminfo_available_bytes(p.meminfo), "absent MemAvailable is unknown");
        check(meminfo_total_bytes(p.meminfo) == 1 * GiB, "MemTotal alone reads");
        check(!meminfo_available_bytes(p.meminfo + ".gone"), "unreadable meminfo is unknown");
    }
    // no cgroup file, no group directory, "max" everywhere: a host - no terms, the host figure stands
    {
        Fixture f;
        f.meminfo(120 * GiB, 25 * GiB);
        const auto p = f.paths();
        check(!cgroup_headroom_bytes(p), "no /proc/self/cgroup: no terms");
        f.self("0::/a/b");
        check(!cgroup_headroom_bytes(p), "a group directory that is not there: no terms");
        f.put("cgroup/a/b/memory.max", "max\n"); f.put("cgroup/a/b/memory.current", 50 * GiB);
        f.put("cgroup/a/memory.max", "max\n"); f.put("cgroup/a/memory.current", 60 * GiB);
        f.put("cgroup/memory.max", "max\n"); f.put("cgroup/memory.current", 90 * GiB);
        check(!cgroup_headroom_bytes(p), "max at every level is a host");
        check(ram_under_cgroup_limits(25 * GiB, p) == 25 * GiB, "the host figure stands with no terms");
        f.self("0::/");
        f.put("cgroup/memory.max", "max\n"); f.put("cgroup/memory.current", 90 * GiB);
        check(!cgroup_headroom_bytes(p), "the container's own root group at max is a host");
    }
    // v2: the tightest room of the group and its ancestors wins, "max" levels are skipped
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/a/b");
        f.put("cgroup/memory.max", 100 * GiB); f.put("cgroup/memory.current", 90 * GiB);    // 10 GiB of room
        f.put("cgroup/a/memory.max", 60 * GiB); f.put("cgroup/a/memory.current", 58 * GiB);  // 2 GiB of room
        f.put("cgroup/a/b/memory.max", "max\n"); f.put("cgroup/a/b/memory.current", 50 * GiB);
        const auto p = f.paths();
        check(cgroup_headroom_bytes(p) == 2 * GiB, "tightest ancestor wins");
        check(ram_under_cgroup_limits(80 * GiB, p) == 2 * GiB, "the decision reads the cgroup's room");
        f.put("cgroup/a/memory.current", 59 * GiB + 512 * MiB);
        check(cgroup_headroom_bytes(p) == 512 * MiB, "the room follows memory.current");
        f.put("cgroup/a/memory.current", 61 * GiB);
        check(cgroup_headroom_bytes(p) == 0, "usage over the limit is a known zero, not unknown");
        f.put("cgroup/a/memory.current", 10 * GiB);
        check(cgroup_headroom_bytes(p) == 10 * GiB, "the root's room wins once the group has more");
        f.meminfo(120 * GiB, 4 * GiB);
        check(ram_under_cgroup_limits(meminfo_available_bytes(p.meminfo).value_or(0), p) == 4 * GiB,
              "MemAvailable bounds a roomy cgroup");
    }
    // a limit that exists but cannot be parsed is skipped, not fatal (the tree's readers have always skipped)
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/a");
        f.put("cgroup/memory.max", 30 * GiB); f.put("cgroup/memory.current", 25 * GiB);
        f.put("cgroup/a/memory.max", "nonsense\n"); f.put("cgroup/a/memory.current", 1 * GiB);
        const auto p = f.paths();
        check(cgroup_headroom_bytes(p) == 5 * GiB, "an unparsable limit is skipped, the ancestor's room stands");
        f.put("cgroup/a/memory.max", 40 * GiB);   // parses, but memory.current is gone: no term from this group
        fs::remove(f.dir / "cgroup/a/memory.current");
        check(cgroup_headroom_bytes(p) == 5 * GiB, "a limit without its usage is no term");
    }
    // the file-cache credit: memory.stat's file less dirty and writeback, never more than memory.current
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/g");
        f.put("cgroup/g/memory.max", 20 * GiB); f.put("cgroup/g/memory.current", 10 * GiB);
        f.put("cgroup/g/memory.stat", "anon 6442450944\nfile 4294967296\nfile_dirty 0\nfile_writeback 0\n");
        const auto p = f.paths();
        check(cgroup_headroom_bytes(p) == 10 * GiB, "no credit: the bare memory.max - memory.current");
        check(cgroup_headroom_bytes(p, true) == 14 * GiB, "the clean file cache is credited");
        f.put("cgroup/g/memory.stat",
              "anon 6442450944\nfile 4294967296\nfile_dirty 1073741824\nfile_writeback 536870912\n");
        check(cgroup_headroom_bytes(p, true) == 14 * GiB - 1 * GiB - 512 * MiB, "dirty and writeback pages are not free");
        f.put("cgroup/g/memory.stat", "file 17179869184\n");   // more cache than the group is charged
        check(cgroup_headroom_bytes(p, true) == 20 * GiB, "the credit never exceeds memory.current");
        f.put("cgroup/g/memory.stat", "file not-a-number\n");
        check(cgroup_headroom_bytes(p, true) == 10 * GiB, "an unparsable memory.stat gives no credit, not unknown");
        fs::remove(f.dir / "cgroup/g/memory.stat");
        check(cgroup_headroom_bytes(p, true) == 10 * GiB, "no memory.stat gives no credit");
    }
    // cgroup v1: the memory controller's own tree, the near-2^62 "unlimited" skipped, no credit
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("3:memory:/docker/abc\n2:pids:/docker/abc\n1:name=systemd:/docker/abc");
        const std::string g = "cgroup/memory/docker/abc";
        f.put(g + "/memory.limit_in_bytes", 16 * GiB); f.put(g + "/memory.usage_in_bytes", 10 * GiB);
        f.put("cgroup/memory/docker/memory.limit_in_bytes", 64 * GiB);
        f.put("cgroup/memory/docker/memory.usage_in_bytes", 30 * GiB);
        f.put("cgroup/memory/memory.limit_in_bytes", std::to_string(~0ull - 4096));   // the root: unlimited
        f.put("cgroup/memory/memory.usage_in_bytes", 0);
        const auto p = f.paths();
        check(cgroup_headroom_bytes(p) == 6 * GiB, "v1: the tightest ancestor's room");
        f.put(g + "/memory.usage_in_bytes", 20 * GiB);
        check(cgroup_headroom_bytes(p) == 0, "v1: usage over the limit is a known zero");
        f.put(g + "/memory.limit_in_bytes", "max\n");
        check(cgroup_headroom_bytes(p) == 34 * GiB, "v1: an unparsable limit is skipped");
        f.self("3:hugetlb,cpuset:/docker/abc");
        check(!cgroup_headroom_bytes(p), "v1: a controller list without memory has no terms");
    }
    // a v2 line wins over a v1 line (a hybrid mount's unified hierarchy is the real one)
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/g\n3:memory:/g");
        f.put("cgroup/g/memory.max", 12 * GiB); f.put("cgroup/g/memory.current", 10 * GiB);
        f.put("cgroup/memory/g/memory.limit_in_bytes", 5 * GiB); f.put("cgroup/memory/g/memory.usage_in_bytes", 4 * GiB);
        const auto p = f.paths();
        check(cgroup_headroom_bytes(p) == 2 * GiB, "the v2 line wins");
    }
    // a ".." in /proc/self/cgroup must not walk out of the mount
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/../../escape");
        f.put("cgroup/g/memory.max", 12 * GiB); f.put("cgroup/g/memory.current", 10 * GiB);
        check(!cgroup_headroom_bytes(f.paths()), "a path trying to leave the mount has no terms");
    }
    // host_ram_available_bytes: MemAvailable capped by the room; unknown stays unknown
    {
        Fixture f;
        f.meminfo(120 * GiB, 80 * GiB);
        f.self("0::/g");
        f.put("cgroup/g/memory.max", 50 * GiB); f.put("cgroup/g/memory.current", 45 * GiB);
        const auto p = f.paths();
        check(host_ram_available_bytes(p) == 5 * GiB, "the host figure comes down to the room");
        f.put("cgroup/g/memory.current", 1 * GiB);
        check(host_ram_available_bytes(p) == 49 * GiB, "a roomy cgroup keeps MemAvailable");
        f.put("meminfo", "MemFree: 1 kB\n");
        check(!host_ram_available_bytes(p), "no MemAvailable: unknown, whatever the cgroup says");
        fs::remove(f.dir / "meminfo");
        check(!host_ram_available_bytes(p), "no meminfo: unknown");
        check(!host_ram_to_size_from(p).known && host_ram_to_size_from(p).bytes == kUnknownHostRam, "unknown: the careful size");
        f.meminfo(120 * GiB, 80 * GiB);
        check(host_ram_to_size_from(p).known && host_ram_to_size_from(p).bytes == 49 * GiB, "known: the figure itself");
    }

    std::printf("host_ram_test: %d checks passed\n", checks);
    return 0;
}

#endif